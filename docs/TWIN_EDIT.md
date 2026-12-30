# Twin drafts: editing with a next-scale model, nothing trained

**Input:** image, mask of the object, source prompt, target prompt, `retain_object`.
**Output:** the edited image. **Models:** Infinity-2B and SAM 2 (cutouts), both frozen.

## The idea

A next-scale model draws an image from coarse to fine (13 scales, 1 = 1x1 ... 13 = 64x64). The first scales
fix the layout, the middle ones the shape, the last ones the texture. If we ask it for "the same dog, sitting",
it draws a good sitting dog, but at the wrong size and in the wrong place. From this one picture nobody can
tell which differences are the edit and which are mistakes.

So we draw **two** quick pictures from the same noise:

| picture | prompt | what it tells |
|---|---|---|
| target draft | target prompt | the edit + the model's mistakes |
| twin | source prompt | only the model's mistakes, because the right answer (the source image) is known |

* twin against the source = the mistake. We undo it.
* target draft against the twin = the edit. We keep it.

## Step by step (`infinity/models/twin_edit.py`)

0. **Kind of edit**, read from the prompts and `retain_object` (`edit_kind`): *move* (same object, new pose),
   *replace* (new object), *add* (hat), *background*. Add and background use one plain run: nothing has to be
   removed or put back.
1. **Empty background.** The object is removed and the hole is filled with nearby texture (`clean_plate.py`).
2. **Drafts.** Scales 1-8 only. The first `d` scales are copied from the source, the others come from the
   prompt. For *move*, the inside of the object is also held to the source up to scale 4. Scales 3-5 are sampled, so another
   seed gives another drawing. SAM 2 cuts the drawn object out.
3. **How many scales to copy?** Two keep the object best. But for a large change (wings open) two block the
   edit. We measure how far the target draft leaves the old outline, more than its twin does:

       change(d) = mean over 3 seeds of  IoU(twin, mask) - IoU(target draft, mask)     (both moved to fit best)

   If change(1) - change(2) > 0.14, the second scale was blocking the edit, so d = 1. Otherwise d = 2.
   *Replace* always uses d = 1.
4. **Correct the size and place.** Find the resize and shift that put the twin on the source mask. Apply the
   same resize and shift to the target draft. A pose change keeps its new shape, because only the twin is
   fitted. For *replace* the draft itself is fitted to the old object's mask. For *move* the colours are
   then matched to the source object (mean and covariance).
5. **Refine.** Put the corrected draft on the empty background and draw scales 8-13 again. Pixels outside the
   edited area come from the source.

Prompts follow one rule for every case: name the object with its visible traits, say the pose in words, then
"side view, full body." (`tools/twin_edit_prompts.json`). Any compared method must get the same prompts.

## What each part does (7 IMBA cases, judged by eye against the ChatGPT images)

| change | result |
|---|---|
| no correction from the twin | objects drawn too large or out of place (undone resize: 0.80-0.99) |
| always copy 2 scales | the bird keeps its wings closed |
| always copy 1 scale | the sleeping cat loses its body shape; the dogs turn their heads |
| no colour match | dogs too orange |
| source attention in the drafts (strength 5 or 2) | coat closer to the source, but blurred or missing faces |
| source attention only in step 5 | faces still damaged. Removed: the default is `look = 0` |
| choose the seed whose twin fits best | does not find the better drawing. Not used |

`change(1) - change(2)` in the final runs (3 seeds each, 3 separate seed sets): bird 0.18, 0.20, 0.24;
cat 0.06, 0.09, 0.10; sit -0.01, 0.03, 0.04; jump -0.06 to -0.07. The threshold 0.14 separates them.
With a single seed the cat reached 0.13, so three seeds are the default.

About 20 s per image for *move*, 5 s for *replace*, 2 s for *add* (RTX 5090, 15 GB, SAM 2 on the same GPU).

## Run

    # GPU
    SAM=/path/to/sam2.1 IDS=0,1,5 PROMPTS=tools/twin_edit_prompts.json bash scripts/imba_scale_role.sh
    # GPU of another machine, no files written there
    python3 tools/run_scale_role_remote.py --ssh "-p PORT user@host" --python PY --weights DIR --sam DIR \
        --out_dir DIR --jobs '[{"id": 1, "prompts": true}]'
    # tests on a tiny random model
    python3 tools/test_scale_role.py

`--method staged` runs the older version with per-case choices (`docs/SCALE_ROLE_EDIT.md`).

## Limits

* The prompts, the 0.14 threshold and the other settings were chosen on these same 7 cases, with the target images in
  view. This is not a test. Cases that were never looked at are needed before any claim.
* Only one case (the bird) needs d = 1, so the rule in step 3 rests on one positive example.
* Identity is close, not exact: same breed, colours and markings, but not the same individual coat.
* The jumping dog's hind legs stay near the ground: the twin stands on the ground, so the correction does too.
* The sitting dog is larger than in the target, and its ears are folded instead of pointed.
* *Add* is not sampled, so all seeds give almost the same hat.
* Small traces of the filled background can show next to the object (cat's paws, under the tomato).
