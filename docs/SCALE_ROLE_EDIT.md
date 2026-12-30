# Scale-role editing

> Older version (`--method staged`). The current method is in `docs/TWIN_EDIT.md`.

A training-free editor for Infinity-2B (13 scales, counted 1–13). It draws a cheap draft of the new
object, puts it in the right place at the right size, then draws the fine scales on top.

**Inputs:** source image, mask, source prompt, target prompt, `retain_object`, and the words that name
the object (IMBA `object_prompt`). Images from other tools (ChatGPT) are never an input.

| File | Role |
|---|---|
| `infinity/models/scale_role_pipeline.py` | the four stages, edit kinds, settings |
| `infinity/models/scale_role_editor.py` | one pass over the scales: regions, bits, source attention |
| `infinity/models/clean_plate.py` | background without the old object |
| `infinity/models/object_cutout.py` | sharp object outline with SAM 2.1 (frozen, optional) |
| `infinity/models/object_place.py` | size, position, colour, contact shadow |
| `tools/run_imba_scale_role.py` | runner |

## Stage 0. Edit kind

Read from the prompts, so the user gives nothing extra.

| Kind | Rule | Copied source scales | Reads the source object |
|---|---|---|---|
| background | `object = background` | 1–2 | no |
| move | `retain_object = true` | 1–2, and 3–4 inside the mask | yes |
| move, small change | set by hand: only a detail changes, e.g. closed eyes | 1–3 | yes |
| replace | a source noun is missing from the target prompt | 1 | no; pushed away from the source prompt |
| add | the object word is not in the source prompt | 1–2 | no |

## Stage 1. Clean plate

Fill the mask from the same image: a coarse patch solution first, then large blocks of real pixels where the
background has texture (grass), and the smooth solution where it has none (wall, blurred water). Without the plate, the old object's outline stays in the
coarse scales and new wings, legs or heads grow out of the old body.

`add` and `background` skip stages 1–3 and use one plain run: a plate would erase what a hat sits on.

## Stage 2. Drafts (scales 1–8, about 100 s each on 21 CPU threads)

Passes per scale: **T** (target prompt, edited image), **N** (empty prompt, edited image, for guidance)
and **S** (source prompt, source image).

1. **Regions.** Attention of T to the object words gives the object. The editable area is mask ∪ object;
   everything else returns to the plate (inside the mask) or the source (outside).
2. **Bits.** Scales up to 7 keep a source bit while the target prompt agrees with it; scale 8 samples from the
   target. Scales 3–5 are drawn at random with a seed, so each seed gives another pose.
3. **Identity (`move` only, from scale 6).** Object cells read the source object's keys and values in the
   same self-attention softmax, in blocks 5–9 and 12–18, with 40 % of the position angles. Full angles
   copy the old pose; no angles give noise.
4. **Cutout.** SAM 2 sharpens the outline of the drawn object.

One draft goes on to stage 3: the first seed with a clean cutout, or the one named with `--pick`.

## Stage 3. Place

- **Size.** `move`: matched cells between draft and source tell how much the model enlarged the animal;
  resize by it if it is more than 10 %. `replace`: fit the box of the old object.
  `SIZE=0:0.85` corrects one case by hand.
- **Colour (`move` only).** Match mean and covariance of the object's pixels to the source object (80 %).
- **Position.** Middle of the mask, feet not below the old feet. Soft shadow near the feet.
  `LIFT=1:0.1` raises a jumping animal by hand and puts a soft shadow on the ground.

## Stage 4. Refine (scales 8–13)

Encode the placed draft, copy its scales 1–7, draw scales 8–13 with the target prompt. Pixels outside
the area come from the decoded source, so background scores there equal the decoder's limit **by
construction**. Do not report them as a gain.

## What the trials showed

Seven IMBA cases (0, 1, 5, 6, 9, 13, 40), judged by eye.

**Seven cases are too few for any claim about average quality.** Settings and drafts were chosen on
these same seven cases, with the ChatGPT images in view.

Full quality, same code for both columns. *No hand choices*: original IMBA prompts, seed 0, defaults.
*Best*: the commands under "Run", chosen by eye.

| Case | No hand choices | Best |
|---|---|---|
| 0 sitting dog | other breed, broken face | right breed, pose, size and place |
| 1 jumping dog | other breed, hind leg on the ground | mid-air jump; darker, ears close together |
| 9 bird spreading wings | head and wing merge | both wings raised; smaller wings, longer neck |
| 40 sleeping cat | lies down, wide face | same cat, sitting, eyes closed |
| 5 ball to tomato | small, bluish stem | right size, stem; faint halo |
| 6 zebra to horse | close-up of a head | whole horse, right pose; grey mane |
| 13 cat with a hat | hat added, cat unchanged | same run |

**The gap between the columns is the main open problem:** the method can reach these images, but does not yet
find them alone.

| Trial | Outcome |
|---|---|
| Short IMBA prompts on moved animals | other breed, sometimes two heads |
| Prompts that describe the animal (same words in both prompts) | right breed; the largest single gain |
| Source object attention off | almost the same picture once the prompt describes the animal |
| Colour matching in feature space | almost no effect; replaced by pixel matching |
| Pixel colour matching | cat orange again, dog closer to the source |
| Stronger push away from the source prompt (3, 6) | no real jump; broken legs |
| Target prompt that spells the pose out ("flying through the air", "both wings raised high") | first real jump; wing raised |
| More room outside the mask (25 % of the width) | wings open wider, but the bird shrinks and loses its head shape |
| One copied scale instead of two | wrong pose, body fills the mask |
| Infinity's own likelihood to choose the draft | disagreed with the ranking by eye on 3 of 3 cases |

Consequences for a paper:

- The described prompts are a separate setting. Give every compared method the same prompts.
- SAM 2 is an extra frozen model. Report it.
- Test on cases that were not used here, with a fixed seed and no draft picked by hand.

## Known limits

- **Large pose changes** need a target prompt that spells the pose out. "Jumping" alone leaves the hind legs on
  the ground, for all 8 seeds tried.
- **Size.** The estimate can leave an animal too large; sitting dog corrected by hand (0.85).
- **Draft choice.** No reliable automatic rule yet.
- **`replace` defaults.** They suit the tomato; the horse needs two copied scales and `away=0`.
- **Small change.** Must be set by hand.

## Run

```bash
python3 tools/test_scale_role.py                                  # no weights needed

# one draft, one refine per case
SAM=/path/to/sam2.1-hiera-base-plus IDS=0,5,6 bash scripts/imba_scale_role.sh

# look at drafts first, then refine the chosen ones
SAM=... SEEDS=1,2,3,4 DRAFTS_ONLY=1 OUT_DIR=outputs/drafts IDS=0,9 bash scripts/imba_scale_role.sh
SAM=... PICK=0:1,9:3 IDS=0,9 bash scripts/imba_scale_role.sh

# described prompts, small change for case 40
SAM=... PROMPTS=tools/scale_role_prompts.json SMALL_CHANGE_IDS=40 IDS=0,1,9,40 bash scripts/imba_scale_role.sh

# the seven images of the results page (choices made by hand)
export SAM=... PROMPTS=tools/scale_role_prompts.json
IDS=0  PICK=0:6 SIZE=0:0.85                             bash scripts/imba_scale_role.sh
IDS=1  LIFT=1:0.1 SET="sampled= inner_scales=2"         bash scripts/imba_scale_role.sh
IDS=5  PICK=5:3 SIZE=5:1.15                             bash scripts/imba_scale_role.sh
IDS=6  PICK=6:3 SET="source_scales=2 grow_added=0 away=0" bash scripts/imba_scale_role.sh
IDS=9  SET="sampled= inner_scales=3"                    bash scripts/imba_scale_role.sh
IDS=13                                                  bash scripts/imba_scale_role.sh
IDS=40 PICK=40:2 SMALL_CHANGE_IDS=40                    bash scripts/imba_scale_role.sh
```

Without `SAM`, every case is one plain run with no placing. Each case folder has `edited`, `draft_<seed>`, `recon`,
`mask`, `area`, `roles`, `compare`, `maps.npz` and `meta.json`.

### GPU on another machine, no files there

`tools/run_scale_role_remote.py` sends code, weights (5 GB) and images over one SSH connection into the memory of
one remote process. Prompts and SAM 2 cutouts are computed locally. The remote process refuses to open files
for writing and stops when the connection drops or RAM runs low.

```bash
python3 tools/run_scale_role_remote.py --ssh "-p PORT user@host" --python REMOTE_PYTHON \
  --weights DIR --sam DIR --out_dir outputs/gpu \
  --jobs '[{"id": 1, "prompts": true, "lift": 0.1, "set": {"inner_scales": 2, "sampled": []}}]'
```

Tested on case 1 only, RTX 5090: 14 s for the edit (8 s of it local SAM 2), 14.9 GB of GPU memory, about 80 s with
start-up. The CPU run took 1000 s. Same pose and place as the CPU result; details differ (half precision).

## Related work

| Paper | Used here |
|---|---|
| [SynPS](https://arxiv.org/abs/2512.14423) | partial position angles when reading the source |
| [FreeFlux](https://arxiv.org/abs/2503.16153) | read the source only in blocks that carry content |
| [BitResEdit](https://arxiv.org/abs/2606.13558) | push away from the source prompt, fading out over the scales |
| [Infinite-Story](https://arxiv.org/abs/2511.13002) | same source cells in the guided and the unguided pass |
| [TTS-VAR](https://arxiv.org/abs/2507.18537) | drafts can be compared only from about scale 6 |
| [CPAM](https://arxiv.org/abs/2506.18438) | IMBA benchmark |
