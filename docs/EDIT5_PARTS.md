# edit5: do part words find the same part on the source and on the new pose?

> **Status (31/12/2026).** Self-test and probe run on 4 cases. Blocks 3-13 find the parts; a head box works (results
> below). Retain with a head box was then
> run: no overall gain, dropped (last section).

Code: [infinity/models/edit5_parts.py](../infinity/models/edit5_parts.py) ·
probe: [tools/probe_parts.py](../tools/probe_parts.py) · run: [scripts/part_probe.sh](../scripts/part_probe.sh) ·
self-test: [tools/test_edit5_parts.py](../tools/test_edit5_parts.py)

## Why

The pose is solved by edit3, the identity is not: retain at scales 5–8 returns the coat colour but not the ears or the
snout. Our reading: a query of the new head has to read the source's **head**, and today it does not.

Idea to test: words are a common anchor for the two images. "head" should light up the head in both, whatever the pose
or the colour. This probe only checks that; nothing is edited with the answer.

## What runs

| Row | Prompt given to the model | Read from it |
|---|---|---|
| edit | target prompt ("A photo of a sitting dog.") | where the part words fall on the **new pose** |
| source | null, then once more "A photo of a dog." | where the part words fall on the **source** |

The part words sit in a separate text ("A photo of a dog. head, body, legs.") that is only compared with the image
tokens. The model never sees it, so the image does not change.

    bash scripts/part_probe.sh        # cases 0, 19, 9, 40; seeds 0-2

It also saves the pose image of each seed (`<case>/pose_s<seed>.png`), on which boxes can be drawn by hand.

## Reading the sheet

Rows: source with the null prompt, source with the class prompt, edit. For each block band: one heat map per word, then
the object coloured by the winning word. Dot = centre of the part. Cross = centre of the source part after moving the
whole object by one box, which is what `SRC_POS=box` already does without words.

| What you see | Next |
|---|---|
| each word on its own part, in the source and in the edit | use the words to pair the parts, then refine over the scales |
| right parts, but dots and crosses coincide | the words add nothing to one box; the scale refinement alone is worth testing |
| the same blob for every word (`overlap` near 1) | drop the words |
| right on the source only with the class prompt | a source prompt helps; keep it as an option |

A warning from edit4: `box` and `same position` already agreed with DINOv2 on 0.90 and 0.92 of the cells, within a loose
tolerance (0.2 of the object diagonal) and without the ears. So the words have to beat the box, not chance.

## Results (31/12/2026, cases 0, 19, 9, 40)

**Words.** Only blocks 3-13 separate the parts (`overlap` near 0; 0.45-0.51 at 14-23, about 0.8 at 24-31). Raw labels are
not clean enough to retain with: "head" leaks along the back and tail of both dogs, and the cat's tail goes to "legs".

**Head box** (`boxes_*.png`, seeds 0-2). `part_core` keeps the cells "head" clearly wins, connected to the peak;
`part_box` is their weighted mean +- sqrt(3) std. Source maps use the class prompt.

Head of the source moved to the new pose, IoU with the new head (mean of 3 seeds; both heads boxed by eye):

| | dog 0 | dog 19 | bird 9 | cat 40 | mean |
|---|---|---|---|---|---|
| whole-object box (`SRC_POS=box`) | 0.72 | 0.70 | 0.00 | 0.49 | 0.48 |
| head box | 0.52 | 0.61 | 0.59 | 0.70 | 0.60 |

- The head box helps when the head moves inside the object (bird, cat) and is worse when it does not (dogs).
- `--core_rel 0.3 --core_margin 0.5` were chosen on these same 4 cases, so they are not validated on others.
- A fourth word "tail" gave no clear gain.

## Retain with the head box (31/12/2026): no overall gain

`scripts/edit5_retain.sh`: A = best edit3 setting, B = A + the head's source keys moved by the head box (mirrored when the
head changed side) and read only by the new head. Cases 0, 19, 9, 40 x seeds 0-2, and 8 cases not used for tuning x seed 0.
Head crops scored with `tools/score_parts.py`:

| 20 pairs | B - A | B better |
|---|---|---|
| DINOv2 similarity of the head | -0.011 | 10/20 |
| distance of the mean head colour | +0.2 | 11/20 |

Better placement of the head did not bring the identity back. Both A and B still get the colour of the whole object wrong
(black bear -> brown, orange cat -> striped).
