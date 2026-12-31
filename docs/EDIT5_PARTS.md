# edit5: do part words find the same part on the source and on the new pose?

> **Status (30/12/2026).** Written, not run yet (neither the self-test nor the probe).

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
