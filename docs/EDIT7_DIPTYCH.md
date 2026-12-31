# edit7: put the source next to the edit on one canvas (training-free)

> **Status (31/12/2026).** Dropped by decision: not the kind of method we want. Feasibility test only (4 cases, 2 seeds,
> judged by eye). The idea is known for diffusion: Diptych Prompting (arXiv 2411.15466), ICEdit (arXiv 2504.20690).

Canvas 720x1440 = [source | edit]. The left half and the background of the right half are the source at every scale; only
the object region of the right half is generated. The new object reads the source object through the model's ordinary
self-attention, from another place on the canvas, so there is no same-position copy. No retain, box or part words.

Prompt: "Two photos of the same dog side by side. The left photo shows the dog. The right photo shows the same dog sitting."

    python tools/make_diptych.py /tmp/dip                 # --no_left: control without the object on the left
    SAMPLE_MIX= DATA_ROOT=/tmp/dip ONLY_IDX=0,1,2,3 SEED_LIST=0,1 VARIANTS=noretain BLEND_REGION=dilate BLEND_PAD=0.3 \
      KEEP_SCALES=3 SRC_MIX=0.5 SRC_MIX_MODE=lerp OUT_DIR=outputs/edit7_diptych/keep3mix bash scripts/edit3_baseline.sh

## Result (`outputs/edit7_diptych/control.png`)

| Case | Source on the left | Control: object removed from the left |
|---|---|---|
| Shiba | sits, upright ears, right colour, 2/2 | sits, floppy ears, 2/2 |
| German shepherd | sits, tan and black coat, floppy ears | sits, almost black, floppy ears |
| Cat | orange, long hair, white chest; eyes closed but does not lie down | striped short hair, lies down |
| Bird | long beak, bluish head, some orange; wings stay closed | brown bird; wings stay closed |

- Copying 2 scales only (`keep2`) loses the identity (grey cat) and gives artefacts: the partial copy of the coarse
  scales is still needed. At 2:1, scale 3 is 2x2 per half, so KEEP_SCALES=3 here matches KEEP_SCALES=2 on one image.
- The bird keeps its old pose in the control too, so the left image is not the cause.
- No background restoration yet: the area around the Shiba changes.

## What to remember

The Shiba got its upright ears back when the new object read the source from the first generated scale on and from another
place, not from the same position at scales 5-8 as in edit3. The test does not say which of the two matters.
Both together without the canvas are not enough: [EDIT8_SHIFT.md](EDIT8_SHIFT.md).
