# edit8: retain from the first generated scale, with the source moved off the image (dropped)

> **Status (31/12/2026).** Run on cases 0, 19, 9, 40, seed 0. Fails the test set beforehand: the Shiba keeps floppy ears.

Same soft retain as edit3, two changes: it starts at scale 3 instead of 5, and the RoPE of every source key is moved one
image width to the right (`src_shift`), so no source key overlaps the edited image. No box, no exclusion radius.

    RETAIN_SCALES=3-8 bash scripts/edit8_shift.sh          # also run: 3-13

| Mean of 4 cases | DINOv2 identity | colour distance | pose IoU | old-pose IoU |
|---|---|---|---|---|
| current (5-8, box, exclude 0.05) | 0.41 | 0.62 | 0.87 | 0.60 |
| shift, 3-8 | 0.39 | 0.62 | 0.84 | 0.59 |
| shift, 3-13 | 0.40 | 0.62 | 0.84 | 0.59 |

(`tools/score_object.py`; images: `outputs/edit8_shift/compare.png`)

- The pose is kept and there is no ghosting, even with full weight up to scale 13, where retain at the source's own
  position used to rebuild the source. So the same-position match was what carried the old pose.
- The identity went with it: floppy ears on both dogs, a grey bird. The cat's chest and face are a little closer.
- The Shiba's ears in edit7 therefore did not come from "early and elsewhere" alone. What else the canvas brings (the
  prompt "the same dog", both dogs processed as one image) was not separated.
