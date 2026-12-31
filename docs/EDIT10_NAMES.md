# edit10: does naming the animal bring its shape back?

> **Status (31/12/2026).** Written, not run yet (neither the self-test nor the test).

Run: [scripts/name_test.sh](../scripts/name_test.sh) · tool: [tools/name_test.py](../tools/name_test.py) ·
self-test: [tools/test_name_test.py](../tools/test_name_test.py)

## Why

Every route that takes the shape from the source's K/V or bits either brings the old pose back or loses the shape
([CONCLUSION_COPY2_MIX3_RETAIN.md](CONCLUSION_COPY2_MIX3_RETAIN.md)). A name carries upright ears and a long snout
without any position. In edit4, "German Shepherd" in the target prompt gave both and the dog still sat, but on one case
and one seed.

This is a check, not a method: the names are written by hand.

## What runs

Best edit3 setting, unchanged. Only the prompts differ:

| Setting | Source row | Edit row |
|---|---|---|
| `1_current` | null | "A photo of a sitting dog." |
| `2_name_target` | null | "A photo of a sitting German Shepherd dog." |
| `3_name_both` | "A photo of a German Shepherd dog." | "A photo of a sitting German Shepherd dog." |

Cases: German shepherd, Shiba (sitting), kingfisher (spreading wings); seeds 0-2; 27 images.

    bash scripts/name_test.sh

The source prompt does not change the source bits: they come from the VAE, which sees no prompt. It changes only the K/V
that the edit row reads.

## Reading `names.png`

| What you see | Next |
|---|---|
| 2 has the right shape and the new pose in at least 2 of 3 cases | words can carry the shape: next, let Infinity find the name from the source image |
| 3 is better than 2 | a source prompt on the source row helps too |
| 3 equals 2 | keep null on the source row |
| 2 is no better than 1, or the old pose returns | close this route |

A right breed is not yet the same individual: also look at the markings. DINOv2 rises when the old pose returns, so the
images decide. CLIP `gain` in `scores.txt` uses each setting's own prompt and cannot be compared across settings.
