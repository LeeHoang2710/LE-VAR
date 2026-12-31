# edit6: the source's influence as its own guidance term (stopped)

> **Status (31/12/2026).** Stopped by decision during the first run (seed 0). Not a full evaluation.

```
logits = CFG(E, U) + lambda * (E_src - E)
```

E and U never read the source; a 4th row E_src is E with the soft retain of edit3 (scales 5-8, box, exclude 0.05). At
later scales the weight is min(lambda, 1). Code: `src_guidance` in
[edit3_baseline.py](../infinity/models/edit3_baseline.py), variants `restore_retain_l<x>`; run:
[scripts/edit6_guidance.sh](../scripts/edit6_guidance.sh).

## What was seen (by eye, `outputs/edit6_guidance/s0`)

| Case 0, German shepherd | Pose | Identity |
|---|---|---|
| lambda 0, 1 | sits | generic brown dog, floppy ears |
| lambda 2 | half standing | ears still floppy |
| lambda 3 | stands as in the source | back slightly darker, ears still floppy |

The old pose returns before the identity does. On this case, more pull from the source at scales 5-8 does not give the
ears back, so a gate that only protects the pose (the planned step 2) would have nothing to add. Not implemented.

## Open

- lambda 0 should equal the pose pass and does not (mean difference 6.7 and 13.6 on cases 0 and 19). It may be numerics
  of the larger batch or a bug; not investigated. Check this before reusing the code.
- Case 19 (Shiba) agrees: at lambda 3 the rear lifts and the ears are still floppy. Case 9 (bird) was run up to lambda 2:
  not a kingfisher. Case 40 was not run.
