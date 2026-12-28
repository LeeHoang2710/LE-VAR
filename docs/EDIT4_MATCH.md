# edit4: match source parts to the new pose, then guide the coarse bits

> **Status (28/12/2026).** Only the **matching probe** (steps 1–2) is implemented, and it has not been run yet.
> Steps 3–6 are the plan if the probe works.

Code: [infinity/models/edit4_match.py](../infinity/models/edit4_match.py) ·
probe: [tools/probe_match.py](../tools/probe_match.py) · run: [scripts/match_probe.sh](../scripts/match_probe.sh) ·
self-test: [tools/test_edit4_match.py](../tools/test_edit4_match.py)

Scales are 1-based (3 = 4×4, 6 = 12×12, 7 = 16×16, 9 = 24×24).

## Goal

The target bits decide **where** each part goes; the source bits decide **what** it looks like there. edit3 mixes the
two *at the same position*, so more source means the old pose, and less source means a generic object
([RESEARCH_LOG_2026-12-23.md](RESEARCH_LOG_2026-12-23.md)). Pose and identity (ears, tail, main colours) are both set
at the coarse scales, where one token covers several parts and nothing can be matched. So: match at finer scales, then
go back and correct the coarse ones.

## Flow

| Step | What | State |
|---|---|---|
| 1. Pose pass | edit3 without retain, wide mask. Gives the new pose, not the appearance | done |
| 2. Match | likelihood of every source token at every new-object token, balanced | **probe** |
| 3. Guide image | move whole source parts (one shift / rotation / scale each) onto the restored background, encode | planned |
| 4. Bits, scales 3–6 | restart; mix target bits with the bits recomputed from the guide | planned |
| 5. Retain, scales 5–8 | source row reads the guide, so same-position keys are the right parts | planned |
| 6. Finish | target prompt at scales 9–13, then the edit3 background restoration | planned |

Bits in step 4: `sign(down(F_guide − E))`, with `E` the current edited sum. They are recomputed because a scale's bits
only correct what the earlier scales left over, and scales 1–2 come from the source, not from the guide.

## Matching

For token `i` of the new object and token `j` of the source object, at each of scales 6–9 of the pose pass:

```
b_ij = [ down(F_source)_j − down(E)_i > 0 ]       the bits that would turn i into j
s_ij = mean over bits of log p_target,i( b_ij )   how plausible the target prompt finds them there
```

- `p_target` is taken before CFG and temperature: afterwards almost every bit is 0 or 1 (`MATCH_LOGITS=cfg` to compare).
- `s` is computed on one common grid (16×16), standardised per scale and averaged.
- **Balanced** (Sinkhorn): every source cell gets the same total weight, so a generic patch cannot take every match.
  This also assumes that the whole source object is visible in the new pose, which is wrong for hidden parts.

No extra network and no training. DINOv2 appears in the probe only as a reference to score the matches.

## Run

    bash scripts/match_probe.sh                 # self-test, then cases 0,3,10,19,40,43 -> outputs/edit4_match
    INDICES=19 MATCH_SCALES=7-9 OUT_DIR=outputs/edit4_match_s7 bash scripts/match_probe.sh

`outputs/` is not in git: download the sheets before releasing the server.

## Reading the sheet

1. Source, source cells coloured by their place in the object, the pose image, the new object's mask T.
2. New object coloured by the matched source cell (**balanced**, **nearest**, **box**, **dino**). The head should have
   the source head's colour.
3. The same matches as a mosaic of source patches: a very rough preview of the guide.
4. Nearest match from each scale alone: which scales carry the parts.
5. Confidence of the balanced match, and DINOv2 similarity.

| Number | Meaning |
|---|---|
| `hit` ↑ / `err` ↓ | agreement with DINOv2: share of cells within 0.2 of the object diagonal / mean distance |
| `used` ↑ | share of the source cells that are matched at least once |
| `jump` → 1 | distance in cells between the matches of neighbouring cells (large = scattered) |

`box` (one map between the bounding boxes) and `same` (same position) are the controls. **Go on to step 3 only if
`balanced` clearly beats both on `hit`, and head → head, tail → rump on the images.** DINOv2 can be wrong too (left and
right legs, cells below `--dino_min` are ignored), so the images decide.

If it fails:
- **`nearest` is good and `balanced` is bad:** hidden parts break the equal weights; relax the source side.
- **Matches follow colour** (tan legs → whole body): read coarser or finer scales with row 4 as the guide.
- **Everything is scattered:** the likelihood does not know the parts, and this route stops here.

## Related work to compare with

[BitResEdit](https://arxiv.org/abs/2606.13558) and [EditMod](https://arxiv.org/abs/2608.09057) use the contrast between
source and target prompts on a shared prefix, so that contrast is not a contribution here. EditMod also copies the
coarse scales, which locks the layout. A short search on 28/12/2026 found no likelihood-based part matching for VAR
editing; a full literature review is still needed.
