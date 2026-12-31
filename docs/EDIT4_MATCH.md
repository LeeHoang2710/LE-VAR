# edit4: bring the source object's identity back at the coarse scales

> **Status (28/12/2026).** Matching parts with the likelihood **failed** (results below) and is dropped. The
> **coarse guide** was tried on 31/12/2026 and is dropped too (see "Result of the guide").

Guide: [infinity/models/edit4_guide.py](../infinity/models/edit4_guide.py) ·
run: [scripts/edit4_guide.sh](../scripts/edit4_guide.sh) · self-test: [tools/test_edit4_guide.py](../tools/test_edit4_guide.py)

Matching: [infinity/models/edit4_match.py](../infinity/models/edit4_match.py) ·
probe: [tools/probe_match.py](../tools/probe_match.py) · run: [scripts/match_probe.sh](../scripts/match_probe.sh) ·
self-test: [tools/test_edit4_match.py](../tools/test_edit4_match.py)

Scales are 1-based (3 = 4×4, 6 = 12×12, 7 = 16×16, 9 = 24×24).

## Goal

The target bits decide **where** each part goes; the source bits decide **what** it looks like there. edit3 mixes the
two *at the same position*, so more source means the old pose, and less source means a generic object
([RESEARCH_LOG_2026-12-23.md](RESEARCH_LOG_2026-12-23.md)). Pose and identity (ears, tail, main colours) are both set
at the coarse scales, where one token covers several parts and nothing can be matched. So: match at finer scales, then
go back and correct the coarse ones.

## Guide

**Question.** edit3 corrects the bits at scale 3 only. Does correcting them at scales 3–6 bring the identity back, and
does the source object have to be moved to the new pose first?

1. Pose pass without retain (as in edit3): gives the new object's mask T.
2. Guide image. `box`: the source object, cut out with its full-resolution mask, is stretched from its old box to T's
   box and placed on the restored background. `source`: the source image itself.
3. Restart. Scales 1–2 are copied from the source. At scales 3–6, inside the region V:

```
b_guide  = sign( down( V · (F_guide − E) ) )              E = current sum of the edit
residual = w · code(b_guide) + (1 − w) · code(b_sampled)
```

4. Soft retain at scales 5–8, target prompt alone at 9–13, background restoration: the same as edit3.

- **Recomputed bits:** a scale's bits correct what the earlier scales left over, and the edit's earlier scales are not
  the guide's.
- **V** is the guide's object near T. The margin (`GUIDE_PAD`) lets parts through that the new object lacks, such as
  upright ears; the old outline further away stays out.
- **Outside V** scale 3 keeps edit3's 50% source mix, so the runs differ only inside the object.

| Run | Guide | Weights at scales 3, 4, 5, 6 |
|---|---|---|
| `A_current` | none: 50% source at scale 3 | – |
| `B_source` | the source image | 0.5, 0.4, 0.3, 0.2 |
| `C_box` | the source object moved to the new box | 0.5, 0.4, 0.3, 0.2 |
| `B_strong`, `C_strong` | as B, C | 0.8, 0.8, 0.7, 0.6 |

Where guide and prompt disagree on a bit, a weight below 0.5 only weakens the prompt's bit and 0.5 cancels it. Only the
strong runs overrule the prompt, so without them a failure could simply mean "too weak".

    bash scripts/edit4_guide.sh                 # self-tests, 5 runs × 6 cases, scores, montage -> outputs/edit4_guide
    PART=S bash scripts/edit4_guide.sh          # optional: matching probe with the source-to-itself check

Look at `montage.png` first, then at `*_guide.png` (left: the guide, right: V in red). Check the **pose** before the
identity: `dino_id` is also high when the old pose comes back.

| Result | Meaning |
|---|---|
| C keeps the pose and looks more like the source than B | moving the object matters: keep the guide |
| B ≈ C, both better than A | correcting more coarse scales is enough: the simpler method |
| identity returns only together with the old pose | the coarse bits carry both; this route does not separate them |
| no run is better than A, strong ones included | the coarse guide fails |

`guide_diff` in `results.jsonl` is the share of the guide's bits that differ from the prompt's, per scale. Near 0, the
guide had nothing to change.

Limits: one box-to-box map stretches the object and cannot bend it (a standing dog's legs stay standing legs), and the
new object's box may be lower than the old ears need, which squashes the head.

## Result of the guide (31/12/2026): dropped

Only `C_box`, cases 0 and 9, seed 0, judged by eye (`outputs/edit4_guide/compare.png`). Stopped by decision before
`C_strong`, so the runs that overrule the prompt's bits were never seen.

- **German shepherd:** darker back and muzzle, but the ears are still floppy and the rear starts to stand up again.
- **Bird:** the wing stays open and the body is a little bluer, but it is not a kingfisher (beak, orange belly missing).

The box moves and stretches the source object without bending it: the guide of the sitting dog is a standing dog.

## Result of the matching probe

6 cases, agreement with DINOv2 (`hit` higher is better, `jump` near 1 is smooth):

| | balanced | nearest | box | same position | random |
|---|---|---|---|---|---|
| `hit` | 0.42 | 0.40 | 0.90 | 0.92 | 0.31 |
| `jump` | 4.35 | 3.89 | 1.00 | 1.00 | 4.15 |

- On the sheet of case 0 (sitting dog) the matches follow local colour and edges, not parts: the face gets back fur and
  the rump gets the snout.
- `box` and `same` put most parts in the right place without any model, so the guide uses the box.
- **The ears were not tested.** The probe kept only cells more than half covered by the mask, which dropped thin parts.
  `CELL_COVER` is now 0.25, so new numbers are not comparable with this table.
- `self_bal` / `self_near` (new) match the source to itself, where the right answer is known. Low values mean that the
  score cannot tell parts apart even in the ideal case, or that there is a bug.

## Matching (dropped)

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

## Running the probe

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

`box` (one map between the bounding boxes) and `same` (same position) are the controls. The plan was to go on only if
`balanced` clearly beat both on `hit`. DINOv2 can be wrong too (left and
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
