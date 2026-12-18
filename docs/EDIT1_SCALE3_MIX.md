# edit1: free scale 3 + source statistics (18/12/2026)

Follow-up to [RESEARCH_LOG_2026-12-17.md](RESEARCH_LOG_2026-12-17.md): scale 3 (4×4) is where pose and identity
trade off. A free scale 3 gives the new pose but loses identity; a copied scale 3 keeps identity but not the pose.
The idea here: keep the **free** scale 3 (pose) and bring back the source object's **statistics** (coarse
appearance), AdaIN-style. Two options, one switch, default off.

Scale numbers are 1-based (scale 3 = 4×4, scale 4 = 6×6). Environment variables keep their own convention.

## Why AdaIN, not AdaLN

Infinity's AdaLN parameters come from the text only: `shared_ada_lin(text_proj_for_sos(text))` plus each block's
`ada_gss` ([infinity.py](../infinity/models/infinity.py), [basic.py](../infinity/models/basic.py)). Row S runs on
the null prompt, so its AdaLN says nothing about the source object. Source-specific AdaLN would need an inversion
(optimising the pooled embedding), which is not done here. AdaIN needs no parameters: only the source object's
statistics, which the VAE encoding (the source bits at every scale) and row S give directly.

## Where the target object is at scale 3 (O3)

Both options need the target object's tokens at 4×4. Row E's cross-attention at scale 3 is collected (same blocks
and token selection as the mask refinement; per-token maps), then inside the loose canvas:

- `SCALE3_OBJ_MODE=area` (default): the |M₀ at 4×4| tokens with the highest CA (assumes about the same size);
- `otsu`: Otsu threshold on the min-max-normalised CA.

O3 is saved as `refine_scale3_obj.png` next to `refine_mask_obj.png`. Check it on a few records first: if O3 is
wrong, neither option can work.

## Option 1, `SCALE3_MIX=stats`: bit-fraction matching at scale 3

A plain AdaIN on the scale 3 code does not work: the code is binary, so normalise → rescale → re-quantise by sign
leaves each channel unchanged, inverted, or constant over the object. The discrete form of AdaIN is histogram
matching:

1. Source fraction per bit channel: `f_src[c]` = fraction of 1-bits on the source object tokens (M₀ at 4×4).
2. Goal inside O3: `round((α·f_src[c] + (1−α)·f_free[c]) · |O3|)` 1-bits (`SCALE3_STATS_ALPHA`, default 1).
3. Flip the bits that move towards the goal, **least confident first** (lowest probability under the sampled
   CFG + temperature distribution), so the bits the prompt is sure of (the pose) stay.

It acts on the final scale 3 code of the free run (after the AREdit reassembly that `SCALE3_KEEP_SOURCE=0` still
applies at scale 3). Tokens outside O3 are not touched.

## Option 2, `SCALE3_MIX=feat`: hidden-state AdaIN at scale 4

At scale 3 itself every row reads the same input (scales 1–2 are copied), so the hidden states there hold no
difference to transfer. The free scale 3 bits first enter the model at **scale 4**, so option 2 acts there
(`SCALE3_FEAT_SCALES=4`, 1-based, can be a band such as `4-5`).

In each block of `SCALE3_FEAT_LAYERS` (default `3-15`, empty = all), on the block output:

1. Per channel, the affine `A x + b` that maps row **U**'s statistics on the object tokens (O3 upsampled, or T once
   it exists) to row **S**'s statistics on M₀. Rows U and S both use the null prompt, so `(A, b)` is a content
   correction only; the target prompt's own effect is not normalised away.
   - `SCALE3_FEAT_MODE=adain`: mean and std (std ratio clamped to [¼, 4]); `mean`: mean shift only.
2. Apply the same `(A, b)` to rows E and U (`SCALE3_FEAT_ROWS=eu`): E − U becomes A(E − U), so CFG still sees the
   prompt's direction. `e`: row E only (CFG then amplifies the correction by w).
3. Strength `SCALE3_FEAT_ALPHA` (x ← x + α(Ax + b − x)). Row S is never changed.

The change persists into later scales through the KV cache, which is intended.

## Switches

| Env variable | Default | Meaning |
|---|---|---|
| `SCALE3_MIX` | `hard` | `stats` (option 1), `feat` (option 2), `both`; `hard` = off. Needs `SCALE3_KEEP_SOURCE=0` |
| `SCALE3_OBJ_MODE` | `area` | O3 from CA: `area` or `otsu` |
| `SCALE3_STATS_ALPHA` | `1` | Option 1 strength |
| `SCALE3_FEAT_MODE` | `adain` | Option 2: `adain` or `mean` |
| `SCALE3_FEAT_SCALES` | `4` | Option 2 scales, 1-based bands, must be after scale 3 |
| `SCALE3_FEAT_LAYERS` | `3-15` | Option 2 blocks; empty = all |
| `SCALE3_FEAT_ROWS` | `eu` | Option 2 rows: `eu` or `e` |
| `SCALE3_FEAT_ALPHA` | `1` | Option 2 strength |

Code: `scale3_object_tokens`, `match_bit_fractions`, `source_stat_affine`, `apply_feat_adain` and the scale 3 step
in `cpam_edit` ([cpam_editor.py](../infinity/models/cpam_editor.py)). Self-test without weights:
[tools/test_scale3_mix.py](../tools/test_scale3_mix.py).

## Experiment: `scripts/exp4_scale3_mix.sh`

5-case set, one factor at a time, 11 runs:

| Part | Runs | What to look at |
|---|---|---|
| ref | `ref_copy` (edit1 default), `ref_free` (`SCALE3_KEEP_SOURCE=0`) | The two ends of the trade-off; every O run starts from `ref_free` |
| O1 | `O1_stats`, `O1_stats_a05`, `O1_stats_otsu` | `dino_id` up from `ref_free` while `gain` stays near it |
| O2 | `O2_feat`, `O2_feat_mean`, `O2_feat_rows_e`, `O2_feat_s4_5`, `O2_feat_all_layers` | Same; also whether the pose is pulled back (adain vs mean, more scales/layers) |
| O12 | `O12_both` | Only meaningful if O1 and O2 each help |

```bash
# repo root, GPU server
bash scripts/exp4_scale3_mix.sh                       # self-test, 11 runs, scores, montage, summary tarball
PART=ref,O1 bash scripts/exp4_scale3_mix.sh           # subsets
COPY_TO=/path/on/a/volume bash scripts/exp4_scale3_mix.sh
# then, from the local machine:
# scp <server>:/workspace/LE-VAR/outputs/exp4_scale3_mix.summary.tar.gz .
```

Outputs in `outputs/exp4_scale3_mix/`: `scores.csv`/`.txt` (`gain`, `dino_id`, `bg_out`, `ghost`, …),
`montage.png`, `scale3_log.txt`, `runs.tsv`, and `outputs/exp4_scale3_mix.summary.tar.gz` (tables, montage,
edited images, O3 and T masks, `results.jsonl`): **download it before the instance goes**.

`scale3_log.txt`, per run: mean |O3| and |M₀| tokens at 4×4, % of O3 bits flipped by option 1, mean channel
fraction gap to the source before/after (gap1 should be about 0 for α = 1), and option 2's mean relative shift
‖Δx‖/‖x‖ on row E.

### Reading the results

- Success = `dino_id` close to `ref_copy` with `gain` close to `ref_free`, and the new pose visible on the montage.
- Option 1 flips many bits (`flip%` high) but `dino_id` does not move: identity is not in the coarse bit statistics.
  Then option 2 is less likely to help either.
- Option 2 with a tiny `featshift`: the correction is too weak (try `SCALE3_FEAT_ALPHA` > 1 or rows `e`); a large
  shift with the pose pulled back: use `mean` or fewer layers.

## Limits

- O3 has only ~4–9 tokens; the statistics are coarse.
- Bit channels are quantiser dimensions, not colours: matching their fractions does not guarantee the colour
  carries over. Judge on the images.
- `area` assumes the new pose covers about as many 4×4 cells as the old one; for big size changes use `otsu`.
- Option 2 uses one affine per channel over the whole object: it transfers global appearance, not parts.
