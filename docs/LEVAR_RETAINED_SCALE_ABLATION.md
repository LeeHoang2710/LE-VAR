# Retained-object scale ablation: corrected coarse writes

The first ablation generated the desired pose in several cases but often changed
the animal's identity. Its canvas variants wrote **all four scale-2 tokens**:
the 5% cell-overlap rule turned a 61–75% image canvas into a full-grid coarse
write. This experiment tests the canvas again without that confounder.

Inputs remain the source image, given mask, target prompt, and
`retain_object=true`. Every variant uses the same Infinity-2B weights, seed,
and zero-based cross-attention blocks **4–12**, averaged over all heads for
adaptive-mask evidence. All variants copy source bits and KV history at scales
**1–2**. The three variants differ only at later scales:

| Variant | Scales 3–7 write region | Source-object self-attention KV |
| --- | --- | --- |
| `baseline` | Given mask through scale 4; adaptive target/clear region from scale 5 | Matched source-object KV, weight up to 0.30 from scale 5 |
| `coarse_canvas` | Given mask dilated by 15% of the shorter image side | Same as baseline |
| `staged_source_kv` | Same canvas | Adds matched source-object KV inside the given mask, weight up to 0.10 at scales 3–4; then identical to `coarse_canvas` from scale 5 |

The canvas is temporary room for new geometry, not the final object mask. At
scales 3–4, the target prompt conditions the whole transformer grid; at scales
5–7, canvas variants route target text and edited self-attention inside the
projected canvas. From scale 8, all variants use the adaptive target/clear
region. The source-object KV weights are upper bounds: feature matching can
make the actual mixture weaker.

For a mask cell with area coverage \(p\), this run writes the corresponding
code token only when \(p>0.5\). The same projection controls target routing
from scale 5 onward and edited/source KV selection at every generated scale.
At scales 3–4, target text still conditions the whole grid. The old editor
default of 5% remains available outside this ablation. The experiment
**stops with an error** if any generated
scale would write every token. Diagnostics record both planned pixel area and
actual token-cell write area; they can differ at low resolution.

## Run on Vast

Use the CUDA, FlashAttention, package, and weight setup in [Vast setup](VASTAI_SETUP.md).
Pull `test-query`, then run a one-case GPU pilot before the four-case study:

```bash
cd /workspace/LE-VAR
git switch test-query
git pull --ff-only origin test-query
python scripts/compare_levar_retained_scales.py --dry-run
python scripts/compare_levar_retained_scales.py \
  --indices 1 --seeds 0 \
  --output results/levar_retained_scale_corrected_pilot_b4_12
python scripts/compare_levar_retained_scales.py \
  --indices 1 9 17 40 --seeds 0 \
  --output results/levar_retained_scale_corrected_b4_12
```

Indices 1, 9, 17, and 40 are jumping dog, wing-spreading bird, yawning cat,
and sleeping cat. The full run makes **12 edits**. It decodes an intermediate
image after each of 13 scales, so it is slower than ordinary inference. A run
with matching `experiment.json` resumes completed cases; use a new output
directory whenever settings change. The old `levar_retained_scale_study_b4_12`
directory is intentionally separate because its scale-2 writes are invalid
for this comparison.

## Decide whether the canvas helps

Open `review_001_seed0.png` and the other three `review_XXX_seed0.png` sheets
first. Then inspect `trajectory_XXX_seed0.png`: each row shows source replay
or one of the three variants, with columns for scales 1–13. The images
`write_scale_XX.png` show actual bit-code writes; `mask_scale_XX.png` shows
the adaptive target and clear regions.

Check `schedule_metrics.csv` and each run's `metrics.json`:

1. Scales 1–2 must have `write_fraction=0`; no later scale should have 1.0.
2. At scales 3–7, compare `planned_write_fraction` with `write_fraction`.
   `coarse_max_projection_excess` reports the largest expansion caused by
   projection in that interval.
3. At scales 6–7, ask whether the new pose is already present. If it is, then
   compare final object appearance and background preservation against the
   baseline. A better pose with a different coat or breed is **not** a win for
   retained-object editing.
4. Compare `coarse_canvas` with `staged_source_kv` to isolate the effect of
   early source-object KV. If both still replace the object's identity,
   investigate spatially aligned appearance transfer rather than increasing
   the canvas radius or blindly raising the KV weight.

`target_fraction`, `all_write_fraction`, and mask F1 (when annotations exist)
measure mask behavior, not image quality. The default run has one seed and no
ground-truth quality annotation, so final identity and pose require visual
review before any larger sweep.

For a controlled test of source-appearance preservation after pose formation,
see [identity replay ablation](LEVAR_IDENTITY_REPLAY_ABLATION.md).
