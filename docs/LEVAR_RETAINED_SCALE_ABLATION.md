# Retained-object scale ablation

This experiment asks **when a new pose first appears**, whether a wider coarse
write region helps it form, and whether source-object self-attention preserves
identity without restoring the old pose. It uses only the source image, its
given mask, the target prompt, and IMBA's `retain_object=true` flag. Every run
uses Infinity-2B, the same seed, and **zero-based cross-attention blocks 4–12
(inclusive), all heads**
for the adaptive-mask signal.

The four variants are cumulative:

| Variant | Scale 2 bits | Scales 2–7 write region | Source-object KV in latter half of transformer layers |
| --- | --- | --- | --- |
| `baseline` | Copy source | Given mask through scale 4; adaptive target/clear mask from scale 5 | Matched, weight up to 0.30 from scale 5 |
| `no_scale2_copy` | Generate inside given mask | Same as baseline | Same as baseline |
| `coarse_canvas` | Generate inside canvas | Given mask dilated by 15% of the shorter image side | Same as baseline |
| `staged_source_kv` | Generate inside canvas | Same canvas | Matched, weight up to 0.10 **inside the given mask** from scales 3–7; weight up to 0.30 in the adaptive target region from scale 8 |

At scales 2–4, the target prompt still conditions the full image, while sampled
bits are written only inside the variant's write region. At scales 5–7, the two
canvas variants also route target text and edited self-attention through the
canvas. Outside it, source bits are copied. From scale 8, all variants return to
the current target/clear mask. The canvas is a **temporary test of early
geometry**, not a final object mask. This run does not implement a draft replay
or guarantee that new pose bits survive later refinement.

The staged-KV variant keeps identity cues early. It does not wait until scale 8
to introduce source-object KV. Its early 0.10 weight is intentionally weaker and
limited to the given object region, so new pixels outside that region can form
without direct source-object fusion. The 0.10/0.30 weights are hypotheses to
compare, not learned or validated settings.

## Run on Vast

Use the CUDA, FlashAttention, and weight setup in [Vast setup](VASTAI_SETUP.md)
or [the attention experiment guide](LEVAR_ATTENTION_ABLATION.md). Pull the
updated `test-query` branch before running:

```bash
cd /workspace/LE-VAR
git switch test-query
git pull --ff-only origin test-query
python scripts/compare_levar_retained_scales.py --dry-run
python scripts/compare_levar_retained_scales.py \
  --indices 1 --seeds 0 \
  --output results/levar_retained_scale_pilot_b4_12
python scripts/compare_levar_retained_scales.py \
  --indices 1 9 17 40 --seeds 0 \
  --output results/levar_retained_scale_study_b4_12
```

The pilot runs four variants on the dog to check the GPU path. The full command
runs jumping dog, wing-spreading bird, yawning cat, and sleeping cat: 16 edits
with one model load. The script decodes
the partial source path once and the partial edited path after **every scale**.
These extra decodes make the diagnostic run slower than ordinary inference.
Completed runs are skipped on resume. Use a new output directory if you change
the case list, seeds, canvas radius, or coarse-stage endpoint.

To test how far the object can move, repeat the complete four-variant plan with
one radius change and a different output directory:

```bash
python scripts/compare_levar_retained_scales.py \
  --indices 1 9 17 40 --seeds 0 \
  --canvas-margin-fraction 0.25 \
  --output results/levar_retained_scale_study_b4_12_margin25
```

The default `0.15` means a 154-pixel dilation radius at 1024 pixels. It is
smaller than the old `--target-mask-envelope 0.75` dilation, which covered nearly
the whole image for these objects. This canvas is deliberately bounded; a
large pose move may still reach its edge.

## Inspect the outputs

For each case, open `trajectory_001_seed0.png` (substitute the case number).
It has five rows: source replay, then the four variants. Columns are scales
1–13. The individual 1024-pixel decodes are under each run as `stage_01.png`
through `stage_13.png`; the final result is `edited.png`. The root also contains
`review_001_seed0.png`, `canvas_001.png`, `runs.csv`,
`schedule_metrics.csv`, and `review_template.csv`.

Each run's `metrics.json` records the write area, target area, disagreement
95th percentile, selected target token positions, and configured source-object
KV weight upper bound per scale. `mask_scale_XX.png` uses red for target and
blue for clear; `write_scale_XX.png` shows bit-code cells actually written.
`schedule_metrics.csv` includes final target area outside the given mask and
the union of cells actually written across all 13 scales. Each run saves
`all_write_union.png` and `late_write_union.png` (scales 5–13). These are diagnostic
areas, not image-quality scores. Without hand-drawn annotations, the F1 fields
in `summary.csv` are empty.

Look for these causal patterns:

1. If `no_scale2_copy` forms the pose but baseline does not, copied scale 2 is
   the first obstacle.
2. If only `coarse_canvas` creates the new paw, wing, or head position by scale
   7, the original mask prevented early geometry. Check `canvas_XXX.png` for
   unwanted background coverage.
3. If `coarse_canvas` creates a pose but `staged_source_kv` preserves the
   individual better, early weak KV is useful. If the staged version restores
   the old pose or duplicates anatomy, the source fusion still conflicts with
   geometry.
4. If a good scale-7 pose degrades by scale 13, the next method needs a stable
   target support or a draft-and-replay pass. A late mask update cannot undo
   bits already committed at coarse scales.

This experiment does not compare source and target prompts. Empty text remains
a reference condition, not a source description. The run uses independent
per-scale random draws with the same seed across variants. Its baseline is not
directly comparable with the previous block study's `early` image: that study
used blocks 0–7 and a different random-number schedule. The stale-clear-mask
case found in that study is also corrected
for this run: a clear proposal does not persist to a scale without reliable
disagreement evidence.
