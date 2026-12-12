# Source-centric identity ablation

The canvas variants can establish a new pose by scales 3–5, but the source
object's appearance changes at those same scales. Copying compatible source
bits only from scale 6 was too late. This ablation anchors **every bit to the
encoded source from scale 3 onward** and changes it only when the target prompt
provides clear evidence for that change. It uses the same source image, given
mask, target prompt, Infinity-2B weights, and blocks 4–12; CFG is unchanged.

At each scale, run target and null text probes with the **same edited prefix**.
For source bit `b`, let `d_target` and `d_null` be their respective log-odds for
bit 1. The evidence for flipping the source bit is

```text
away_from_source = (1 - 2*b) * (d_target - d_null)
```

The `staged_source_delta` variant flips `b` only inside the existing write
region when `away_from_source >= 0.40` **and** the target probe gives the
opposite bit probability at least `0.60`. Otherwise, it reuses `b`. This can
change source background bits in the canvas to create a new limb while leaving
source coat and color bits intact when the prompt does not oppose them.
The rule is inspired by [EditMod's source-centric direction](https://arxiv.org/abs/2608.09057),
but is a separate bitwise ablation for the current LE-VAR editor.

| Variant | Write region | Bits written there |
| --- | --- | --- |
| `baseline` | Given mask, then adaptive region | Target samples |
| `coarse_canvas` | Canvas at scales 3–7, then adaptive region | Target samples |
| `staged_source_kv` | Same canvas | Target samples with weak source KV at scales 3–4 |
| `staged_source_delta` | Same canvas and KV schedule | Source bits with prompt-supported flips from scale 3 |

All variants copy source scales 1–2. Comparing `staged_source_delta` to
`staged_source_kv` isolates source-centric bit selection. The new variant
uses two extra text probes at scales 3–4 and reuses the existing probes at
later scales, so it will cost more inference time.

## Run on Vast

Use the package and Infinity-2B weight setup in [Vast setup](VASTAI_SETUP.md).
Pull `test-query` and run one dog case first:

```bash
cd /workspace/LE-VAR
git switch test-query
git pull --ff-only origin test-query
python scripts/compare_levar_source_delta.py --dry-run
python scripts/compare_levar_source_delta.py \
  --indices 1 --seeds 0 \
  --output results/levar_retained_source_delta_pilot_b4_12
```

If the dog still takes a recognizable jumping pose by scales 6–7, run the
four-case comparison:

```bash
python scripts/compare_levar_source_delta.py \
  --indices 1 9 17 40 --seeds 0 \
  --output results/levar_retained_source_delta_b4_12
```

The full run makes 16 edits. Inspect each `review_XXX_seed0.png` and
`trajectory_XXX_seed0.png`. The new variant saves
`source_delta_flip_scale_XX.png`, where a brighter cell means more source bits
were flipped. `source_delta_flip_fraction` in each `metrics.json` gives the
whole-grid fraction flipped at that scale.

The test succeeds only if **both** the new pose and recognizable source
appearance survive to scale 13 without duplicate anatomy. A low flip
fraction with no pose means the thresholds are too conservative. A high flip
fraction with identity drift means the source anchor alone is insufficient.
This is a training-free hypothesis, not an established fix.

The first dog pilot preserved more appearance but underapplied the jump. The
[delta-switch ablation](LEVAR_DELTA_SWITCH_ABLATION.md) tests target sampling
for early pose scales followed by source-delta updates for later identity.
