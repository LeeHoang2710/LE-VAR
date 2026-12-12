# Is source appearance transferable to the new pose?

The dog pilots show two separate failures. Target sampling creates a jump but
changes the dog and duplicates parts. Source-bit copying retains the dog but
returns toward standing. The source-KV gate is already active from scale 5, so
more source weight is unlikely to identify *where* source appearance belongs.

This **inference-only diagnostic** tests that missing spatial link. It runs the
existing `target_all_scales` edit once, with blocks 4–12 for the target
cross-attention mask and the same early source-KV schedule. It passively records
edited self-attention queries against **current-scale** source keys from the
original masked object at scales 5–8, blocks 4, 8, and 12. It does not modify
attention, masks, sampled bits, or the output image.

For target cell $i$ and source cell $j$, the probe computes

$$
s_{ij}=\frac{1}{H}\sum_{h=1}^{H}
\cos\!\left(q^{\mathrm{edit}}_{i,h},k^{\mathrm{src}}_{j,h}\right).
$$

It saves the best source-object cell, its similarity, and the best
source-background similarity. Their difference is the **match margin**. A
positive margin says an object key beats a background key; it does not prove
the matched body part is correct. Q/K include Infinity's positional encoding,
so a match near the same coordinates may be positional rather than semantic.

The probe also ranks target cross-attention inside the fixed coarse canvas.
Its top 50%, 30%, and 15% regions are **candidate target-object supports**
(`p50`, `p70`, `p85`). These are hypotheses for visual inspection, not a mask
that is used by generation or ground truth. The ordinary adaptive `T` is
saved separately; it denotes a *change region* and can cover only part of the
new object.

## Run one dog case on Vast

After installing packages and weights using [Vast setup](VASTAI_SETUP.md):

```bash
cd /workspace/LE-VAR
git switch test-query
git pull --ff-only origin test-query
python scripts/probe_levar_object_correspondence.py --indices 1 --seeds 0 --dry-run
python scripts/probe_levar_object_correspondence.py \
  --indices 1 --seeds 0 \
  --output results/levar_object_correspondence_dog
```

The runner needs the same Infinity-2B, VAE, T5, and IMBA files as the prior
pilots. It creates one edit. It refuses to reuse an output directory with a
different experiment plan.

## Inspect the result

Open `trajectory_001_seed0.png` for the image path, then the following files
in `target_all_scales/001_seed0/`:

| File | What to inspect |
| --- | --- |
| `object_candidates_scale_07.png` | Seven tiles, left to right: source mask, current change mask `T`, target attention, canvas, p50, p70, p85. Does any candidate cover the **whole jumping dog** without engulfing the scene? |
| `match_scale_07_block_08.png` | Source coordinate color for each target cell: red is source x, green is source y. Bright colors indicate p70; dim colors are outside it. Are nearby target body cells mapped to coherent source body parts? |
| `margin_scale_07_block_08.png` | Green: source-object key wins over source-background key. Red: background wins. Look for a coherent positive region along the new dog, including moved limbs. |
| `object_match_scale_07.npz` | Raw per-cell attention, candidates, best source indices, and similarities for all three blocks. |
| `match_probe_summary.json` | Per-scale area, margin, and near-diagonal numbers. |

The same files exist for scales 5, 6, and 8. Read the key numbers with:

```bash
python - <<'PY'
import json
p = 'results/levar_object_correspondence_dog/target_all_scales/001_seed0/match_probe_summary.json'
for step in json.load(open(p))['steps']:
    print('scale', step['scale'], 'attention contrast', round(step['attention_contrast'], 3))
    print('p70', step['candidates']['p70'])
    for block, scores in step['blocks'].items():
        print('block', block, scores)
PY
```

**Decision:** if the candidate maps omit large parts of the jumping dog, solve
target-object support first. If they cover it but source-coordinate maps are
scattered, mostly near the diagonal, or disagree across blocks, direct Q/K
matching is not a sound appearance-transfer rule. Only if both support and
correspondence look coherent should we test a small, gated source-value
transfer inside the target support, with the same pose-producing bit sampling.
One dog case gives a feasibility signal, not a claim of general reliability.
