# Pose-first, identity-second scale ablation

The source-delta pilot retained more of the original dog but mostly kept its
standing pose. The target-sampling canvas pilot formed a jumping pose but
changed the dog. This ablation tests **when to switch** between those two bit
update rules, keeping the canvas, attention blocks 4–12, source-KV schedule,
prompt, and CFG unchanged.

All four variants copy source scales 1–2. Target sampling writes the prompt's
sampled bits inside the existing write region. Source-delta editing starts
from source bits and flips a bit only when the target-versus-null log-odds shift
is at least `0.40` toward the opposite bit and the target probability of that
opposite bit is at least `0.60`.

| Variant | Scales 3–5 | Scales 6–7 | Scales 8–13 |
| --- | --- | --- | --- |
| `target_all_scales` | Target samples | Target samples | Target samples |
| `source_delta_from_3` | Source-delta | Source-delta | Source-delta |
| `source_delta_from_6` | Target samples | Source-delta | Source-delta |
| `source_delta_from_8` | Target samples | Target samples | Source-delta |

The temporary expanded canvas is active at scales 3–7 in every variant; the
adaptive target/clear mask takes over at scale 8. All variants use the same
source-object KV schedule: weak source KV at scales 3–4, then the ordinary
matched source KV from scale 5. The new runs use separate output directories
so they cannot be confused with the earlier identity-replay or source-delta
pilots.

## Run on Vast

Use the [Vast setup](VASTAI_SETUP.md) for packages and Infinity-2B weights.
Run the dog pilot first:

```bash
cd /workspace/LE-VAR
git switch test-query
git pull --ff-only origin test-query
python scripts/compare_levar_delta_switch.py --dry-run
python scripts/compare_levar_delta_switch.py \
  --indices 1 --seeds 0 \
  --output results/levar_retained_delta_switch_pilot_b4_12
```

If one switch point preserves both the jumping pose and source-dog appearance,
check the other three retained-object cases:

```bash
python scripts/compare_levar_delta_switch.py \
  --indices 1 9 17 40 --seeds 0 \
  --output results/levar_retained_delta_switch_b4_12
```

The full command makes 16 edits. Open `review_001_seed0.png` and
`trajectory_001_seed0.png` first. In each run, `metrics.json` records
`source_delta_flip_fraction` by scale; `source_delta_flip_scale_XX.png` shows
where bits flipped. A zero flip fraction before the named switch scale is
expected.

Read the result causally:

- If `source_delta_from_6` keeps a jump and improves coat/face, scale 6 is a
  useful handoff for this case.
- If it falls back to standing, source residuals at scales 6–7 still carry
  pose, so copying them cannot cleanly preserve appearance.
- If `source_delta_from_8` keeps the jump but still changes breed or coat,
  identity was already lost before scale 8.
- If neither switch works across cases, stop tuning the handoff and test an
  appearance reference that can move with the generated object.

This is a controlled ablation, not a claim that one switch point will solve
identity preservation for all poses.
