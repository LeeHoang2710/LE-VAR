# Identity-preserving source-bit replay ablation

The corrected canvas study forms new poses by scales 3–5, but the animal's
color, coat, and anatomy can drift later. This ablation tests whether retaining
**source residual bits that the target model already accepts** helps preserve
appearance without blocking the new pose. It does not change CFG, the prompt,
the edit canvas, the cross-attention blocks, or the source-KV schedule.

For each bit at scale 6 or later, compute the target model's probability of the
source bit:

```text
p_source = softmax(target_bit_logits)[source_bit]
```

The `staged_replay` variant copies that source bit only when all conditions hold:

- The token is inside the given source-object mask and the current target region.
- The token is being written by the existing edit schedule.
- `p_source >= 0.60`.

All other bits keep their target samples. The source bit is never forced when
the target model favors its opposite, and no bits are copied outside the
original object. Scales 3–5 remain free to establish the new pose. This is
same-position appearance preservation: it may help a stable torso or face but
cannot transfer texture to a displaced wing or leg. That limitation is part of
what the experiment tests.

The script compares four variants with blocks 4–12 fixed:

| Variant | Canvas | Early source KV | Compatible source-bit replay |
| --- | --- | --- | --- |
| `baseline` | No | No | No |
| `coarse_canvas` | Scales 3–7 | No additional early KV | No |
| `staged_source_kv` | Scales 3–7 | Weight up to 0.10 at scales 3–4 | No |
| `staged_replay` | Scales 3–7 | Same as `staged_source_kv` | Threshold 0.60 from scale 6 |

All variants copy source scales 1–2, use the 50% coarse-cell write projection,
and use the same per-scale random seed. From scale 5, all canvas variants have
the same ordinary source-KV schedule. Thus `staged_replay` versus
`staged_source_kv` isolates the new bit-replay rule.

## Run on Vast

Follow [Vast setup](VASTAI_SETUP.md) for packages and Infinity-2B weights.
Pull the branch and run the pilot before all four cases:

```bash
cd /workspace/LE-VAR
git switch test-query
git pull --ff-only origin test-query
python scripts/compare_levar_identity_replay.py --dry-run
python scripts/compare_levar_identity_replay.py \
  --indices 1 --seeds 0 \
  --output results/levar_retained_identity_replay_pilot_b4_12
python scripts/compare_levar_identity_replay.py \
  --indices 1 9 17 40 --seeds 0 \
  --output results/levar_retained_identity_replay_b4_12
```

The full run makes 16 edits: jumping dog, wing-spreading bird, yawning cat,
and sleeping cat, each under four variants. It saves final review sheets,
per-scale trajectories, write masks, and `metrics.json` under each run.
When eligible tokens exist, the `staged_replay` run also saves
`source_bit_replay_scale_XX.png`, showing the fraction of bits copied in each
token cell (white means all bits copied).
Completed runs resume only when their `experiment.json` matches.

## What would count as progress?

Compare `staged_replay` directly with `staged_source_kv` in each
`review_XXX_seed0.png` and `trajectory_XXX_seed0.png`:

1. The new pose should remain recognizable by scales 6–7.
2. Coat, color, and face should be closer to the source at scale 13.
3. Extra limbs, duplicate faces, and background seams should not increase.
4. `source_bit_replay_fraction` in `metrics.json` should be above zero from
   scale 6. It is the fraction of eligible source-object bits copied. A value
   of zero means the replay rule had no effect, regardless of visual outcome.

The rule is a hypothesis, not a guaranteed fix. It cannot directly transfer
source appearance to new object regions outside the original mask; that would
require an aligned appearance reference.

The first dog pilot showed little identity improvement: the object had already
drifted before replay started. See the [source-centric ablation](LEVAR_SOURCE_DELTA_ABLATION.md)
for a test that anchors bits from scale 3.
