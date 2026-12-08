# CAMP: Cross-Attention Mask Posterior

CAMP is the default mask mechanism on `test-query` after this change. It needs
only the inputs already in the IMBA pipeline:

- source image,
- user edit mask (the region that should follow the target prompt),
- target prompt.

There is **no source caption, no extra mask, and no new data field**.

## 1. Idea

MLN discovers an edit region by comparing cross-attention under a source prompt
and a target prompt. That needs a source caption. CAMP does not need the
difference: the user mask is already a spatial prior over the edit region, and
the target prompt's cross-attention is the evidence that refines it.

At each VAR scale `s`:

```
prior_eff = max(prior, prior_floor * 1[canvas])
M_t       = sigmoid( logit(prior_eff) + lambda_s * evidence )
```

- **prior**: area coverage of the user edit mask in each scale cell,
  a fraction in `[0, 1]`.
- **prior_floor**: a weak prior (default `0.2`) inside the canvas but outside
  the user mask. Without it, `logit(0)` is so negative that attention could
  never grow the mask into a new location.
- **evidence**: target cross-attention mass on the object phrase from a
  **target-prompt probe** at `--camp-probe-scale`, resized to each scale's
  grid, and normalised inside a fixed edit canvas. The probe runs the source
  prefix with target text everywhere; it does not use the edited trajectory.
  The mass is averaged over the last four cross-attention blocks and over
  heads; `object_prompt` supplies the token indices.
- **lambda_s**: scale-dependent weight; zero at coarse scales, growing toward
  `--camp-lambda` at the finest scale.
- **canvas**: a fixed dilation of the user mask (`target_mask_envelope`, or
  `--edit-canvas`). Evidence and posterior are zero outside it.

The posterior is a Bernoulli probability per cell, not a binary mask. It is
used in three places:

| Use | Rule |
|---|---|
| target text / retain queries | `M_t > 0.5` |
| write region (bits may change) | `max(prior, M_t) > 0.5` |
| source-object keys for retain | `area_coverage(source_object_mask) > 0.5` |

## 2. Why each piece is methodologically correct

### Prior is a measure, not a max-pooled region

`area_coverage` uses `adaptive_avg_pool2d`. A 5% egg mask contributes `0.05`
to a 2x2 cell, not `1.0`. The legacy `mask_at_scale` used max-pooling, which
made a tiny mask fully editable at the first coarse grid. CAMP removes that
failure mode by construction.

### Evidence is a target-prompt probe on the source prefix

The evidence map is a function of the source image, the edit canvas, and the
target prompt only. At `--camp-probe-scale` (default 3, a 6x6 grid), the editor
runs the **source prefix** through the blocks with the target text everywhere
and records cross-attention. It uses no edited bits and no future scales, so
the map can be reused at every later scale. The probe temporarily appends its
own K/V to the source cache and restores the source cache afterwards, so it
does not alter the source trajectory or the edited generation.

This is the CAMP counterpart of MLN's target-prompt pass. MLN contrasts source
and target attention; CAMP replaces the source side with the user-mask prior,
so it needs no source caption.

### Evidence is bounded and normalised

`aggregate_attention` resizes each past map to the current grid, zeroes
everything outside the canvas, normalises each map by its maximum inside the
canvas, and then averages (or takes the last). Normalising each scale before
aggregation prevents a high-magnitude coarse map from dominating a fine one.
Attention spikes outside the allowed region cannot move the mask.

### The user mask anchors the posterior; the canvas is a weak prior

With `lambda_s = 0`, `M_t = prior_eff`. Inside the user mask the prior is 1;
inside the canvas but outside the mask it is `prior_floor` (0.2); outside the
canvas it is 0. Attention can lift a canvas cell above 0.5 only if it is strong
enough to overcome the floor's log-odds. With `prior_floor=0.2` and
`lambda_s=2`, a cell needs evidence near 1.0 to become target; weaker evidence
leaves it source. Coarse scales use small `lambda_s`, so they trust the user
mask; fine scales use larger `lambda_s`, so attention sharpens or moves the
silhouette. This is what lets the mask move and shrink without a grow-only
union. The floor is not used in the write mask directly; a cell becomes
writable only if the posterior itself crosses 0.5.

Setting `prior_floor=0.0` recovers a hard user-mask prior: attention can refine
inside the mask but cannot grow it.

### Background edits use the prior only

For `object_type == 'background'`, `lambda_s` is forced to 0. The prior is
`1 - source_object_mask`, so the posterior is the user's background region.
Foreground cross-attention on an object phrase is not meaningful for a
background edit.

### The old object region remains writable

`write_mask = max(prior, M_t) > 0.5`. The source edit region stays writable
even if attention moves the target away, so the vacated area can become
null-text background instead of a ghost. Text routing still follows `M_t`, so
the old object is not target-conditioned.

## 3. Scale schedule

`camp_lambda_at` returns 0 before `--camp-evidence-start-scale`, ramps
linearly to `--camp-lambda` at the first scale after the probe
(`probe_scale + 1`), then stays constant:

```
lambda_s = 0                                      if s < start
lambda_s = base * (s - start) / (full - start)     if start <= s < full
lambda_s = base                                   if s >= full
full     = max(start, probe_scale + 1)
```

Defaults: `--camp-lambda 2.0`, `--camp-evidence-start-scale 2`,
`--camp-probe-scale 3`.

Scales below the probe use the prior only. The probe runs at scale 3 (6x6)
after that scale's mask has been computed, so the first scale that sees the
evidence is scale 4 (8x8), where `lambda_s` is already at its full value. If
you move `--camp-probe-scale` earlier, evidence becomes available one scale
later; if you move it later, the prior drives more of the coarse layout.

The probe map is computed once and resized to every later grid. Fine detail
comes from the user-mask prior; the probe supplies the target-side
localisation.

## 4. Relation to prior methods

| Method | Mask source | Mask application | Needs source caption? |
|---|---|---|---|
| MLN | attention difference between source and target prompts | gates global logit nudging | **yes** |
| EditInfinity | user mask + distance kernel | token blend at finest grid | no for the user-mask path |
| LE-VAR legacy | user mask + grow-only CA saliency | binary code merge + attention routing | no |
| **CAMP** | **user mask prior + target CA evidence** | **per-scale posterior for routing, retain, and write** | **no** |

CAMP is deliberately smaller than MLN: one attention map, one prior, one
log-odds addition. It is also smaller than the legacy refinement: no grow-only
union, no fixed saliency threshold, no max-pool projection.

## 5. Limitations

- The user mask still bounds large pose changes. The canvas allows some growth,
  but a jump outside it needs a larger mask in the dataset or a larger
  `--edit-canvas`.
- Cross-attention can be weak or diffuse on some prompts. The prior keeps the
  result stable, but attention cannot invent a silhouette it does not attend
  to. Evidence is taken from the last four cross-attention blocks and averaged
  over heads; it is not a multi-layer consensus.
- The probe map is computed at one coarse scale and resized. If
  `--camp-probe-scale` is very coarse, localisation is coarse; if it is very
  fine, the prior drives more of the layout and the probe costs more. Default 3
  (6x6) is a compromise.
- The probe is a **single-scale** target-prompt pass on the source prefix. It
  does not regenerate a target trajectory. The map localises where target
  words attend on the source, not where a generated target object will be; it
  is a candidate region, not a target silhouette.
- If `object_prompt` is a full action phrase (for example "a sleeping cat"),
  the evidence map can be broader than the object noun. Use the noun when the
  dataset provides it.
- CAMP decides **where** the target is, not **what it looks like**. Identity
  still needs the source-object retain (`--retain-object`) or a source-logit
  anchor.
- `--camp-lambda` is a real trade-off knob: too high lets noisy attention move
  the mask; too low ignores the target pose.

## 6. Running

```bash
# CAMP is the default
bash scripts/run_imba_1m.sh --index 40

# Compare with the legacy grow-only mask
bash scripts/run_imba_1m.sh --index 40 --mask-mode legacy

# Tune evidence strength
bash scripts/run_imba_1m.sh --index 40 --camp-lambda 1.0
bash scripts/run_imba_1m.sh --index 40 --camp-lambda 3.0

# Probe earlier (evidence from the next scale) or later (prior drives layout)
bash scripts/run_imba_1m.sh --index 40 --camp-probe-scale 2
bash scripts/run_imba_1m.sh --index 40 --camp-probe-scale 4

# Hard user-mask prior: attention can refine but cannot grow the mask
bash scripts/run_imba_1m.sh --index 40 --camp-prior-floor 0.0
```

`--mask-mode camp` ignores the legacy refinement flags
(`--mask-threshold`, `--mask-refine-start-scale`, `--target-mask-update`) and
`--target-mask-scale`: the CAMP prior is the raw user mask, not a dilation. The
canvas still uses `--target-mask-envelope` (or `--edit-canvas`).
`--pixel-composite` is rejected in camp mode because the composite needs a
single final write region; use the legacy mask mode for that ablation.

## 7. Code map

| Function | File |
|---|---|
| `area_coverage`, `area_mask` | `infinity/models/camp_mask.py` |
| `normalize_evidence`, `aggregate_attention` | `infinity/models/camp_mask.py` |
| `camp_lambda_at`, `camp_posterior` | `infinity/models/camp_mask.py` |
| scale loop, posterior, write mask | `infinity/models/levar.py` |
| target-prompt probe (`probe_step`, probe mode) | `infinity/models/levar.py`, `infinity/models/basic.py` |
| CLI flags | `scripts/edit_imba.py` |
| unit tests | `tools/test_camp_mask.py` |
