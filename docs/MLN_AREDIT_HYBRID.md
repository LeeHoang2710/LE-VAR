# Combining MLN logit nudging with AREdit drop signals

## One-line idea

**AREdit decides *which bits* the target prompt wants to change; MLN decides *how* to
sample them softly.** AREdit's hard drop/reassembly becomes a per-bit editability map;
MLN's logit nudging replaces the hard flip/copy.

## Why combine them

- **AREdit** gives a grounded, training-free signal: for each source bit `r_src`,
  compare `p_src(r_src)` (source prompt, teacher-forced on the source prefix) with
  `p_tgt(r_src)` (target prompt on the same prefix). The drop
  `d = p_src(r_src) - p_tgt(r_src)` says whether the target prompt no longer wants
  that source bit. Its weakness is the hard decision (`d > tau`) and hard
  reassembly: absolute thresholds collapse (`d` is typically `1e-3`), and hard copies
  cause seams/ghosting.
- **MLN** gives a smooth sampler: nudge bit logits toward the source bit with
  coefficient `alpha_k` inside an edit mask and `beta` outside. Its weakness is that
  the mask is purely spatial and the same inside-mask coefficient is used for every
  bit, regardless of whether the target prompt actually rejects that source bit.
- Together: the CA-diff (multi-scale fused) mask or dilated given mask defines the
  **spatial ROI**; AREdit's ranked drop defines **per-bit editability inside it**;
  MLN applies soft source anchoring through the per-bit editability map.

## Method

For scale `k` (1-based), spatial token `x`, bit `b` (32 bits/token):

1. **Source/target prompt distributions on the source prefix** (reuse the existing
   two-row teacher-forced pass / source cache):

   ```text
   p_src = P_src_prompt(r_src | source prefix)
   p_tgt = P_tgt_prompt(r_src | source prefix)
   d     = relu(p_src - p_tgt)                  # AREdit drop
   ```

   Rank/percentile-normalize `d` inside the ROI so there is no absolute threshold:

   ```text
   g = clip((d - p60(d_roi)) / (p95(d_roi) - p60(d_roi)), 0, 1)
   ```

   If the dynamic range is negligible, set `g = 0` (fall back to spatial mask only).
   Alternative signal to log/ablate: target confidence `1 - p_tgt`.

2. **Per-bit editability** from spatial mask `M_k(x)` (resized from the fixed 64x64
   multi-scale fused CA-diff mask, optionally intersected with dilated given mask):

   ```text
   E_k(x, b) = M_k(x) * g_k(x, b)
   ```

3. **Drop-guided MLN logit nudge** at each editable scale `k >= k_start`:

   ```text
   p     = softmax(z) over {0, 1}       # z = CFG target-prompt bit logits
   delta = one_hot(r_src) - p

   c_k(x, b) = w_k(x, b) * [ beta_k * (1 - E_k(x, b)) + alpha_k * E_k(x, b) ]

   z' = z + c_k(x, b) * delta
   ```

   - `E=1` (inside ROI, target prompt rejects source bit): use `alpha_k` (weak, or 0)
     so the model can change it.
   - `E=0` (outside ROI or target prompt still likes the source bit): use strong
     `beta` to anchor the source bit.
   - Start with `w = 1`; optionally use MLN's adaptive `w = (1 - TV)^gamma` from
     source/target prompt prediction disagreement.
   - Sample from `z'` normally. No hard bit drop/reassembly threshold.

4. **Scales**: copy scales `1..k_start-1` exactly from source; test the first
   editable scale `k_start = 3` (from 4x4) and `k_start = 2` (from 2x2) for large
   pose changes. `alpha_k` is weaker at coarse edit scales and can be constant/small
   at fine scales; `beta` stays strong throughout. CFG negative: start with Infinity
   null, then test source prompt as negative for stronger pose change.

## Why this should fix earlier failures

- No absolute `tau = 0.2`: drop is **rank-normalized** and soft.
- No hard source/target bit splicing: MLN's finite `beta` keeps the trajectory
  consistent and lets the network harmonize; `beta` large approximates AREdit's
  preservation without abrupt seams.
- Coarse scales are not frozen by `gamma`; the first editable scale is a single
  testable knob (`k_start`), with `beta` still protecting background outside ROI.
- The CA-diff/given mask no longer has to be a precise edit mask: it is only a
  generous ROI; AREdit drop supplies the bit-level precision.

## Experiment plan (5 cases first, then 42)

1. **Pure MLN baseline** with spatial mask only (`E = M`), given-dilated ROI,
   `k_start=3`, `alpha=0.2`, `beta=1.0`, CFG negative null.
2. **Hybrid**: same settings + rank-normalized drop `E = M * g`.
3. Compare at best setting:
   - `k_start = 2 vs 3`
   - spatial mask: dilated given vs multi-scale CA-diff vs union
   - drop signal: `d = p_src - p_tgt` vs `1 - p_tgt`
   - `alpha_k` constant vs fine-scale schedule; `beta = 1 vs 2`
   - CFG negative: null vs source prompt
   - optional TV weight on/off
4. Check per case: target pose/action alignment, identity preservation, background
   consistency outside ROI, and old-pose ghosting.

## Given-mask-only variant (no source prompt)

A source prompt is **not required** for the editing mechanism; it was only used for:

1. discovering the spatial CA-diff mask (unnecessary when the given mask is supplied),
2. the AREdit source cache `P_src(r_src)` used to compute `drop = p_src - p_tgt`,
3. optional source-prompt-as-CFG-negative and TV weighting.

When only the given mask is available:

- Use the given mask (originating shape; dilate/bound it generously for pose changes)
  as the fixed spatial ROI `M_sp`. Pure MLN is then simply
  `E = M_sp` with target prompt + null CFG; no source prompt is needed.
- Replace the AREdit drop with a **target-confidence editability** that needs no
  source prompt. At each editable scale, from the target-prompt logits `z_tgt` on the
  current prefix compute the probability of the source bit:

  ```text
  p_tgt(r_src) = softmax(z_tgt)[r_src]
  u = 1 - p_tgt(r_src)          # high -> target prompt disfavours source bit
  g = percentile_norm_inside_ROI(u)
  E = M_sp * g
  ```

  This is the same target-confidence signal used by the earlier adaptive mask
  (`mask_signal_mode='target_conf'`). Rank/percentile-normalize; do not use an
  absolute threshold. `E = M_sp` is the simpler pure-MLN baseline to compare against.
- Because the source mask describes the **source pose**, target pose may extend beyond
  it. Dilate the given mask (`mask_bound`), and/or allow a larger ROI at the coarse
  layout scales while tightening it at fine scales. The per-bit target-confidence
  gate keeps confidently unchanged background bits anchored even inside a generous
  dilated ROI.
- Drop source-prompt-as-CFG-negative and TV weighting from the first tests; use
  Infinity's normal null CFG. Source prompt remains optional if it is available later.

So the recommended primary pipeline when only a given mask exists is:
**fixed dilated given mask + MLN source-anchor nudging + optional target-confidence
per-bit editability**, with no source prompt and no CA-diff pass.

## Implementation note

Add a new `PIPELINE=mln` path (existing AREdit/CA-diff pipelines untouched).
When a source prompt is supplied, reuse the source-prompt cache and CA-diff two-row
pass for spatial masks/drop maps. When only the given mask is supplied, skip CA-diff
and the source cache and use target-confidence gating. Insert the bit-logit nudge
before sampling at each editable scale; save per-scale `u`, `g`, `E`, and
nudge-coefficient diagnostics. Validate with a CPU mock test and push to
`aredit-repro`.
