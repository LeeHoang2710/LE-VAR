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

## Implementation note

Add a new `PIPELINE=mln` path (existing AREdit/CA-diff pipelines untouched).
Reuse the source-prompt cache and CA-diff two-row pass for spatial masks/drop maps;
insert the bit-logit nudge before sampling at each editable scale; save per-scale
`drop`, `g`, `E`, and nudge-coefficient diagnostics. Validate with a CPU mock test
and push to `aredit-repro`.
