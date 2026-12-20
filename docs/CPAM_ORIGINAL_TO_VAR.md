# CPAM original paper → alignment with VAR (Infinity)

Reference: **CPAM: Context-Preserving Adaptive Manipulation for Zero-Shot Real
Image Editing**, Vo et al., arXiv:2506.18438 (TMM). Code:
https://github.com/vdkhoi20/CPAM . Benchmark: IMBA.

## 1. What the original CPAM does (Stable Diffusion)

Inputs: source image `I_s`, target prompt `P_t`, source object/region mask `M_s`.
No source caption; frozen Stable Diffusion; zero-shot / tuning-free.

1. **Null-prompt DDIM inversion.** Encode `I_s`; invert with null prompt to get
   inverted intermediate latents `z_i` and starting latent `z_T`.
2. **Denoise with CFG** (50 DDIM steps, SD1.5 CFG 7.5). At every step:
   - source branch features `K_i, V_i` come from the inverted latent `z_i`;
   - current features `Q, K, V` come from the edited latent `z_t`;
   - **PA (Preservation Adaptation)** in self-attention:
     - background queries attend to source `K_i, V_i` masked by `1 - M_s`;
     - foreground queries attend to source `K_i, V_i` masked by `M_t` only under
       a retention gate (step/layer thresholds; paper `T=3, L=8`) when the object
       is retained; otherwise they use their own `K, V` so pose/content can change;
     - per-token combine with target mask `M_t`:
       `SC = M_t * SC_fg + (1 - M_t) * SC_bg`;
     - normal self-attention is still used in ~10% of layers for global coherence.
   - **LE (Localized Extraction)** in cross-attention:
     - queries inside `M_t` attend to target prompt `P_t`;
     - queries outside `M_t` attend to null-text K/V;
     - so the target prompt is spatially masked and only edits the selected region.
3. **Target mask `M_t`** can change during denoising:
   - object replacement / pose: aggregate cross-attention maps or extend `M_s` hull;
   - removal: `M_t = 0`;
   - background change: `M_s` is the background mask and `M_t = M_s`;
   - add/modify: `M_t = M_s` or slightly expand;
   - early steps use `M_s`, later steps optionally use refined `M_t`, bounded so
     pose can change without losing the object.
4. **Key assumptions** that make this work in diffusion:
   - every denoising step sees a full-resolution noisy image;
   - source inverted latent `z_i` and edited latent `z_t` are spatially aligned;
   - attention is applied per spatial token at every step, so swapping K/V is a
     direct per-token operation;
   - text controls generation mainly through cross-attention.

## 2. Why the literal CPAM port fails on VAR / Infinity

Infinity generates 13 residuals coarse-to-fine (`1x1, 2x2, 4x4, ..., 64x64`),
autoregressively conditioned on the running sum of previous residuals.

1. **Swap-K/V background routing breaks the running sum.**
   At scale 0 the source row has only SOS; routing background queries to source
   K/V produces no source information. Later, the edited running sum differs from
   the source sum, but source attention predicts residuals for the source sum;
   errors accumulate into blocky/streaked images even with an empty mask.
2. **Hard retain from coarse scales brings the old pose back.**
   With RoPE, object queries read source at the same position; replacing object
   self-attention output by source object K/V freezes old limbs/pose and causes
   ghosting.
3. **Prompt routing cannot work on coarse grids.**
   A mask-foreground/background split on a 1x1, 2x2, or 4x4 grid is meaningless;
   and in Infinity the prompt also enters through SOS and AdaLN, not only through
   cross-attention.
4. **Fine-scale-only editing cannot change pose.**
   Pose/layout is decided at coarse scales; freezing them keeps the source pose.

## 3. How to align CPAM to VAR (our working C2F port)

Keep CPAM's goal and attention ideas, but enforce preservation through the VAR
running sum instead of attention K/V replacement.

| CPAM (diffusion) | Aligned VAR / Infinity version |
|---|---|
| DDIM inversion gives inverted latents `z_i` | VAE encode gives exact source bit residuals per scale; a teacher-forced source row `S` (null prompt) provides source K/V — no inversion loop |
| PA background queries → source background K/V `(1-M_s)` | **Background residual blend** at the finest grid at every scale: `F' = m * up(r_edit) + (1-m) * up(r_src)`. Outside mask every scale is exact source; no attention drift |
| PA foreground retain gated by step/layer | Optional **soft retain** in self-attention: object queries use own K/V + source object K/V, only at fine scales (source keys from 24x24+, blocks ≥14). Hard retain removed |
| LE masks target prompt per token via `M_t` | Target prompt on every token at all scales + CFG; masking prompt per token at coarse grids breaks layout. Optional `PROMPT_MASK` only from fine scales (default off) |
| Target mask `M_t` refined across denoising steps | Mask cannot be refined per step; map the window to scales ~5–8 (8x8..20x20), bounded, growth-only; freeze by scale 9 (24x24). For PIE-Bench use given mask directly/bounded |
| CFG high on whole image (7.5) | Infinity CFG 4 (2B), temperature 0.5; optional per-scale CFG |
| `M_s` inverse for background | For PIE-Bench masks `1 = edit region` already; do **not** invert; disable retain/CA refinement for background edits |
| Remove `M_t=0` | Delete-object: given mask is delete region, retain off, prompt-contrast cue only |
| Source caption not needed | Same: source row uses null prompt; PIE source prompt is optional extra for MLN/AREdit drop |

## 4. Current C2F modules on VAR (1-based scales)

- **P** Prompt: target prompt + CFG on every token, all scales.
- **B** Background blend: every scale residual upsampled to finest grid and
  blended with mask `M_fine`; background is exact source. Coarse scales stay free
  to shape new pose.
- **L** Soft source bias: optional logit bonus toward source bits on scales 1–3
  (off by default).
- **R** Mask refinement: after scales 5–8 (8x8..20x20), combine prompt-contrast
  cue D and object-word CA cue C, combine, smooth, Otsu inside dilation bound of
  `M_0`, growth-only, freeze from scale 9 (24x24).
- **S** Soft retain: from scale 9 (24x24), blocks ≥14, object queries attend to
  own K/V + source object K/V (source keys scale ≥9). Preserves appearance, not
  old pose.

The result is inpainting-like editing conditioned on the real scene: background
is preserved exactly, coarse scales set the new pose inside the mask, and late
soft retain pulls appearance back toward the source.

## 5. For PIE-Bench

- Use given RLE mask as edit region `M_0` (not object mask; do not invert).
- Target prompt = `editing_prompt` without `[...]` brackets.
- Derive `object_prompt` from changed words / `blended_word`.
- Per type: pose/content/color/material → soft retain; change-object/add/delete →
  retain off; background → retain off, no CA refinement; style/full masks excluded
  from first local-mask baseline.
- Source prompt available in PIE-Bench can be added as MLN drop/TV guidance; it is
  not required by CPAM/C2F itself.
