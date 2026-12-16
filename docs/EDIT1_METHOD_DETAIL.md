# edit1 current method — detailed description

This document describes the exact training-free editing pipeline in the current `edit1` checkout
(commit `359c006` plus automatic trajectory rendering). Scale numbers in this document are
**1-based, 1..13**, matching the trajectory figures. Code/CLI internals still use zero-based
`si = scale - 1`; the env-var mapping is noted where relevant.

## 1. Goal

Input:

- source image `x_src`
- source object mask `M_0` (the foreground object to keep, `retain_object=true`, foreground case)
- target text prompt `t` (e.g. `A photo of a sitting dog.`)

Output: edited image `x_edit` where the object changes pose/action following `t`, while keeping the
same object identity (same breed/coat/animal as much as possible), preserving the background, and
avoiding old-pose ghosting.

Backbone: Infinity-2B at 1M pixels, 13 next-scale VAR scales, 32-bit bitwise visual tokens, 32
transformer blocks. Everything is inference-only (`torch.no_grad`), no training.

## 2. Scale schedule (1-based)

| Scale | Grid | VAE grid | Role in edit1 |
|---|---|---|---|
| 1 | 1×1 | 1×1 | copied from source |
| 2 | 2×2 | 2×2 | copied from source |
| 3 | 4×4 | 4×4 | source-dominant, small strong-flip budget |
| 4 | 6×6 | 6×6 | per-bit mutual agreement on overlap T∩M0 + free target cells T\M0 |
| 5 | 8×8 | 8×8 | AREdit reassembly gated to target mask `T` |
| 6 | 12×12 | 12×12 | AREdit reassembly gated to `T`; mask frozen after this scale |
| 7 | 16×16 | 16×16 | target generation + soft source retain |
| 8 | 20×20 | 20×20 | target generation + soft source retain |
| 9 | 24×24 | 24×24 | target generation + soft source retain |
| 10 | 32×32 | 32×32 | target generation + soft source retain |
| 11 | 40×40 | 40×40 | target generation + soft source retain |
| 12 | 48×48 | 48×48 | target generation + soft source retain |
| 13 | 64×64 | 64×64 | target generation + soft source retain; final image |

Current script values are zero-based code indices:

- `KEEP_SCALES=3`, `LOOSE_FREE_LAST_KEEP=1`, `SCALE3_KEEP_SOURCE=1`
- `AREDIT_START_SCALE=2` (scale 3), `AREDIT_END_SCALE=5` (scale 6)
- `REFINE_OBSERVE_START=3`, `REFINE_APPLY_START=3` (scale 4), `REFINE_END_SCALE=6` (scale 7 exclusive)
- `RETAIN_START_SCALE=5` (scale 6), `RETAIN_START_LAYER_FRAC=0.45` (block 14)
- `LOOSE_REGION=bound`

## 3. Batch rows, prompts, and null text

Every forward pass has three rows (batch size 3):

- **row E (0)**: edit stream with the target prompt.
- **row U (1)**: edit stream with Infinity's null prompt; used only as the unconditional half of CFG.
- **row S (2)**: source stream with null prompt, teacher-forced with the source image bits at every
  scale. It supplies:
  - source-row bit probabilities for AREdit (`p_src`),
  - cached source K/V for soft retain.

Sampling/CFG:

- `cfg w = 4`, `tau = 0.5`, `top_k = 900`, `top_p = 0.97`, seed `0`, bf16.
- CFG is merged on the logits of rows E and U only.

What is **not** enabled from original CPAM:

- `route=0`: row E receives the target prompt on every token, not per-token target/null routing.
- `prompt_mask=0`, `vacate_bg_kv=0`, `retain_bg_kv=0`.
- `retain_mode='soft'`, not CPAM hard source-object-only attention.
- Background blend is on (`blend_bg=1`), whereas the original CPAM port used `blend_bg=0`.

## 4. Masks and mask refinement

### 4.1 Input mask

`M_0` is the CPAM foreground mask, transformed with the same resize + center-crop as the image and
dilated by `mask_dilate=0.1` (kernel = `0.1 * sqrt(area)`).

### 4.2 Masks in `MaskPyramid`

- `base0 = M_0`: fixed source object support. Source keys for retain use `M_0`.
- `obj = T`: current target/new-object map from mask refinement.
- `base = M_0 ∪ T` (once `T` exists): the current edit/blend support.
- `region`: optional loose blend region (`Dil(M_0)` by `2 * refine_bound = 0.4 * sqrt(area)`),
  used while the coarse pose is forming.
- Retain queries use `T` only (not the old silhouette).

### 4.3 Refinement cue and schedule

Refinement is active (observe + apply) on **scales 4–6 (6×6, 8×8, 12×12)**; the mask is frozen from
scale 7 onward.

At each refined scale:

- **Cue C (cross-attention token map)**: row E's cross-attention probabilities over the target
  prompt content tokens (`REFINE_CA_MODE=token`, `REFINE_CA_TOKENS=content`, blocks 8–23, all heads).
  Each (head, token) map is min–max normalized over positions and averaged.
- **Cue D (prompt contrast)**: `mean_bits |p_E - p_U|` on raw row E vs row U logits.
- Current weight: `REFINE_ALPHA=1` → `E = C` only (D is computed/logged but weight 0).
- Normalization by 99th percentile, then accumulated with `R = (1 - beta) * R + beta * E` with
  `REFINE_BETA=0.5`.
- Threshold inside the bound `Dil(M_0)` with Otsu (`REFINE_THRESH=-1`).
- `T = (R > thr) & bound`; `masks.obj = T`; `M = max(M_0, T)`.

### 4.4 Loose phase

- `LOOSE_REGION=bound` sets `region = bound` before the loop.
- At **scale 4 (6×6)** the loose canvas is still active: the target residual is blended inside the
  dilated bound instead of the old mask; the running sum is not rebuilt with `M` yet.
- At **scale 5 (8×8)** the loose phase closes: `region` is removed and the running sum is rebuilt
  with `M = M_0 ∪ T`. Scales 5–6 update `T` and rebuild with `M`.
- From scale 7 onward, no mask update/rebuild occurs; `T` is frozen.

## 5. AREdit bit comparison and reassembly

AREdit is active on **scales 3–6 (4×4, 6×6, 8×8, 12×12)** (`aredit_mask=1`). At each such scale the
code evaluates logits for rows E, U, and S, and before CFG/temperature computes:

```text
p_tgt = softmax(logits_E) at the source bit label
p_src = softmax(logits_S) at the source bit label
drop  = p_src - p_tgt
bit_mask = drop > AREDIT_BIT_THRESH          # tau = 0.2
```

`aredit_token_score` is the fraction of editable bits per token.

### 5.1 Scale 3 (4×4): source-dominant with a small change budget

`LOOSE_FREE_LAST_KEEP=1` and `SCALE3_KEEP_SOURCE=1`:

- Gate = loose bound `region`.
- Start from **source bits** inside the gate.
- A source bit may flip to the sampled target bit only if the target strongly prefers the opposite:
  - `drop > 0.2` (`AREDIT_BIT_THRESH`), and
  - `p_tgt(source_bit) <= 0.25` (`SCALE3_FLIP_MAX_PROB`).
- A token's strong-flip score is the fraction of its bits satisfying that condition. Only the
  top `ceil(SCALE3_CHANGE_BUDGET * number_of_gate_tokens)` tokens are allowed to flip any strong
  bits. With `SCALE3_CHANGE_BUDGET=0.25`, at most 25% of gate tokens change.
- All other gate tokens/bits stay source; outside the gate, bits are source.

So scale 3 changes only a small, strongly motivated subset of coarse bits; most coarse
colour/identity content remains from the source.

### 5.2 Scale 4 (6×6): per-bit mutual agreement on overlap + free new-pose cells

- Target bits are sampled from the target prompt; mask refinement runs at scale 4 and produces the
  first target mask `T` from the CA token map.
- Then AREdit reassembly runs inside `T` in overlap mutual-agreement mode
  (`SCALE4_SOURCE_DOMINANT=1`):
  ```text
  overlap = T ∩ M0
  agree = (p_src(source_bit) >= SCALE4_MIN_KEEP_PROB)
          & (p_tgt(source_bit) >= SCALE4_MIN_KEEP_PROB)
  keep_source = overlap & agree
  ```
  - Each bit decides independently (no token budget): on overlap `T ∩ M0`, a source bit is kept
    only when both source and target assign it probability >= 0.5 (`SCALE4_MIN_KEEP_PROB`).
  - Target-opposed pose bits on overlap flip to the target sample; tokens in `T` but not in `M0`
    (`T \ M0`, newly occupied pose cells) keep target bits freely.
  - Old target-agreement mode is still available by setting `SCALE4_SOURCE_DOMINANT=0
    SCALE4_KEEP_SOURCE=1`.
- Blending uses the loose bound region (`region`), so the new pose can form outside the old mask
  while source background outside the bound remains exact source.

### 5.3 Scales 5–6 (8×8, 12×12): AREdit reassembly gated to `T`

After the pose is formed, AREdit reassembly runs inside the current target mask `T`:

```text
keep_source = (~bit_mask) & token_in_T
idx = where(keep_source, source_bits, sampled_target_bits)
```

- A source bit is kept where source and target do not disagree by more than `tau=0.2`.
- Bits where target strongly prefers the opposite flip to the target sample.
- No target-agreement probability threshold (`p_tgt >= 0.5`) is applied in the current version;
  this is why low-confidence source bits can still survive.
- Scale 5 closes the loose phase and rebuilds the running sum with `M`; scale 6 rebuilds again after
  its mask update. Mask is frozen from scale 7.

### 5.4 Scales 7–13

No AREdit comparison/reassembly. Bits come from the target prompt stream (except source retain
attention described below), blended with `M` outside the object.

## 6. Background blending and residual accumulation

The VAE visual tokens are LFQ bit labels; `indices_to_codes` converts each scale's sampled bits to
a residual code. Each residual is upsampled to the finest VAE grid (`64×64`) and accumulated:

```text
summed_e = sum of upsampled edit residual codes
summed_s = sum of upsampled source residual codes
```

For scales ≥ 4 (when `blend_bg=1` and `si >= keep_scales`):

```text
m_i = area_fraction(region if loose else M, finest VAE grid)
up_e = m_i * up_e + (1 - m_i) * up_s
```

- Before scale 4, the mixed source/scale-3 bits produce the residual directly.
- At scale 4, `m_i` uses the loose bound region.
- At scales 5–6 and later, `m_i` uses `M = M_0 ∪ T`.
- Whenever `T`/`M` changes at scales 5–6, the previous running sum is rebuilt:
  `summed_e = M * summed_e + (1 - M) * summed_s`.
- Outside `M`, the final image is exact source residual (background preserved).
- There is no dedicated vacated-region (`M_0 \ T`) background fill in this version.

## 7. Identity mechanism: soft source retain

For `retain_object=true` records, from **scale 6 (12×12)** onward (env `RETAIN_START_SCALE=5`) and
transformer blocks **14–31** (`0.45 * 32 = 14`), target-mask queries (`T` tokens) perform soft
attention to:

- their own K/V cache across all scales, plus
- source-row object K/V (`source key mask` built from `M_0`, all scales because
  `RETAIN_SRC_MIN_SCALE=0`, SOS always visible).

Current details:

- `RETAIN_MODE=soft`: own + source K/V concatenated in one softmax.
- `RETAIN_SRC_ROPE=1`: source keys keep their original 2D RoPE positions (existing behaviour).
- `RETAIN_SRC_LOGIT=0`: plain concatenation, no extra bonus on source keys.
- `route=0`: no background-to-source-background attention; vacated/background tokens use the
  standard edit attention.

Because retain starts at scale 6 and scale 4–5 already form the pose and head/face, source identity
from attention is late: it helps coat/detail but cannot fully correct a generic head generated
earlier.

## 8. Outputs

Per record folder `<out_dir>/<idx>_<stem>/`:

- `source.png`, `mask_input.png`, `recon.png`
- `refine_edited.png`: final edited image (decoded from `summed_e`)
- `refine_mask_pred.png`, `refine_mask_obj.png` (target mask `T` if available)
- `refine_grid.png`: source / recon / mask overlays / edited
- `refine_maps.png`, `refine_maps.npz`: refinement C/D/E/R/M maps and blend masks
- `refine_trajectory.png`: automatically rendered source vs edited scale-trajectory sheet
  (re-encoded with Infinity VAE; rows source/target, columns given mask + scales 1–13)
- `<out_dir>/results.jsonl`, `args.json`

Trajectory rendering is on by default (`TRAJECTORY=1` in `scripts/edit_cpam.sh`). It re-encodes
`source.png` and `refine_edited.png` with the VAE and decodes the cumulative residual after each
scale; it is a post-hoc visualization of the final images, not the exact hidden generation path.

## 9. Run commands

From repo root on the GPU server:

```bash
# 5 retain_object=true foreground cases: 2 dog, 2 cat, 1 other
VARIANTS=refine OUT_DIR=outputs/edit1_5cases bash scripts/edit1_aredit.sh

# all 42 retain_object=true foreground cases
LIMIT=-1 VARIANTS=refine OUT_DIR=outputs/edit1_42cases bash scripts/edit1_aredit.sh

# faster: skip trajectory rendering
TRAJECTORY=0 LIMIT=-1 VARIANTS=refine OUT_DIR=outputs/edit1_42cases bash scripts/edit1_aredit.sh

# render trajectories later from existing outputs
python3 tools/render_trajectory.py --out_dir outputs/edit1_42cases \
  --variants refine --vae_path weights/infinity_vae_d32reg.pth --vae_type 32
```

## 10. Current observed problems (from the 5-case test)

1. **Local source-bit ghosting at scales 5–6**
   - IMBA017 cat: extra ear/horn spikes above the head.
   - IMBA000 dog: strange hind leg/paw area and purple smear.
   - IMBA019 Shiba: purple/white ghost patch at hind leg/groin.
   - IMBA040 cat: fused/extra paws and odd leg anatomy.
   Cause: scale 5–6 reassembly keeps source bits whenever `drop <= 0.2`, even when target assigns
   the source bit a low probability (e.g. `p_src=0.5, p_tgt=0.3`); old ear/limb bits at coordinates
   inside `T` survive. `M_0 \ T` also has no dedicated background cleanup.

2. **Head/face identity split on the dog**
   - IMBA000: German-shepherd body/saddle preserved, but the head/face/ears look like a generic
     light-brown retriever-like dog.
   Cause: scale 3 keeps coarse source identity, scale 4 forms the new pose/head freely from a
   generic prompt (`sitting dog` has no breed), and soft retain only starts at scale 6.

3. **Fused/sharp detail artifacts**
   - Paws/toes slightly merged, eyes/face soft, fur transition between source body and generated
     head/limbs not fully natural.
   - Likely due to mixed source/target bits at overlapping coordinates and late detail scales.

## 11. Smallest identity-focused improvements to test next

Ordered from lowest to highest implementation effort:

1. **Add target-agreement check to scales 5–6 reassembly** (small code change):
   keep a source bit only if `drop <= 0.2` **and** `p_tgt(source_bit) >= 0.5` (or 0.6). This keeps
   confident identity bits but flips old-pose/low-confidence bits that cause extra ears/limbs.
2. **Start soft retain one scale earlier** (env only):
   `RETAIN_START_SCALE=4` in current zero-based env = retain from **scale 5 (8×8)**, after the pose
   is formed at scale 4. This gives source object K/V a chance to affect the face/head.
3. **Strengthen soft retain** (env only):
   `RETAIN_SRC_LOGIT=0.3`–`0.5`, or `RETAIN_START_LAYER_FRAC=0.4` (earlier blocks, from block ~13).
   Watch for pose suppression / old-pose pull.
4. **Tighten scale 3 change budget** (env only):
   `SCALE3_CHANGE_BUDGET=0.15` (default 0.25) for stronger coarse identity; pose still has scale 4
   freedom. Conversely raise it if pose becomes too weak.
5. **Stop AREdit reassembly one scale earlier** (env only):
   `AREDIT_END_SCALE=4` in zero-based env = reassembly on scales 3–5 only; scale 6 (12×12) details
   generated freely. Test whether ghost ears/limbs disappear.
6. **If ghosting persists in the vacated old-pose region**, test existing routing flags:
   `VACATE_BG_KV=1` (and maybe `VACATE_THRESH=0.1`) and/or `PROMPT_MASK=1`, or add a localized
   latent background fill for `M_0 \ T` only. Do not combine with global changes.

Recommended first test (identity-focused, all existing env except one code change):

```bash
# after adding p_tgt >= 0.5 check to scales 5-6 reassembly:
RETAIN_START_SCALE=4 RETAIN_SRC_LOGIT=0.5 VARIANTS=refine \
OUT_DIR=outputs/edit1_5cases_identity bash scripts/edit1_aredit.sh
```
