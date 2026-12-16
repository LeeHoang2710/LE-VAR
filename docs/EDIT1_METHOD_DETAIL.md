# edit1 method — step-by-step description of the current approach

This document describes the current implementation in the `edit1` branch
(`infinity/models/cpam_editor.py`, `tools/run_cpam_edit.py`, `scripts/edit1_aredit.sh`).
It is a training-free, coarse-to-fine edit of Infinity-2B (next-scale VAR with 32-bit
tokens) for the CPAM/IMBA `retain_object=true`, `object=foreground` setting:

- **Input:** source image, given source-region mask `M0`, target prompt.
- **Goal:** change the object's pose/action to follow the target prompt while keeping the
  same object identity, preserving the background, and leaving no old-pose ghost.

---

## 1. Scale schedule and notation

All scales in code are **zero-based**; the discussion in earlier notes sometimes uses
one-based scale numbers.

```
zero-based si : s0    s1    s2    s3    s4    s5     s6     s7     s8     s9    s10   s11   s12
grid          : 1x1   2x2   4x4   6x6   8x8   12x12  16x16  20x20  24x24  32x32 40x40 48x48 64x64
one-based     : 1     2     3     4     5     6      7      8      9      10    11    12    13
```

The method has four phases by scale:

| Zero-based scales | One-based scales | What happens |
|---|---|---|
| `s0-s2` | 1–3 | source prefix: `s0-s1` copied from source everywhere; `s2` copied from source **outside** the loose canvas and target-sampled **inside** it |
| `s2-s5` | 3–6 | target generation; source-anchored AREdit bit reassembly from `s2`; target mask `T` refinement on `s3-s5`; `s3` is free inside the loose canvas |
| `s6` | 7 | mask is frozen; soft source-object retain starts |
| `s6-s12` | 7–13 | detail/polish scales under a fixed mask `M = M0 ∪ T`; no more mask updates or running-sum rebuilds |

`REFINE_END_SCALE=6` is exclusive in the refinement loop: observed/applied scales are
`range(observe_start=3, min(6, 13)) = [3, 4, 5]`, so the target mask is modified only through
`s5` (one-based scale 6) and frozen from `s6` (16×16).

---

## 2. Inputs, rows, and masks

### 2.1 Rows in the transformer batch

The batch always represents three logical streams (the source row is present because
`needs_source_row` is true when `retain_object` or `aredit_mask` is on):

| Row | Stream | Prompt | Input tokens | Sampled? |
|---|---|---|---|---|
| `ROW_E = 0` | edit (conditional) | target prompt | running sum of edited residuals, upsampled | yes (via CFG) |
| `ROW_U = 1` | edit (unconditional) | null (`model.cfg_uncond` truncated) | same edited running sum as E | yes (CFG half) |
| `ROW_S = 2` | source | null | running sum of **source** residuals | **never**; teacher-forced with source bits |

- Row S provides the exact source reconstruction, the source K/V cache used by retain, and
  the source bit probabilities used by AREdit.
- There is no separate source text prompt; source rows use the null prompt, matching CPAM's
  empty-prompt inversion and the friend's c2f implementation.
- CFG is applied on logits after temperature, `w = 4` for Infinity-2B, `tau = 0.5`,
  `top_k = 900`, `top_p = 0.97`, `seed = 0`.

### 2.2 Masks

Given the binary input mask (after image resize/crop, foreground records use it as-is):

```
M0     = dilate(mask_input, 0.1 * sqrt(area))               # dilated source object mask (base0)
bound  = dilate(M0, 2 * REFINE_BOUND * sqrt(area))           # REFINE_BOUND=0.2 -> 0.4*sqrt(area)
T      = masks.obj                                           # current new-object target mask (from refinement)
M      = M0 U T                                              # current edit/blend mask (masks.base)
loose  = bound                                               # new-pose canvas for coarse scales
```

- `M0` is fixed and is used for:
  - source-object keys in soft retain (`k_obj`: `M0` area fraction > 0.5),
  - defining the old-pose region that must be cleared (`M0 \ T`),
  - source anchor / region of the object.
- `T` is the current target mask. It is **recomputed**, not accumulated forever: it can grow
  or shrink as `R` changes. `M = M0 ∪ T` is the edit/blend mask.
- The **loose region** `bound` is used as the blend mask until the first applied mask is
  active (`s3`); it gives the target prompt room to draw the new coarse pose before the mask
  is trusted.
- `MaskPyramid.prepare(si)` builds per-scale:
  - query foreground `q_fg`: `frac(T) > q_fg_thresh` when `T` exists, otherwise `M0`;
  - source keys `k_obj` per scale: `frac(M0) > k_obj_thresh` (0.5), concatenated across cached
    source scales (`retain_src_min_scale=0`; SOS always visible);
  - prompt weight `q_w = frac(T)` (used only if `prompt_mask` is enabled; it is off by
    default);
  - vacated mask `vac = frac(M) > q` and `frac(T) < vacate_thresh` (used only if vacuum
    options are enabled; off by default).

---

## 3. The per-scale loop

The main loop is `cpam_edit()` in `infinity/models/cpam_editor.py`. At each scale `si`:

### 3.1 Prepare masks and run the 32 blocks

1. `masks.prepare(si)` builds the current scale's query/key masks from the mask state left by
   the previous scale.
2. Run every `CrossAttnBlock` through `edited_block()`:
   - **AdaLN** per row (target/null/null; row E can mix target/null per token if routing/prompt
     mask is active; `route=0` means target prompt on every token of row E).
   - **Self-attention** with `edited_self_attention()`:
     - all rows run normal self-attention over their own K/V cache across all scales;
     - if `retain_object` and `si >= RETAIN_START_SCALE` and `layer_idx >= retain_start_layer`
       (= round(0.45 × 32) = 14, so blocks 14–31), queries in `q_fg = T` for rows E/U
       additionally attend to source row S object keys (`k_obj` from `M0`) in the **same
       softmax** as their own K/V (**soft retain**: own K/V + source object K/V, not
       replacement; no source logit bias; RoPE kept);
     - with the current defaults retain starts at zero-based `s6` (16×16, one-based scale 7),
       though `RETAIN_START_SCALE` can be overridden;
   - **Cross-attention** to the target prompt (row E) / null (rows U, S); during scales
     `s3-s5`, blocks 8–23 (`refine_layer_start_frac=0.25`, `refine_layer_end_frac=0.75`)
     also collect row-E cross-attention probabilities to the object's content tokens for the
     spatial mask cue (the projection helper `ca_probs`/`token_maps`);
   - **FFN**, as in Infinity.

### 3.2 Logits and CFG

After all blocks:

- Row-E, row-U (and row-S when the AREdit window is active) logits are computed with
  `edited_logits()`; the helper handles any number of rows (E, U, S) and the head AdaLN.
- Raw row-E/row-U logits before temperature give the prompt-contrast cue:
  ```
  D_cue = mean_bits( | P_E(source_bit) - P_U(source_bit) | )     # before temperature
  ```
- CFG: `logits = w * (logits_E / tau) + (1-w) * (logits_U / tau)`.
- Source labels for the scale come from `vae.encode(image)[3]` (teacher-forced source bits).

### 3.3 AREdit adaptive bit mask (`s3-s5`)

When `aredit_mask=1` and `si in [aredit_start_scale, aredit_end_scale]` (`[3, 5]`), row-S
logits are also computed. Using raw (pre-temperature/CFG) logits:

```
p_tgt = softmax(logits_E)[source_bit_label]        # target-prompt probability of the source bit
p_src = softmax(logits_S)[source_bit_label]        # source-row probability of the source bit
drop  = p_src - p_tgt
editable_bit = drop > AREDIT_BIT_THRESH           # tau = 0.05
```

Implementation: `aredit_bit_drop()` returns `(bit_mask [L,d'], token_score [L], drop,
p_src, p_tgt)`. `token_score` is the fraction of editable bits per token; it is computed but **not** used to
build the spatial mask. The **spatial** mask is derived from CA/D (Section 3.4), because
mapping the sparse bit-drop score to spatial coverage previously over-expanded the mask.

### 3.4 Spatial target mask refinement (`s3-s5` only)

Refinement runs **before sampling/blending** at each of `s3, s4, s5`. It uses the current
scale's CA and D cues (the script uses `REFINE_ALPHA=1`, i.e. CA-only; D is logged):

1. **Cue C (cross-attention):** for each (head, object content token), min-max normalise the
   attention map over positions, average over object tokens and heads, over blocks 8–23;
   shape `h_k × w_k` on the current scale token grid.
   `REFINE_CA_MODE=token`, `REFINE_CA_TOKENS=content` (function words/article removed from
   `object_prompt`; sentencepiece pieces grouped into words).
2. **Cue D (prompt contrast):** `D_cue` above.
3. Combine: `E_cue = alpha * qnorm(C) + (1-alpha) * qnorm(D)`, with `qnorm(x) =
   clip(x / quantile(x, 0.99), 0, 1)`. In the script `alpha=1`, so the spatial mask is driven
   by token cross-attention; D is available as a fallback/ablation.
4. Interpolate `E_cue` to the finest VAE grid and accumulate with momentum
   `REFINE_BETA=0.5`:
   ```
   R = E_f                    if first observed scale
   R = (1 - beta) * R + beta * E_f
   ```
   The observation window is `s3, s4, s5`; `R` starts at `s3`.
5. Threshold `R` inside `bound` by Otsu (`REFINE_THRESH=-1`):
   ```
   R_pix = bilinear(R -> image pixels)
   thr   = Otsu(R_pix[bound])
   grow  = (R_pix > thr) & bound
   grow  = close(grow, radius=REFINE_CLOSE_PX=8) & bound   # morphological closing fills holes/gaps
   T     = grow            if grow is non-empty
   masks.obj = T
   masks.base = M0 U T
   ```
   No coverage floor is forced (`AREDIT_INIT_COVERAGE=0`; the old 35%-of-bound floor was
   removed because it produced 35–68% image masks and locked them in).
6. `T` can change between `s3`, `s4`, `s5`. From `s6` on, refinement does not run and the
   mask is frozen.

### 3.5 Loose phase, rebuild, and residual blending

The key timing rule is:

- **`s3` (first applied mask scale):** `T` is updated before sampling/blending, but the loose
  phase remains active for the `s3` residual blend (`masks.region = bound`, so the blend mask
  is still the loose canvas `bound`). The `s3` residual is therefore free inside the dilated
  source-object canvas, allowing a new coarse pose to form. AREdit bit reassembly is skipped
  on `s3` so it cannot preserve the old pose before the new pose exists.
- **`s4`:** `T` is recomputed from `R` accumulated over `s3+s4`; the loose phase ends
  (`masks.region = None`); the previous running sum is rebuilt with the new mask:
  ```
  summed_e = M * summed_e + (1 - M) * summed_s
  ```
  (residuals outside the new `M` are replaced by the exact source sum), the current residual
  is blended with `M`, and AREdit bit reassembly is active inside `T`.
- **`s5`:** same as `s4`: `T` recomputed, previous running sum rebuilt with the updated
  `M = M0 ∪ T`, residual blended, AREdit reassembly active inside `T`.
- **`s6-s12`:** no mask update and no rebuild; every residual is blended with the frozen
  mask `M` and added; detail scales work on a stable support.

Blending formula on the finest VAE grid:

```
m_i = area_resize(blend_mask, finest VAE grid)        # blend_mask = bound on s3, else M
up_e = m_i * up(edit_residual) + (1 - m_i) * up(source_residual)
summed_e += up_e
summed_s += up(source_residual)
```

`summed_s` is always the exact source running sum (`recon` output).

### 3.6 Source-prefix scales (`s0-s2`)

- `s0` (1×1) and `s1` (2×2): residuals are **source** (`bits = bits_src`) everywhere.
- `s2` (4×4): with `LOOSE_FREE_LAST_KEEP=1` and `loose_region='bound'`, the source is kept
  outside the loose canvas, and **target-sampled bits are used inside the loose canvas**:
  ```
  bits = target_bits   where token overlaps `bound`
         source_bits   elsewhere
  ```
  This gives the coarse pose room to change inside the object canvas while keeping
  `KEEP_SCALES=3` for the source prefix/background. `s0-s1` remain source everywhere.
- Blending starts at `si >= max(keep_scales, blend_start_scale) = 3`.
- At `s2`, because `s2 < keep_scales`, the target-sampled bits are selected directly by this
  token rule (no blend at `s2`).

### 3.7 Source-anchored AREdit bit reassembly (`s2-s5`)

When `aredit_reassembly=1` and `si >= AREDIT_START_SCALE=2`, the sampled target bits are reassembled
on the current token grid before patchify. The spatial gate is `M0` at `s2` (no target mask exists
yet) and the current target mask `T = masks.obj` at `s3-s5`:

```
gate_tok = area_fraction(gate on token grid) > q_fg_thresh
flip_source = editable_bit & (p_tgt(source_bit) <= AREDIT_FLIP_MAX_PROB)   # 0.25
keep_source = (~flip_source) & gate_tok
idx = where(keep_source, source_bits, sampled_target_bits)
```

- Inside the gate: source bits are kept **by default** (colour/breed/coat/face). A bit flips to the
  target sample only if `drop > tau` (0.05) AND the target strongly prefers the opposite bit
  (`p_tgt(source_bit) <= 0.25`).
- Applying this from `s2` is essential: the trajectory images showed the breed/colour changed by
  scale 4 (`s3`), before the old `s4-s5`-only reassembly could act; bit anchor now protects `s2-s5`.
- At `s2` the gate is `M0` (source object); target bits are still free outside `M0` inside the loose
  canvas for new pose extension. At `s3-s5` the gate is `T`; vacated old-pose cells outside `T` do not
  keep source bits.
- After `s5` reassembly stops; `s6+` samples pure target bits under the frozen mask.

### 3.8 Decode and outputs

After `s12`:

```
edited  = vae.decode(summed_e)
recon   = vae.decode(summed_s)
mask    = masks.base          # M0 U final T
mask_obj = masks.obj          # final T
```

Saved files per record: `source.png`, `recon.png`, `mask_input.png`,
`refine_edited.png`, `refine_mask_pred.png` (M), `refine_mask_obj.png` (T),
`refine_grid.png`, `refine_maps.png`, `refine_maps.npz` (C/D/E/R/M per scale,
thresholds, blend masks), plus `results.jsonl` and `args.json`.

---

## 4. Current defaults in `scripts/edit1_aredit.sh`

| Variable | Default | Meaning |
|---|---|---|
| `KEEP_SCALES` | 3 | copy source residuals for `s0-s2`; `s2` is freed inside the loose canvas by `LOOSE_FREE_LAST_KEEP` |
| `LOOSE_FREE_LAST_KEEP` | 1 | target-sample `s2` (4×4) inside the loose canvas; source outside |
| `AREDIT_MASK` | 1 | enable AREdit source-vs-target bit-drop mask |
| `AREDIT_START_SCALE` / `AREDIT_END_SCALE` | 2 / 5 | zero-based `s2-s5` (one-based scales 3–6) |
| `AREDIT_BIT_THRESH` | 0.05 | `tau` on `p_src(source_bit) - p_tgt(source_bit)` |
| `AREDIT_INIT_COVERAGE` | 0 | disabled (deprecated coverage floor) |
| `AREDIT_REASSEMBLY` | 1 | source-anchored bit reassembly from `s2-s5` (gate `M0` at `s2`, `T` at `s3-s5`) |
| `AREDIT_FLIP_MAX_PROB` | 0.25 | flip source bit only if target assigns it probability ≤ 0.25 (strong opposite) |
| `REFINE_OBSERVE_START` / `REFINE_APPLY_START` | 3 / 3 | observe and update `T` from `s3` |
| `REFINE_END_SCALE` | 6 | refinement window stops before `s6`; `s3,s4,s5` only, then frozen |
| `REFINE_BOUND` | 0.2 | growth bound = dilation of `M0` by `2*0.2*sqrt(area)` |
| `REFINE_BETA` | 0.5 | `R` momentum per observed scale |
| `REFINE_ALPHA` | 1 | CA cue weight (D weight 0 in the current script) |
| `REFINE_CA_MODE` / `REFINE_CA_TOKENS` | token / content | per-token normalized CA maps, content words |
| `REFINE_CLOSE_PX` | 8 | morphological closing radius on `grow`/`T` |
| `REFINE_PRIOR` | 0 | no blur prior for `R` |
| `LOOSE_REGION` | bound | loose canvas = dilated `M0` bound |
| `RETAIN_MODE` | soft | own K/V + source object K/V in one softmax |
| `RETAIN_START_SCALE` | 6 | zero-based `s6` = 16×16 (one-based scale 7) |
| `RETAIN_SRC_MIN_SCALE` | 0 | source object keys from all source scales |
| `RETAIN_START_LAYER_FRAC` | 0.45 | blocks 14–31 (depth 32) |
| `CFG` / `TAU` | 4.0 / 0.5 | Infinity-2B generation settings |
| `VARIANTS` | refine | mask refinement variant |
| `RETAIN_FILTER` / `OBJECT_FILTER` | true / foreground | dataset selection |
| `SAMPLE_MIX` | dog:2,cat:2,other:1 | default 5-case selection |
| `LIMIT` | 5 | use `SAMPLE_MIX= LIMIT=-1` for all 42 retain+foreground |

Additional fixed/config defaults in `EditConfig`/driver: `route=0`, `blend_bg=1`,
`blend_start_scale=0`, `src_bias=0`, `prompt_mask=0`, `vacate_bg_kv=0`,
`retain_bg_kv=0`, `retain_src_logit=0`, `retain_src_rope=1`, `q_fg_thresh=0`,
`k_obj_thresh=0.5`, `mask_dilate=0.1`, `refine_layer_start_frac=0.25`,
`refine_layer_end_frac=0.75`.

---

## 5. Why the design has these pieces

### 5.1 Why the target mask is independent of the AREdit bit mask

AREdit's mask is a **per-bit** decision `[p_src(R_k) - p_tgt(R_k) > tau]` inside a token
code; it decides which bits change. Our first version mapped the per-token fraction of
flippable bits to a spatial mask with a 35%-coverage floor over `bound`. That was invalid:
`bound` can cover most of the image, the bit-drop score is sparse, and the mask became
20–68% of the image and persisted via growth-only union. The spatial target region now comes
from CA/D refinement, and AREdit is used where it belongs: per-bit reassembly inside `T`.

### 5.2 Why the mask is frozen after scale 6

Earlier the mask was refined through `s12` and the running sum was rebuilt on every mask
change. Late mask fluctuations cut/wiped already-generated detail (limbs, fur), causing the
blurry/non-realistic results. With modification only through `s5` (one-based scale 6) and
freezing afterwards, detail scales `s6-s12` work on a stable support.

### 5.3 Why `s2` is freed inside the loose canvas

With `KEEP_SCALES=3` and no change, the 4×4 residual fixes the coarse stance. Pose-changing
prompts (sitting dog, sitting cat, turning bird, opening box, clapping person) cannot
override a source-locked 4×4 pose; only local attribute changes survive. Keeping `s0-s1`
source everywhere and `s2` source outside the loose canvas preserves the background/source
prefix while letting the target prompt draw a new coarse pose inside the object canvas.

### 5.4 Why retain starts at `s6`

Soft retain adds source-object K/V to edited queries. Starting it at coarse scales (`s5`)
pulls the old pose back while the new pose is still being formed. Starting at `s6` (after
the mask is frozen at `s5`) lets pose formation finish first, then retain recovers
appearance/identity at detail scales. Retain queries are restricted to `T` (new-object
support), not `M0` or the full historical union.

### 5.5 Why reassembly is source-anchored (`p_tgt <= 0.25` to flip)

Sampling only some bits from source and others from target can create a code that is neither the source nor a clean target token, causing hybrid/melted detail. The earlier rule flipped every source bit whose drop exceeded 0.05 or whose target probability fell below 0.5; because the target prompt only says "a dog" (no breed), it flipped breed/colour bits at `s2-s3` and produced a different dog. The current rule keeps source bits inside the gate by default and flips only when target strongly prefers the opposite (`p_tgt <= 0.25` AND `drop > 0.05`), applied from `s2` through `s5`.

### 5.6 What was inherited from CPAM / c2f / r20, and what is different

- **Original CPAM (diffusion):** per-token prompt routing, background source attention,
  hard retain from scale 2. The friend found this fails on Infinity's residual next-scale
  model; `edit1` starts from the friend's **c2f** port, not the original CPAM diffusion
  algorithm.
- **c2f edits kept:** prompt on every token (`route=0`), source row S teacher-forced with
  source bits as exact inversion, finest-VAE-grid hard background blending, soft retain,
  mask refinement with CA token maps + prompt contrast D, growth bounded around `M0`.
- **r20-style choices kept/adapted:** loose bound canvas (`LOOSE_REGION=bound`), CA token
  maps over blocks 8–23, all heads, `REFINE_BETA=0.5`, content-word tokens, Otsu inside the
  bound.
- **edit1 additions/changes:** AREdit per-bit drop mask + reassembly, significant-mask
  handling at scale 4, spatial mask update only through scale 6 then frozen, no historical
  growth-union mask, `T`-only retain queries, `M0 ∪ T` current blend mask, running-sum
  rebuild only on `s4/s5`, target-mask gating of reassembly, min-target-probability check,
  `s2` freed inside the loose canvas, and face/detail-preserving late-scale behavior.

---

## 6. Current limitations and open items

1. **`KEEP_SCALES=3` still preserves `s0-s1` and source outside the loose canvas.** For the
   hardest global pose changes, if `s2`-inside-canvas is still insufficient, `KEEP_SCALES=2`
   is the next lever (it frees `s2` everywhere under the loose blend).
2. **Model prior limits:** prompts like "sleeping cat" or "sitting giraffe" may be only
   partially achievable by Infinity-2B even free-generated; use `tools/free_gen_check.py`
   to identify such cases before treating them as mask failures.
3. **Identity vs pose:** bit reassembly preserves identity where target agrees, but a
   large pose change often needs substantial bit flips; `tau`, `AREDIT_MIN_KEEP_PROB`, and
   retain start scale are the main trade-off knobs.
4. **Vacated old-pose region `M0 \ T`:** this region remains inside the edit mask `M0 ∪ T`
   but has no dedicated background prompt (the driver has only target and null text).
   `PROMPT_MASK`/`VACATE_BG_KV` options exist in the code but are off by default because a
   null-prompt vacated region produces flat color; a background caption/prompt is the
   natural next improvement.
5. **Mask cue quality:** CA token maps over blocks 8–23 are broad; the mask still relies on
   Otsu inside the bounded region and morphological closing. We have not ported the
   attention-layer findings/AREedit bit threshold schedules from other models verbatim.
6. **Evaluation:** run `tools/score_edits.py` (CLIP-T gain, DINO identity) and
   `tools/montage_runs.py`; inspect `refine_maps.png` thresholds and `refine_mask_obj.png`
   holes; the earlier 5-case artifacts are available under `edit1_5cases/`.

---

## 7. How to run

```bash
cd /workspace/LE-VAR
source scripts/env.sh

# 5 sample retain=true foreground cases: 2 dog, 2 cat, 1 other
VARIANTS=refine OUT_DIR=outputs/edit1_5cases \
  bash scripts/edit1_aredit.sh

# all 42 retain=true foreground records
SAMPLE_MIX= LIMIT=-1 VARIANTS=refine OUT_DIR=outputs/edit1_42cases \
  bash scripts/edit1_aredit.sh

# score and visualize
python3 -I tools/score_edits.py --out outputs/edit1_42cases/scores.csv outputs/edit1_42cases
python3 -I tools/montage_runs.py --variant refine \
  --out outputs/edit1_42cases/montage.png outputs/edit1_42cases

# per-record scale trajectory sheet (source row / target row, scales 1..13),
# saved as <record_dir>/refine_trajectory.png
python3 -I tools/render_trajectory.py \
  --out_dir outputs/edit1_42cases \
  --vae_path weights/infinity_vae_d32reg.pth \
  --vae_type 32 --variants refine
```

Key code locations:

- `infinity/models/cpam_editor.py` — `EditConfig`, `MaskPyramid`, `edited_self_attention`,
  `edited_block`, `edited_logits`, `aredit_bit_drop`, `close_mask_px`, `cpam_edit`.
- `tools/run_cpam_edit.py` — CLI, dataset selection (`select_records`, `record_category`,
  `parse_sample_mix`), saving, `edit_config`.
- `scripts/edit1_aredit.sh` — edit1 experiment defaults.
- `scripts/edit_cpam.sh` — environment-to-CLI bridge.
- `tools/render_trajectory.py` — post-hoc trajectory visualisation (re-encodes source and
  edited PNGs with Infinity VAE and decodes cumulative sums at scales 1–13).
- `docs/EDIT1_AREDIT_MASK.md` — earlier notes/setup/troubleshooting; this file is the
  current step-by-step method description.
