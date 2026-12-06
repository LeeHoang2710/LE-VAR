# CPAM-style masked image editing on Infinity (VAR)

Port of **CPAM (Content-Preserving Adaptive Manipulation)** from Stable Diffusion to Infinity's
scale-wise autoregressive text-to-image model.
Goal: given a **source image**, an **object mask**, and an **edited prompt** (`target_text`), change the
masked region according to the prompt and keep everything else (identity, layout, background).

Code:

| File | What it holds |
|---|---|
| [`infinity/models/cpam_editor.py`](../infinity/models/cpam_editor.py) | the editor: rows, masks, edited block / self-attention / head, per-scale loop |
| [`tools/run_cpam_edit.py`](../tools/run_cpam_edit.py) | driver over the CPAM dataset (`data.json`) |
| [`scripts/download_weights.sh`](../scripts/download_weights.sh) | downloads Infinity, its VAE and flan-t5-xl |
| [`scripts/edit_cpam.sh`](../scripts/edit_cpam.sh) | runs the driver with the 2B (or 8B) config |

---

## 1. Background: how a prompt flows through Infinity

For text-to-image every block is a `CrossAttnBlock` ([basic.py](../infinity/models/basic.py)); there is no
separate `SelfAttnBlock`. One block runs:

```
x = x + γ1 · SA( AdaLN(x; scale1, shift1) )      # block-causal self-attention over image tokens, KV cache over scales
x = x +      CA( LN(x), text K/V )               # cross-attention: Q = image tokens, K/V = T5 tokens
x = x + γ2 · FFN( AdaLN(x; scale2, shift2) )
```

The prompt is encoded once:

```
T5 tokens → text_norm ─┬─ text_proj_for_ca  → ca_kv  (per-token text K/V, used by every cross-attention)
                       └─ TextAttentivePool → cond   (pooled vector) ─┬─ SOS token (input of scale 0)
                                                                      ├─ shared_ada_lin → gss (AdaLN γ, scale, shift; every block)
                                                                      └─ head_nm (AdaLN before the output head)
```

So text reaches the image tokens through **three** paths: SOS, AdaLN (every block + head) and cross-attention.
Unlike Stable Diffusion, swapping only the cross-attention K/V is not enough: AdaLN carries the pooled prompt too.

Each scale `i` (13 scales at 1M pixels) predicts a **residual** `r_i` (bits, `h_i × w_i × d`). Its input is the
**running sum** of the previous residuals, upsampled:

```
F_{i-1} = Σ_{k<i} up(r_k)           input of scale i  = word_embed( resize(F_{i-1} → h_i × w_i) )
final latent = F_{K-1} = Σ_k up(r_k)      → vae.decode
```

---

## 2. Inputs

One record of `data/CPAM/datasets/final_dataset_IMBA/data.json`:

| Input | Field / source | Processing |
|---|---|---|
| Source image `I_src` | `images/{img_name}` | resize + center-crop to the nearest Infinity aspect template → `vae.encode` → **`r^orig_0 … r^orig_{K-1}`** (bit labels per scale) |
| Mask `M` | `masks/{alter_mask or img stem}.png` | same resize + crop (nearest); `object == "background"` → `M = 1 − M`; dilate by `0.1·√area` (CPAM's `expand_mask`) |
| Edit prompt `T` | `target_text` | T5 → `ca_kv_tgt`, `cond_tgt`, `gss_tgt` |
| Null prompt `∅` | Infinity's learned `cfg_uncond`, cut to `len(T)` tokens (exactly what Infinity uses for CFG) | → `ca_kv_null`, `cond_null`, `gss_null` |
| Retain mode | `retain_object` | turns on foreground self-attention to the source object |
| Object tokens | `object_prompt` | token ids used by the *Expand* mask refinement |

There is **no source prompt**: like CPAM (which inverts with `""`), the source branch uses the null prompt.

---

## 3. Three rows in one batch

| Row | Name | Image-token input at scale `i` | Text | Sampled? |
|---|---|---|---|---|
| 0 | **E** (edit, conditional) | `embed(up(Σ_{k<i} r'_k))` | `T` on foreground tokens, `∅` on background tokens | yes (via CFG) |
| 1 | **E∅** (edit, unconditional) | same as E | `∅` | yes (via CFG) |
| 2 | **S** (source) | `embed(up(Σ_{k<i} r^orig_k))`, always the original bits | `∅` | **never**; only provides K/V |

Row S is an exact reconstruction of the source (teacher-forced with its own bits). It plays the role of
DDIM inversion in CPAM, but is exact and needs no extra pass.

**SOS.** S and E∅ start from `SOS_null = cond_null + pos_start`; E starts from `SOS_target = cond_tgt + pos_start`.

---

## 4. Inside every block (rows E and E∅)

Order: **AdaLN → self-attention → cross-attention → AdaLN → FFN**. AdaLN modulates the input of self-attention
and of the FFN (not cross-attention).

| Step | Foreground token (mask > 0) | Background token (mask = 0) |
|---|---|---|
| AdaLN (before SA) | `gss_tgt` (row E) / `gss_null` (row E∅) | `gss_null` |
| Self-attention (**Q is always the row's own**) | **own K/V** by default (the object can change). If `retain_object` (from scale `s_q`, block `l_q`): **source K/V of the object region**, which keeps identity | **source K/V of the background region**, which keeps the layout |
| Cross-attention | target prompt K/V (row E) / null (row E∅) | null prompt K/V |
| AdaLN (before FFN) | `gss_tgt` (row E) / `gss_null` (row E∅) | `gss_null` |
| Head AdaLN (`head_nm`) | `cond_tgt` (row E) / `cond_null` (row E∅) | `cond_null` |

Self-attention uses the source's K/V **always for background queries** and **only in retain mode for foreground
queries**. For a replacement such as ball → tomato the foreground queries use the row's own K/V; attending to the
source object would just reconstruct the ball.

Row S runs the unmodified block with the null prompt.

### Formulas

Let `x_r` be row `r`'s hidden states, `fg`, `bg` the query masks of the current scale, `K_S, V_S` the
**source row's** KV cache over scales `0..i`, and `κ_obj`, `κ_bg` the key masks over that cache.

AdaLN for row E, per token `p`:

```
(γ, scale, shift)_p = gss_tgt   if p ∈ fg
                      gss_null  if p ∈ bg
AdaLN(x)_p = LN(x_p) · (1 + scale_p) + shift_p
```

Self-attention for rows E and E∅ (query `q_p` from the row itself):

```
SA(q_p) = softmax( q_p · K_S[κ_bg]ᵀ ) · V_S[κ_bg]          p ∈ bg
SA(q_p) = softmax( q_p · K_S[κ_obj]ᵀ ) · V_S[κ_obj]        p ∈ fg, retain_object, i ≥ s_q, block ≥ l_q
SA(q_p) = softmax( q_p · K_own ᵀ ) · V_own                 p ∈ fg otherwise
```

Cross-attention for row E:

```
CA(x)_p = CA(LN(x)_p ; ca_kv_tgt)    p ∈ fg
CA(x)_p = CA(LN(x)_p ; ca_kv_null)   p ∈ bg
```

---

## 5. Computing the edited scale

At the end of every scale (after all blocks):

```
ℓ_E, ℓ_E∅ = head(rows E, E∅) / τ_i                         # bit logits, temperature first (as Infinity)
ℓ        = ℓ_E∅ + w_i · (ℓ_E − ℓ_E∅)                        # CFG merge on logits (Infinity: cfg_insertion_layer = 0)
r_edit   = sample(ℓ)                                        # one sample (top-k / top-p as Infinity)

r'_i = r^orig_i                                 if i < keep_scales                 (optional, VAR only)
     = fg ⊙ r_edit + bg ⊙ r^orig_i              if blend_bg                        (optional, VAR only)
     = r_edit                                   otherwise                          (faithful CPAM)

F'    += up(r'_i)          → input of scale i+1 for BOTH E and E∅ (they always share the same tokens)
F_src += up(r^orig_i)      → input of scale i+1 for S
```

After the last scale `F'` is the edited latent and `vae.decode(F')` is the edited image
(`vae.decode(F_src)` is the source reconstruction, saved for sanity checks).

Never sum the running sums: every scale outputs a residual, the final latent is one sum `Σ up(r'_i)`.

### Why two edit rows (CFG)

E∅ is not for preserving the image; it is the unconditional half of classifier-free guidance. Without it
(`w = 1`) Infinity follows the prompt weakly. Because E∅ also gets the self-attention control, background tokens
of E and E∅ see the same source context and the same null text, so `ℓ_E − ℓ_E∅ ≈ 0` on the background and
guidance only pushes the masked region. This needs the per-token AdaLN split; without it, row E's background is
modulated by the target prompt and CFG multiplies the difference by `w`.

Faithfulness to Infinity: `w·ℓ_C + (1−w)·ℓ_U` on logits after `τ` is exactly Infinity's `add_cfg_on_logits`
path; Infinity also samples once and copies the result to both rows (`last_stage.repeat(bs//B, 1, 1)`). The only
deliberate change is that E∅ receives CPAM's self-attention control, as in CPAM.

---

## 6. Masks at each scale (where is the object?)

Scale `i` is a `h_i × w_i` grid over the same image, `scale_schedule[i] = (1, h_i, w_i)`.
Token `(y, x)` covers `[y·H/h_i, (y+1)·H/h_i) × [x·W/w_i, (x+1)·W/w_i)`. The VAE builds each scale by
**area** down-sampling, so the mask is resized the same way:

```
frac_i = area_resize(M, h_i × w_i)       # fraction of each token covered by the mask
q_fg   = frac_i > 0        q_bg = ¬q_fg  # queries: any overlap is foreground (room for the edit)
κ_obj  = frac_i > 0.5                     # keys for retain mode: mostly object
κ_bg   = frac_i == 0                      # keys for background: purely background
```

- Tokens are flattened row-major: index `y·w_i + x`.
- The KV cache appends scales in order, so the key mask at scale `i` is `concat(κ_0, …, κ_i)`.
- The SOS key (position 0, the single scale-0 token) is always visible, so no query ends with an empty key set.
- With `apply_spatial_patchify` the token grid is `scale_schedule`; bits live on the 2× VAE grid, the
  `blend_bg` mask is resized to that grid.

### Expand variant (CPAM's mask refinement)

From scale `refine_start_scale` on, row E's cross-attention probabilities for the `object_prompt` tokens are
averaged over blocks and scales, min-max normalised and thresholded (`0.45`, CPAM's default). The result
replaces `M` for the remaining scales. Masks of earlier scales are kept (their keys are already cached).
This lets a sitting dog occupy a region different from the standing one.

---

## 7. Settings per edit kind (CPAM dataset, 104 records)

| Kind | Count | Mask | Foreground SA → source (`retain`) | Expand |
|---|---|---|---|---|
| Pose / attribute, same identity (`foreground`, `retain_object`) | 42 | object mask, dilated | on, scale ≥ `s_q`, block ≥ `l_q` | yes |
| Replace an object (`foreground`, not retain; + 1 `object`) | 42 | object mask, dilated | off | yes |
| Add something (`alter_mask`) | 14 | alter mask, dilated | off | yes |
| Replace the background (`background`) | 6 | `1 − object mask` | off | optional |

The driver runs both **fixed** and **expand** variants, like CPAM.

## 8. Hyper-parameters

| Name | Default | Meaning |
|---|---|---|
| `--cfg` | 4 (2B) / 3 (8B) | CFG scale `w`; comma list for one value per scale |
| `--tau` | 0.5 (2B) / 1.0 (8B) | sampling temperature |
| `--retain_start_scale` (`s_q`) | 2 | first scale of retain-mode foreground injection (CPAM: step 3 of 50) |
| `--retain_start_layer_frac` (`l_q`) | 0.45 | first block, as a fraction of depth (CPAM: layer 7 of 16) |
| `--mask_dilate` | 0.1 | dilation kernel = `mask_dilate · √area` |
| `--k_obj_thresh` | 0.5 | `κ_obj = frac > k_obj_thresh` |
| `--keep_scales` | 0 | VAR only: copy the first `n` scales from the source |
| `--blend_bg` | 0 | VAR only: replace background bits with the source bits |
| `--refine_start_scale` | 3 | Expand: first scale whose CA maps are collected |
| `--refine_thresh` | 0.45 | Expand: threshold on the normalised CA map |

Order of impact when tuning: `keep_scales`, `cfg`, `retain_start_scale / layer`, mask thresholds.

## 9. Running it

```bash
bash scripts/download_weights.sh 2b weights      # Infinity-2B + VAE d32 + flan-t5-xl
bash scripts/edit_cpam.sh                        # all 104 records, fixed + expand
LIMIT=5 bash scripts/edit_cpam.sh                # quick check
```

Outputs in `outputs/cpam_edit_2b/` (or `_8b`): `{idx}_{stem}_{variant}.png` (edited image) and
`{idx}_{stem}_{variant}_grid.png` (source | source reconstruction | final mask | edited), plus `results.jsonl`
with the settings of each record.

Every option of `scripts/edit_cpam.sh` can be overridden from the environment, e.g.
`MODEL=8b CFG=3 KEEP_SCALES=2 BLEND_BG=1 LIMIT=10 bash scripts/edit_cpam.sh`.

Requirements are the same as Infinity inference: CUDA, `flash_attn` (cross-attention uses
`flash_attn_varlen_kvpacked_func`), `transformers`, `huggingface_hub` for the download.

### First things to check on the server

1. **Source reconstruction** (2nd panel of each grid) must match the source image. If not, the source bits or the
   row-S path are wrong, and nothing else will work.
2. Run with `VARIANTS=fixed LIMIT=5` first; then the full set.
3. If the background drifts, try `KEEP_SCALES=2` and/or `BLEND_BG=1`; if the edit is too weak, raise `CFG`
   or lower `KEEP_SCALES`.
