# Coarse-to-fine masked editing on Infinity (VAR), derived from CPAM

Started as a port of **CPAM (Content-Preserving Adaptive Manipulation)** from Stable Diffusion to Infinity's
scale-wise autoregressive text-to-image model. The faithful port did not work on Infinity (§4), so the editor now
uses **coarse-to-fine editing**: a design that keeps CPAM's goal and some of its parts but follows how a
scale-wise model builds an image.

Goal: given a **source image**, an **object mask** and an **edited prompt** (`target_text`), change the masked
region according to the prompt and keep everything else (identity, layout, background).

Code:

| File | What it holds |
|---|---|
| [`infinity/models/cpam_editor.py`](../infinity/models/cpam_editor.py) | the editor: `EditConfig`, masks, re-implemented block / self-attention / head, per-scale loop |
| [`tools/run_cpam_edit.py`](../tools/run_cpam_edit.py) | driver over the CPAM dataset (`data.json`) |
| [`scripts/setup.sh`](../scripts/setup.sh) | **set-up only**, once per server: pip packages, weights (via `download_weights.sh`), evaluation models |
| [`scripts/env.sh`](../scripts/env.sh) | sourced by every script: server Python, `PYTHONPATH`, `HF_HOME`, fail-fast `require_env` |
| [`scripts/download_weights.sh`](../scripts/download_weights.sh) | downloads Infinity, its VAE and flan-t5-xl |
| [`scripts/edit_cpam.sh`](../scripts/edit_cpam.sh) | **runs** the driver: `METHOD=c2f` (default) or `METHOD=cpam` (original port) |
| [`scripts/run_edit.sh`](../scripts/run_edit.sh) | one named run: `edit_cpam.sh` + log + tarball |

Contents: §1–2 how Infinity works and the inputs · §3 the coarse-to-fine method · §4 what changed from CPAM and
why · §5 experiment log · §6–8 settings, hyper-parameters, running · §9 open issues ·
Appendix A the original CPAM port in detail.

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

## 3. Coarse-to-fine editing (the method)

Infinity builds an image in 13 scales (at 1M pixels), on token grids

```
1x1, 2x2, 4x4, 6x6, 8x8, 12x12, 16x16, 20x20, 24x24, 32x32, 40x40, 48x48, 64x64
```

Coarse scales decide the global layout, pose and colours; fine scales add detail. The mask cannot be expressed on a
1×1, 2×2 or 4×4 grid: one token covers the whole image or a quarter of it. So the edit is split by scale, and the
mask is applied where it can be resolved: on the finest grid.

Five modules, each active where it can work (2B: 32 blocks):

```
scale   0    1    2    3    4    5     6     7     8     9     10    11    12
grid    1²   2²   4²   6²   8²   12²   16²   20²   24²   32²   40²   48²   64²
P       ●    ●    ●    ●    ●    ●     ●     ●     ●     ●     ●     ●     ●      prompt + CFG
B       ●    ●    ●    ●    ●    ●     ●     ●     ●     ●     ●     ●     ●      background blend (hard)
L       ○    ○    ○                                                               soft source bias (optional, off)
R                           ●    ●     ●     ●     frozen ...                     mask refinement
S                                                  ●     ●     ●     ●     ●      soft retain (blocks ≥ 14)
```

Scales 0–3: the prompt alone decides layout and pose. Scales 4–7: the mask adapts to the new shape.
Scales 8–12: the mask is frozen and retain pulls appearance back to the source.

| Module | Scales | What it does | Where in the code |
|---|---|---|---|
| **P** prompt | all | Row E gets the **target prompt on every token** through SOS, AdaLN, cross-attention and head AdaLN; CFG against row E∅. | `route=False`; `edited_block`, `edited_logits` |
| **B** background blend | all (`keep_scales=0`) | Each residual is upsampled to the finest VAE grid and hard-blended there with `M` (area fraction on edge cells): background exactly the source's at every scale. Coarse scales are **not** copied from the source: they shape the edit. | `blend_bg`, `blend_start_scale`; `MaskPyramid.blend_mask` |
| **L** soft source bias | 0–2, off | Logit bonus for the source bit on object tokens: nudges colour, never copies. | `src_bias` |
| **R** mask refinement | after 4–7, frozen from 8 | Two cues → accumulated → Otsu → bounded by `Dil(M_0)` → growth-only. | `refine*`; main loop in `cpam_edit` |
| **S** soft retain | 8–12, blocks ≥ 14 | Object queries attend to own K/V + source object K/V, located with `M_0`. `retain_object` records only. | `retain_*`; `edited_self_attention` |

Two masks: **`M_0`** (input mask, where the object is in the source) locates source keys for retain and routing;
**`M`** (`M_0` grown by R) drives the edit queries and the blend. Row S (source stream) is only built when retain or
routing reads it; the blend takes the source residuals directly from the source bits.

### Background blend

At every scale `i ≥ keep_scales`, with `m` = the dilated mask area-averaged to the finest VAE grid (1 inside the
object, 0 outside, fractional on border cells):

```
r_edit  = sample(CFG(logits_E, logits_E∅))              # whole h_i × w_i grid, background included
u_edit  = up(r_edit)            u_src = up(r^orig_i)     # both upsampled to the finest grid
u'      = m · u_edit + (1 − m) · u_src                   # the blend, at full resolution
F'     += u'                    F_src += u_src
input of scale i+1 for E and E∅ = word_embed( down(F' → h_{i+1} × w_{i+1}) )
```

Because every residual is blended with the same `m`:

```
F' = m · Σ up(r_edit) + (1 − m) · Σ up(r^orig)     →  F' = F_src wherever m = 0
```

The edit is **inpainting, not pasting**: the next scale reads a running image whose background is the real source,
so the generated object is conditioned on the actual scene (ground line, light, scale). The background bits the
model samples are discarded.

### Hard blend, not a feathered one

A per-scale inward feather (`m_i = blur(erode(M)) · M`, edge width about one token of each scale) was tried to avoid
seams from cutting coarse residuals at the mask edge. Measured on the 104 CPAM masks, it kept a median of only **30%**
of the edit inside `M` at scales 0–3 (42–64% at 4–7, ~80% at 8–11): the object's coarse structure stayed the
source's and edits came out as copies. Removed; the blend is hard. If seams appear, soften only at fine scales and
only inside the dilation ring (between the undilated and dilated mask), never in the object core.

### Mask refinement (R)

After each scale `i` in the window `[4, 8)`, for the next scales:

```
C_i = mean over blocks 8–23, heads of Σ_object-tokens softmax CA_E(p → t)      # where the object words land
D_i = mean over bits of |σ(ℓ_E) − σ(ℓ_E∅)|                                    # where the prompt changes the prediction
E_i = α·Ĉ_i + (1−α)·D̂_i                 x̂ = clip(x / q_0.99(x), 0, 1),  α = 0.5
R_i = (1−β_i)·R_{i−1} + β_i·E_i          β = 0.3, 0.4, 0.5, 0.6            (R on the finest grid)
M_i = M_{i−1} ∪ ( [R_i > θ] ∩ Dil(M_0, r) )     θ = Otsu inside the bound,  r = 0.3·√area(M_0)
```

- **Growth-only** keeps the residual stack consistent: a pixel added at scale k holds source residuals below k, and
  the edit stream's input there *was* the source sum, so its later residuals are predicted on top of it. A shrinking
  mask would leave edited coarse + source fine residuals, which do not belong together.
- **Bounded** by a dilation of `M_0`, so refinement cannot regenerate the scene (the old Expand's failure).
- **Frozen from scale 8**, before retain starts, so the object does not move while retain reads it.
- `D` is the VAR form of DiffEdit's cue and is free: the logits are computed for CFG anyway.
- A pixel added late only changes detail (its coarse layers are the source's): keep the window early-to-mid.

Background edits (`1 − object mask`) do not refine.

#### Refinement from the source mask (14/12/2026, off by default; `scripts/refine_sweep.sh`)

```
R_{-1} = blur(M_0)                                   prior (REFINE_PRIOR = blur radius / √area(M_0))
R_i    = (1−β_i)·R_{i−1} + β_i·E_i                   for every OBSERVED scale i ≥ REFINE_OBSERVE_START
M_i    = M_{i−1} ∪ ([R_i > θ] ∩ Dil(M_0, r))         only for i ≥ REFINE_APPLY_START
```

- **Prior:** with weak cues R stays at `M_0` instead of following noise (Otsu always splits something).
- **Observe vs apply:** grids of 4×4 / 6×6 already say *where* the object goes but cannot carry a shape; they enter R
  with small β, and M changes only from 8×8.
- **Cue C, `REFINE_CA_MODE=token`:** each (head, token) map is min-max normalised over positions, then averaged. The
  old `sum` cue (softmax mass on the object tokens) measures *how much* a position reads the object words, which is
  about the same everywhere (C ≈ 0.69 ± 0.006). `REFINE_CA_TOKENS=head`: the head noun only ("dog" of "a sitting
  dog"). `REFINE_CA_SELECT`: the (block, head) pairs that localise, from `scripts/ca_probe.sh`.
- **`LOOSE_REGION=bbox|bound`:** scales ≤ apply_start are blended with a loose region (the refine bound or its box)
  instead of `M_0`, so the coarse scales are not forced into the old silhouette. Right after M is refined at
  apply_start, the running sum and the next input are rebuilt as `M·edit + (1−M)·source`. Early maps are only
  informative when the early scales are free: inside `M_0` they can only confirm `M_0`.
- **`PROMPT_MASK_START`:** `PROMPT_MASK` from this scale only. Before it, row E has the target prompt on every token,
  so the coarse scales are not run at ~30% prompt strength (area fraction of M on 1×1 / 2×2 grids) and cue D is not
  locked to the first object map.
- **Probe (`tools/ca_probe.py`):** AUROC of every (scale, block, head) cross-attention map against a CLIPSeg
  segmentation of `object_prompt`, on plain generations (`PROBE_MODE=gen`) or inside edits (`edit`, scored in the
  refine bound). Writes `summary.md`, `auroc_*.png`, `ca_select.json`.

### Soft source bias (L, optional)

`logit[p, d, src_bit] += λ_i` on object tokens at scales `0..len(src_bias)−1` (after CFG and temperature). λ = 0
leaves the scale free; a large λ copies. Off by default; for `retain_object` records whose object colour drifts, try
`SRC_BIAS=1,0.5,0.25`.

### Prompt paths (row E, every token)

| Path | What the target prompt provides |
|---|---|
| SOS (scale 0) | pooled prompt + `pos_start`: seed of the global layout |
| AdaLN, every block | `gss_tgt = shared_ada_lin(cond_tgt)`: scale / shift / gate around SA and FFN (global signal) |
| Cross-attention, every block | per-token attention over the T5 tokens (word-level signal) |
| Head AdaLN | pooled prompt modulates the final logits |
| CFG | `w · ℓ_E + (1 − w) · ℓ_E∅`, w = 4 for 2B |

Self-attention carries no text; it keeps the object coherent with the scene, and it is where retain acts.

### Identity (soft retain)

For object query tokens `p` (scale `i ≥ s_q`, block `≥ l_q`), rows E and E∅:

```
SA(q_p) = softmax( q_p · [K_own ; K_S[κ_obj]]ᵀ ) · [V_own ; V_S[κ_obj]]
κ_obj   = source tokens with M_0 fraction > 0.5, from scales ≥ retain_src_min_scale
```

The source object is an **extra reference** next to the row's own K/V, not a replacement (CPAM's hard retain).
Keys keep their 2D RoPE.

---

## 4. What changed from the original CPAM port, and why

| | Original CPAM port (`METHOD=cpam`) | Coarse-to-fine (`METHOD=c2f`) | Why |
|---|---|---|---|
| Target prompt | foreground tokens only; null on background (AdaLN, CA, head) | **every token** | The foreground/background split is made on each scale's own grid. At 1×1 / 2×2 / 4×4 every token touches the mask, so the split is meaningless where layout is decided, and on finer grids it only affects tokens the blend discards. |
| Background preservation | background queries attend to the source background K/V | **running-sum blend on the finest grid, every scale** | Source attention cannot keep the background in a scale-wise model (drift, below). The blend keeps it exactly. |
| Coarse scales | sampled | **sampled** (`keep_scales=0`; earlier runs used 2) | Scales 0–1 shape the whole edit; copying them removes control. Copying lowered background error (decoder spill-over), so `src_bias` is the soft alternative. |
| Identity | **hard** retain from scale 2: object queries attend **only** to the source object | **soft** retain from scale 8, source keys from scale 8 | Hard retain copies the source layout (pose never changes, ghost limbs). Soft retain started after the pose is fixed changes appearance, not pose. |
| Batch rows, CFG, sampling, SOS, Expand | E / E∅ / S, CFG on logits | unchanged | |

### Why source attention cannot keep the background (drift)

In CPAM (diffusion), every step sees the whole noisy image; attending to the source K/V pulls the edit back towards
the source. In Infinity each scale predicts a **residual** on top of the running sum. With background queries
attending only to the source K/V:

- At scale 0 the source row holds only its SOS token: attention says nothing about the source image, so the edit's
  first bits are random.
- From then on the edit's running sum differs from the source's, but attention describes the source's. The model
  predicts the residual for the source's sum and adds it to the edit's, so errors accumulate and are never fixed.

Measured on `dog2_standing` with an empty mask (pure background): agreement between the edit's sampled bits and the
source bits, per scale:

```
scale:     0    1    2    3    4    5    6    7    8    9    10   11   12
agreement: 0.50 0.45 0.58 0.58 0.65 0.61 0.63 0.64 0.65 0.63 0.65 0.69 0.66      (0.5 = chance)
```

The decoded result is a blocky, streaked image even though nothing was supposed to change.

### Why the blend is done after upsampling

The old optional `blend_bg` picked bits per token on each scale's own grid, so at 1×1 / 2×2 the "background" was
empty and coarse-scale background drifted anyway. Every residual is upsampled to the finest grid before it joins
the running sum, so blending there uses the full-resolution mask at every scale, including 1×1.

### Why soft retain, late

- **Hard retain** replaces an object token's self-attention output with attention over the source object only. With
  RoPE, a token mostly reads the source at the **same position**: where a sitting dog's bent leg should be, the
  source has a straight leg. Result: the source pose comes back, with ghost limbs.
- **Soft retain** lets the model also use its own K/V for structure: cleaner, identity kept, but started at scales
  2–6 it still pulls the pose back.
- **Starting at scale 8** (24×24), once the new pose is fixed, in blocks 14+, retain mostly changes appearance.
- Blocks **24–31** alone have almost no effect; blocks **14–23** carry both identity and the pull to the old pose.

---

## 5. Experiment log

> **Newer results (14/12/2026):** `docs/RESEARCH_LOG_2026-12-14.md`: retain start block matters more than start
> scale, per-token prompt mask (`PROMPT_MASK`), vacated-region handling, `BLEND_START_SCALE`, and a do-not-repeat list.

Infinity-2B, `cfg=4`, `tau=0.5`, seed 0, record `dog2_standing` (German shepherd, standing) with five prompts:
sitting, jumping, breakdancing, laying down, yawning. All judged visually; numbers are mean absolute pixel
differences (0–255). One image only: treat the conclusions as hypotheses to confirm on the full dataset.

**Sanity checks**

| Check | Result |
|---|---|
| Plain Infinity generation with the same weights and settings | clean image: model, weights, flags are fine |
| Editor, full mask, no retain (should equal plain generation) | visually identical: re-implemented blocks / CFG / sampling are correct |
| Editor, empty mask, CPAM routing | blocky, streaked image: the background path is the problem |
| Editor, empty mask, **finest-grid blend** | identical to the source reconstruction (max diff **0**) |
| `METHOD=cpam` after the cleanup vs the original outputs | identical (max diff 0) |
| `METHOD=c2f` after the cleanup vs the best experiment below | identical (max diff 0) |

**Background and prompt routing** (no retain unless stated)

| Setting | Background error | Object |
|---|---|---|
| Original CPAM port (routing, hard retain from scale 2) | whole image broken | dog still standing, smeared |
| + old per-grid `blend_bg`, `keep_scales=2` | recognisable, blurry | still standing |
| Routing + finest-grid blend + hard retain | ≈ 4 | standing, smeared, colour shifts |
| **Target prompt everywhere** + finest-grid blend | 2.4–3.2 | **pose changes** (sits, jumps, lays down, yawns), but a different dog |
| … + `keep_scales=2` | 1.5–2.2 | pose changes, closer colours, still a different dog |

**Identity** (target prompt everywhere, finest-grid blend, `keep_scales=2`)

| Retain | Pose change | Identity | Notes |
|---|---|---|---|
| off | strong | lost (generic tan dog) | clean |
| hard, from scale 4 / 6 | none | yes | ghost legs, green patches |
| hard, from scale 8 | slight | mostly | ghosting |
| soft, from scale 2 / 4 / 6 | small (paw lift, open mouth) | **yes** | clean; start scale barely matters |
| soft, **position-free** source keys (no RoPE), from 2 / 4 | small | colours only | patchwork "camouflage" fur: without positions each token mixes the whole source dog. **Rejected**, removed from the code |
| soft, from scale 6, source keys from scale 6, blocks 14+ | none | yes | excluding coarse source keys alone does not help |
| soft, from scale 6 or 8, blocks **24+** | strong | lost | late blocks have almost no effect |
| **soft, from scale 8, source keys from scale 8, blocks 14+** (default) | **mostly kept** (sitting, laying; faint ghost leg on the jump) | **partly** (darker muzzle, shepherd head; body fur lighter than the source) | best trade-off so far |

---

## 6. Settings per edit kind (CPAM dataset, 104 records)

| Kind | Count | Mask `M_0` | P | B | L | R | S |
|---|---|---|---|---|---|---|---|
| Pose / attribute, same identity (`foreground`, `retain_object`) | 42 | object mask, dilated 0.1 | ● | ● | off (optional) | ● | ● |
| Replace an object (`foreground`, not retain; + 1 `object`) | 42 | object mask, dilated | ● | ● | off | ● | – |
| Add something (`alter_mask`) | 14 | alter mask, dilated | ● | ● | off | ● | – |
| Replace the background (`background`) | 6 | `1 − object mask` | ● | ● | off | – | – |

The driver runs a **fixed** variant (R off) and a **refine** variant (R on; skipped for background edits). Only pose edits of one record have been tuned so
far (§9).

## 7. Hyper-parameters

Defaults are the coarse-to-fine method; the CPAM column is what `METHOD=cpam` sets.

| Flag (`edit_cpam.sh` variable) | c2f | cpam | Meaning |
|---|---|---|---|
| `--route` (`ROUTE`) | 0 | 1 | 1: per-token prompt (target on foreground, null on background) + background queries → source K/V |
| `--blend_bg` (`BLEND_BG`) | 1 | 0 | background from the source, blended on the finest grid at every scale |
| `--keep_scales` (`KEEP_SCALES`) | 0 | 0 | copy the source residual for the first `n` scales (0: coarse scales stay free) |
| `--blend_start_scale` (`BLEND_START_SCALE`) | 0 | 0 | scales below it are generated without the blend; the running sum is rebuilt as `M·edit + (1−M)·source` there |
| `--src_bias` (`SRC_BIAS`) | 0 | 0 | L: comma list, one logit bias per scale from 0; `SRC_BIAS_RETAIN_ONLY=1` limits it to retain records |
| `--retain_mode` (`RETAIN_MODE`) | soft | hard | soft: own + source object K/V; hard: source object K/V only |
| `--retain_start_scale` (`RETAIN_START_SCALE`) | 8 | 2 | first scale of retain (`s_q`) |
| `--retain_start_layer_frac` (`RETAIN_START_LAYER_FRAC`) | 0.45 | 0.45 | first retain block as a fraction of depth (`l_q`; 14 of 32 for 2B) |
| `--retain_src_min_scale` (`RETAIN_SRC_MIN_SCALE`) | 8 | 0 | retain uses source object keys from scales ≥ this |
| `--cfg` (`CFG`) | 4 (2B) / 3 (8B) | same | CFG scale `w`; comma list for one value per scale |
| `--tau` (`TAU`) | 0.5 (2B) / 1.0 (8B) | same | sampling temperature |
| `--mask_dilate` (`MASK_DILATE`) | 0.1 | same | dilation kernel = `mask_dilate · √area` |
| `--k_obj_thresh` (`K_OBJ_THRESH`) | 0.5 | same | source key is "object" if mask fraction > this |
| `--refine_start_scale`, `--refine_end_scale` | 4, 8 | same | R window: maps of scales [start, end) refine M; frozen from end |
| `--refine_layer_start_frac`, `--refine_layer_end_frac` | 0.25, 0.75 | same | blocks of the CA cue (8–23 of 32) |
| `--refine_alpha` | 0.5 | same | weight of the CA cue vs the prompt-contrast cue |
| `--refine_beta` | 0.3,0.4,0.5,0.6 | same | accumulation weights over the window (linear if the length differs) |
| `--refine_thresh` | −1 | same | < 0: Otsu inside the bound; else a fixed threshold |
| `--refine_bound` | 0.3 | same | growth bound: dilation of `M_0` by `bound · √area(M_0)` |
| `--refine_observe_start` (`REFINE_OBSERVE_START`) | −1 | same | first scale whose maps enter R (−1 = `refine_start_scale`) |
| `--refine_apply_start` (`REFINE_APPLY_START`) | −1 | same | first scale whose maps update M (−1 = `refine_start_scale`) |
| `--refine_prior` (`REFINE_PRIOR`) | 0 | same | > 0: R starts from `blur(M_0)`, radius = value · √area(M_0) |
| `--refine_ca_mode` (`REFINE_CA_MODE`) | sum | same | cue C: `sum` (old) or `token` (per-token maps normalised over positions) |
| `--refine_ca_tokens` (`REFINE_CA_TOKENS`) | object | same | cue C tokens: all of `object_prompt`, or its `head` noun |
| `--refine_ca_select` (`REFINE_CA_SELECT`) | – | same | JSON of (block, head) pairs from `tools/ca_probe.py` (replaces the block range) |
| `--loose_region` (`LOOSE_REGION`) | none | same | `bound` / `bbox`: blend with a loose region up to apply_start, then rebuild with M |
| `--prompt_mask_start` (`PROMPT_MASK_START`) | 0 | same | `PROMPT_MASK` acts from this scale |

Tuning levers for c2f: `RETAIN_START_SCALE` (earlier = more identity, less pose change), `RETAIN_START_LAYER_FRAC`
(between blocks 14 and 24 the identity effect fades), `CFG` (comma list: e.g. stronger at scales 0–3),
`REFINE_BOUND` / `REFINE_ALPHA` (how far and on which cue the mask grows), `BLEND_START_SCALE`, `SRC_BIAS`.
All R numbers are reasoned starting points, not yet tuned.

## 8. Running it

Set-up and running are separate. Set-up (once per server) installs and downloads; run scripts only check that it was
done (`require_env` in `scripts/env.sh`) and stop with the fix if not.

```bash
# set-up, once per instance (after rsync of the code + data/, see the header of scripts/setup.sh)
bash scripts/setup.sh                                # pip packages + Infinity-2B weights + CLIP/DINOv2/CLIPSeg + checks
STEPS=weights MODEL=8b bash scripts/setup.sh         # one step only: env, weights, eval, check

# runs (install nothing)
LIMIT=5 VARIANTS=refine bash scripts/edit_cpam.sh    # quick check, coarse-to-fine
bash scripts/edit_cpam.sh                            # all 104 records, fixed + refine
bash scripts/run_edit.sh                             # one named run: outputs/<RUN_NAME>/ + run.log + tarball
LIMIT=20 bash scripts/sweep_edit.sh                  # ablations + tools/summarize_edits.py (change_in / copy%)
bash scripts/refine_sweep.sh                         # cross-attention probe + refinement ablation + scores
METHOD=cpam LIMIT=5 bash scripts/edit_cpam.sh        # original CPAM port, for comparison
```

Outputs in `outputs/c2f_edit_2b/` (or `OUT_DIR`; `run_edit.sh` uses `outputs/<RUN_NAME>/`), one folder per record
`{idx}_{stem}/`:

| File | Content |
|---|---|
| `source.png`, `recon.png`, `mask_input.png` | source image, its VAE reconstruction, `M_0` |
| `{variant}_edited.png` | edited image |
| `{variant}_mask_pred.png` | final mask `M` (binary, pixel grid): the predicted edit region |
| `{variant}_grid.png` | source \| recon \| `M_0` (red) \| `M` (green) \| edited |
| `{variant}_maps.png`, `_maps.npz` | refine: per scale `C`, `D`, `E`, `R` (with θ), `M`; every variant: blend masks `m_i` |

`results.jsonl` holds one line per (record, variant) with mask areas before/after and the Otsu thresholds;
`args.json` the run settings. Existing outputs are skipped (`OVERWRITE=1` to redo).

Requirements are the same as Infinity inference: CUDA, `transformers`, `huggingface_hub` for the download.
`flash_attn` is optional: cross-attention uses `flash_attn_varlen_kvpacked_func` when it is installed, else a
PyTorch SDPA fallback in `infinity/models/basic.py` (same maths, slower). `setup.sh` installs a prebuilt wheel
matching torch / CUDA / python / ABI when one exists (source builds fail on recent torch).

**First check:** the source reconstruction (2nd panel of each grid) must match the source image. If it does not, the
source bits or the row-S path are wrong and nothing else will work.

## 9. Open issues and next steps

- **Identity is partial.** The best setting keeps a shepherd-like head but lighter body fur than the source.
  Next: sweep `retain_start_scale` 8–10 and the start block 14–20, and try a block window (e.g. 14–23 only).
- **Principled fix for identity under pose change:** match each edited token to the most similar source token
  (correspondence) and give that source key the edited token's position, so retain reads the matching body part
  wherever it moved. Not implemented.
- **Refinement (R) untested.** Replaces the old Expand (which regenerated the bushes and lawn on `dog2_standing`)
  with a bounded, growth-only mask. Check `_maps.png` first: `C` and `D` should light up on the new object.
- **The mask limits large pose changes.** Outside the dilated silhouette everything is source, so a jumping or
  lying dog must fit inside the standing dog's outline.
- **Evaluated on one record.** Add metrics (identity: DINO similarity of masked crops, source vs edit; prompt:
  CLIP score of the edited region) and run on representative records of every edit kind before trusting defaults.
- **Row S** is now built only when retain or routing reads it.

---

## Appendix A. The original CPAM port (`METHOD=cpam`)

The first design, kept for reference and comparison. Everything here still runs with `METHOD=cpam`; the
coarse-to-fine method changes the parts listed in §4.

### A.1 Three rows in one batch

| Row | Name | Image-token input at scale `i` | Text | Sampled? |
|---|---|---|---|---|
| 0 | **E** (edit, conditional) | `embed(up(Σ_{k<i} r'_k))` | `T` on foreground tokens, `∅` on background tokens | yes (via CFG) |
| 1 | **E∅** (edit, unconditional) | same as E | `∅` | yes (via CFG) |
| 2 | **S** (source) | `embed(up(Σ_{k<i} r^orig_k))`, always the original bits | `∅` | **never**; only provides K/V |

Row S is an exact reconstruction of the source (teacher-forced with its own bits). It plays the role of
DDIM inversion in CPAM, but is exact and needs no extra pass.

**SOS.** S and E∅ start from `SOS_null = cond_null + pos_start`; E starts from `SOS_target = cond_tgt + pos_start`.


### A.2 Inside every block (rows E and E∅), with routing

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

#### Formulas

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


### A.3 Computing the edited scale

At the end of every scale (after all blocks):

```
ℓ_E, ℓ_E∅ = head(rows E, E∅) / τ_i                         # bit logits, temperature first (as Infinity)
ℓ        = ℓ_E∅ + w_i · (ℓ_E − ℓ_E∅)                        # CFG merge on logits (Infinity: cfg_insertion_layer = 0)
r_edit   = sample(ℓ)                                        # one sample (top-k / top-p as Infinity)

r'_i = r^orig_i                                 if i < keep_scales                 (optional, VAR only)
     = r_edit                                   otherwise                          (faithful CPAM)

F'    += up(r'_i)          → input of scale i+1 for BOTH E and E∅ (they always share the same tokens)
F_src += up(r^orig_i)      → input of scale i+1 for S
```

After the last scale `F'` is the edited latent and `vae.decode(F')` is the edited image
(`vae.decode(F_src)` is the source reconstruction, saved for sanity checks).

Never sum the running sums: every scale outputs a residual, the final latent is one sum `Σ up(r'_i)`.

#### Why two edit rows (CFG)

E∅ is not for preserving the image; it is the unconditional half of classifier-free guidance. Without it
(`w = 1`) Infinity follows the prompt weakly. Because E∅ also gets the self-attention control, background tokens
of E and E∅ see the same source context and the same null text, so `ℓ_E − ℓ_E∅ ≈ 0` on the background and
guidance only pushes the masked region. This needs the per-token AdaLN split; without it, row E's background is
modulated by the target prompt and CFG multiplies the difference by `w`.

Faithfulness to Infinity: `w·ℓ_C + (1−w)·ℓ_U` on logits after `τ` is exactly Infinity's `add_cfg_on_logits`
path; Infinity also samples once and copies the result to both rows (`last_stage.repeat(bs//B, 1, 1)`). The only
deliberate change is that E∅ receives CPAM's self-attention control, as in CPAM.


### A.4 Masks at each scale (where is the object?)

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
- With `apply_spatial_patchify` the token grid is `scale_schedule`; bits live on the 2× VAE grid.

#### Expand variant (CPAM's mask refinement)

From scale `refine_start_scale` on, row E's cross-attention probabilities for the `object_prompt` tokens are
averaged over blocks and scales, min-max normalised and thresholded (`0.45`, CPAM's default). The result
replaces `M` for the remaining scales. Masks of earlier scales are kept (their keys are already cached).
This lets a sitting dog occupy a region different from the standing one.
