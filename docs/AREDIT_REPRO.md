# AREdit reproduction branch (`aredit-repro`)

Visual walkthrough (11 slides, PDF): [`AREDIT_REPRO_FLOW.pdf`](AREDIT_REPRO_FLOW.pdf)

This branch adapts the AREdit approach — *Training-Free Text-Guided Image Editing with Visual
Autoregressive Model* (Wang et al., ICCV 2025) — to our CPAM inputs:

```
source image  +  source mask  +  target prompt
```

The default pipeline (`PIPELINE=standard`) follows AREdit directly: no CPAM CA mask refinement,
AREDIT spatial mask heuristics, soft source retain, or scale-3/4 source-dominant rules. The new
opt-in `PIPELINE=adaptive` section below adds retain-object scale-3/4 rules, 3-signal target-mask
cell refinement, and null vs masked-image reference conditioning.

## What is implemented

1. **Source cache pass** (`build_source_cache` in `infinity/models/aredit_editor.py`)
   - Teacher-forces the source image bits through the Infinity transformer under a **reference prompt**:
     by default Infinity's built-in **null prompt** (IMBA-only mode — no source text needed).
   - Caches for every scale:
     - source bit labels `R_k` (from the VAE encoder),
     - per-position, per-bit source probability `P_k[R_k]`,
     - optional cross-attention maps `W_k` (when attention control is enabled).

2. **First `gamma` scales reuse source bits exactly** (`GAMMA`, default `3` = scales 1–3).
   This is AREdit's low-frequency fidelity knob (`gamma=3` default; attention-control mode `gamma=0`).

3. **Probability-drop bit mask** for `k > gamma`
   ```
   drop = P_src_k[R_k] - P_tgt_k[R_k]
   M_k  = drop > tau_drop
   ```
   `tau_drop` default `0.2`. `P_tgt_k` is the raw target-prompt distribution (before CFG/temperature),
   matching AREdit.

4. **Bit re-assembly**
   ```
   R_k^tgt = M_k * R'_k + (1 - M_k) * R_k
   ```
   `R'_k` is sampled from the target prompt distribution using Infinity sampling
   (`CFG`, temperature `tau`, top-k/top-p).

5. **Our mask input** is multiplied into the AREdit spatial gate:
   - `AREDIT_MASK_MODE=bound` (default): dilated source mask, kernel `AREDIT_MASK_BOUND * sqrt(area)`
     (leaves room for pose change; background outside the bound keeps source bits exactly).
   - `AREDIT_MASK_MODE=given`: raw source mask only (strict user-mask multiplication; pose cannot grow
     outside the source silhouette).
   - `AREDIT_MASK_MODE=none`: no spatial gating.

6. **Attention control** (`ATTENTION_CONTROL=1`) — AREdit's Prompt-to-Prompt-style refinement:
   - caches source cross-attention maps at early scales (`max(h,w) <= ATTENTION_MAX_RES`, default 16),
   - aligns shared tokens between source and target prompts (`difflib.SequenceMatcher` on token ids),
   - replaces target attention columns for aligned tokens with the cached source maps.
   - Paper attention-control mode uses `GAMMA=0 AREDIT_TAU=0.1`.

## IMBA-only inputs (no source prompt)

The default method uses **only IMBA inputs**:

```text
source image  +  source mask  +  target prompt
```

ARedit's probability-drop mask needs a reference distribution from the source image, but no external
source prompt is available in IMBA. By default (`SOURCE_PROMPT_MODE=null`) the source cache pass runs
the source image bits under Infinity's built-in **null prompt** (the same unconditional text embedding
used for CFG); the edit pass runs under the target prompt:

```text
P_src  = P(source bit | source image bits teacher-forced, null prompt)
P_tgt  = P(source bit | edited prefix, target prompt)
drop   = P_src - P_tgt
```

This uses no source caption/prompt field and no extra model.

Optional ablations (off by default, still no extra input required for `neutral`):

- `SOURCE_PROMPT_MODE=neutral`: derive a neutral source-like prompt from the IMBA `object_prompt`
  by stripping target action words (`a sitting dog` -> `A photo of a dog.`).
- `SOURCE_PROMPT_MODE=target`: reuse target prompt in the cache pass (note: at the first edited scale
  the target pass then matches the cache pass exactly, so drop is near zero and edits are suppressed).
- `SOURCE_PROMPT="..."`: explicit source caption; also enables attention-control token alignment.

With the default `null` reference, **attention control has no source-prompt tokens to align**, so
`ATTENTION_CONTROL=1` is inactive. To test AREdit attention control, provide a source prompt or use
`SOURCE_PROMPT_MODE=neutral`.

## Labeled source prompts for the 42 IMBA cases

`docs/source_prompts_imba42.json` contains short human-written source-image prompts (same simple style
as `target_text`) read from the 18 unique source images covering all 42 `retain_object=true` /
`foreground` records (a JSON record list plus a `by_image` map). The runner loads it per record with `--source_prompt_file` /
`SOURCE_PROMPT_FILE`, overriding the null/neutral source prompt mode:

```bash
SOURCE_PROMPT_FILE=docs/source_prompts_imba42.json \
GAMMA=3 AREDIT_TAU=0.2 ATTENTION_CONTROL=0 \
LIMIT=-1 SAMPLE_MIX= OUT_DIR=outputs/aredit_repro_orig_srcprompt_all42 \
bash scripts/aredit_repro.sh
```

Original AREdit attention-control variant (paper settings gamma=0, tau=0.1, with source-prompt
token alignment):

```bash
SOURCE_PROMPT_FILE=docs/source_prompts_imba42.json \
ATTENTION_CONTROL=1 GAMMA=0 AREDIT_TAU=0.1 \
LIMIT=-1 SAMPLE_MIX= OUT_DIR=outputs/aredit_repro_orig_ac_all42 \
bash scripts/aredit_repro.sh
```

For literal user-mask multiplication add `AREDIT_MASK_MODE=given`; default `bound` leaves room for
pose change. Notes on paper faithful details: the paper reports gamma=3, tau=0.2 and does not specify
CFG/temperature/sampling; this runner uses Infinity defaults (`CFG=4`, `tau=0.5`, top-k 900,
top-p 0.97); pass `CFG=1` for pure target-prompt sampling without CFG.

Retain-object-false cases: `docs/source_prompts_imba_retain_false.json` labels all 29 unique source
images for the 62 `retain_object=false` records (55 foreground, 6 background, 1 object). Run all 62:

```bash
SOURCE_PROMPT_FILE=docs/source_prompts_imba_retain_false.json \
RETAIN_FILTER=false OBJECT_FILTER= SAMPLE_MIX= LIMIT=-1 \
GAMMA=3 AREDIT_TAU=0.2 ATTENTION_CONTROL=0 \
OUT_DIR=outputs/aredit_repro_retainfalse_all62 \
bash scripts/aredit_repro.sh
```

Foreground-only 55 cases: add `OBJECT_FILTER=foreground`.

## Adaptive retain=true pipeline (new)

`PIPELINE=adaptive` enables the retain-object oriented pipeline on the same inputs
(`source image + given mask + target prompt`, no source prompt):

1. **Reference pass conditioning (`REF_CONDITIONING`)**
   - `null` (default): teacher-force source bits under Infinity's null prompt (i.e. `P_src` baseline),
   - `mask`: build masked source-image tokens at `REF_MASK_SCALE` (default scale 6 = 12x12),
     select tokens covered by the given mask (`REF_MASK_THRESH`, at most `REF_MASK_MAX_TOKENS`),
     use them as cross-attention K/V alongside null text K/V, and blend their mean into the AdaLN
     condition:
     ```text
     cond_src = REF_MASK_ALPHA * mean(masked image tokens) + (1 - REF_MASK_ALPHA) * cond_null
     kvp_src  = [masked image tokens ; kvp_null]
     ```
     Still no source prompt generation.

2. **Scales 1-2 frozen** exactly to source bits (1x1, 2x2).

3. **Two scale-3/4 approaches (`APPROACH`)**
   - **Approach 1** (`APPROACH=1`): at scale 3 compute a source-image + target-prompt decision score
     from target-vs-source bit confidence `1 - p_tgt[src]`, strong-drop fraction
     `mean(drop > tau_drop)`, and confident flip density; if `score >= APPROACH1_S3_THRESH`
     (`APPROACH1_FORCE=auto`) edit scale 3 by target-supported flips and form the target mask from
     scale 3; otherwise keep scale 3 source and start the target mask at scale 4. Scale 4 always
     flips bits by target prompt. `APPROACH1_FORCE=edit|keep` overrides auto.
   - **Approach 2** (`APPROACH=2`, default): target mask starts at scale 3. Scale 3 stays
     source-dominant with the original low flip budget (`APPROACH2_S3_BUDGET`, default 0.15 of
     gated cells) and original drop threshold (`AREDIT_TAU`, default 0.20). Scale 4 has high flip
     freedom: `APPROACH2_S4_BUDGET=0.70` of gated tokens with relaxed drop threshold
     `APPROACH2_FLIP_TAU=0.05`. Scales 5-6 use source-bit reassembly (`drop > AREDIT_TAU`) inside
     the target mask to preserve identity while refining details.
     The default adaptive experiment is `PIPELINE=adaptive REF_CONDITIONING=null APPROACH=2`.

4. **Per-scale add/keep/remove cell target mask**
   In the default `MASK_SIGNAL_MODE=target_conf`, the mask support uses ONLY **target confidence
   for source bits**:
   - `conf_change = 1 - mean_b p_tgt[source_bit]` — high where the target prompt wants the source
     bit changed, low where it still agrees with the source.

   In `MASK_SIGNAL_MODE=all3`, two extra signals are included:
   - `CA`: target-prompt cross-attention over target cue tokens (`ADAPTIVE_CA_TOKENS`,
     layers `MASK_CA_LAYER_START..MASK_CA_LAYER_END`; `MASK_CA_MODE=token|sum`),
   - `flip_conf = mean_b(flipped_bit * p_tgt[sampled_bit])` (confident target flip density).

   Signals are min-max normalised inside the loose bound. In `all3` mode they are combined with
   `MASK_SIGNAL_WEIGHTS=w_ca,w_conf,w_flip` (default `0,1,0`, so CA and flip are off). A support
   field is updated with the change weight schedule:
   - mask start scale 3: `A -> B -> C -> C` for scales 3, 4, 5, 6,
   - mask start scale 4: `A -> B -> C` for scales 4, 5, 6,
   with `MASK_SCHEDULE=A,B,C` and `A > B > C` (default `1.0,0.6,0.3`):
   ```text
   support_l = (1 - w_l) * support_{l-1} + w_l * S_l       (first active scale: prior = T_{l-1})
   ```
   Cell decisions on the current scale grid:
   ```text
   outside T and support > MASK_THRESH_ADD     -> add cell
   inside T, support > MASK_THRESH_KEEP        -> strong keep (reset remove counter)
   inside T, support >= MASK_THRESH_REMOVE     -> weak keep
   inside T, support <  MASK_THRESH_REMOVE     -> remove vote; removed after MASK_PERSIST scales
   ```
   The mask freezes after `MASK_FREEZE_SCALE` (default 6); scales 7-13 continue source-bit
   reassembly inside the frozen target mask.

5. **Target mask outputs** (for HTML plotting later)
   - `target_mask.png`: final pixel-grid target mask `T`,
   - `aredit_maps.npz`: `target_mask`, per-scale `target_s{si}` cell maps, `mask_allowed`, `mask0`,
   - `target_masks.png`: heatmap of the target mask at every scale,
   - `grid.png` includes the target-mask overlay; `results.jsonl` includes `target_mask_area`,
     `meta.s3_decision`, `meta.mask_schedule`.

### Test the 2 x 2 matrix on server

```bash
# Default 5 cases: null conditioning, Approach 2, target-confidence-only cell mask
OUT_DIR=outputs/adaptive_null_a2 bash scripts/aredit_repro.sh

# 2 x 2 matrix, null vs mask reference conditioning x Approach 1 vs 2
PIPELINE=adaptive REF_CONDITIONING=null APPROACH=1 OUT_DIR=outputs/adaptive_null_a1 bash scripts/aredit_repro.sh
PIPELINE=adaptive REF_CONDITIONING=mask APPROACH=1 OUT_DIR=outputs/adaptive_mask_a1 bash scripts/aredit_repro.sh
PIPELINE=adaptive REF_CONDITIONING=null APPROACH=2 OUT_DIR=outputs/adaptive_null_a2 bash scripts/aredit_repro.sh
PIPELINE=adaptive REF_CONDITIONING=mask APPROACH=2 OUT_DIR=outputs/adaptive_mask_a2 bash scripts/aredit_repro.sh

# all 42 retain_object=true foreground records
LIMIT=-1 SAMPLE_MIX= PIPELINE=adaptive REF_CONDITIONING=mask APPROACH=1 \
  OUT_DIR=outputs/adaptive_mask_a1_all42 bash scripts/aredit_repro.sh
```

Useful adaptive overrides: `REF_MASK_ALPHA`, `REF_MASK_SCALE`, `REF_MASK_THRESH`,
`APPROACH1_S3_THRESH`, `APPROACH1_FORCE`, `APPROACH2_S3_BUDGET`, `APPROACH2_S4_BUDGET`,
`APPROACH2_FLIP_TAU`, `MASK_SIGNAL_MODE`, `MASK_SCHEDULE`, `MASK_THRESH_ADD/KEEP/REMOVE`,
`MASK_PERSIST`, `MASK_FREEZE_SCALE`, `MASK_SIGNAL_WEIGHTS`, `ADAPTIVE_CA_TOKENS`,
`MASK_CA_LAYER_START/END`.

## Cross-attention-difference mask experiment (`PIPELINE=ca_diff_mask` / `ca_diff`)

This experiments with the MLN mask-discovery idea (*Prompt-Guided Image Editing with Masked Logit
Nudging in Visual Autoregressive Models*, arXiv:2604.14591) on the Infinity-2B backbone, using
the updated labeled source prompts in `docs/source_target_prompts_imba42.csv` (also loadable via
`docs/source_prompts_imba42.json`). Mask construction follows the paper / its reference implementation
(`AmirMaEl/MLN`):

1. **Two-prompt diagnostic pass on the same source prefix**
   - One two-row teacher-forced pass runs the source image bits under the **target prompt** (row 0)
     and the **source prompt** (row 1) through the same Infinity blocks and scales. Only prompt
     conditioning differs, so the cross-attention difference isolates prompt-induced spatial change.
   - Default experiment: last scale 13 (`CA_DIFF_SCALES=13`, 1-based), all layers
     (`CA_DIFF_LAYER_START=0`, `CA_DIFF_LAYER_END=0`; `layer_end=0` means all 32 blocks).
     Earlier Infinity layer analysis found layers ~3–13 clean and 14–22 noisy; to restrict to the
     clean band, set `CA_DIFF_LAYER_START=3 CA_DIFF_LAYER_END=14`.
   - Cross-attention probabilities are **per-token spatially normalized to `[0,1]`** (as in
     `token_maps` / paper Eq. 7) before comparison, then compared layer-by-layer and averaged over
     heads/content-token terms. Prompt tokens are aligned between source and target prompts with
     `difflib.SequenceMatcher`; special tokens and common stop words (`a, photo, of, with, ...`)
     are excluded. Matched tokens contribute `|A_tgt - A_src|`; unmatched tokens (e.g. `standing`
     vs `sitting`) contribute their normalized map against zero.
   - Infinity raw token attention is low-contrast/noisy; the spatial normalization gives coherent
     object-shaped maps (prior probe: AUROC ~0.90–0.93), and `CA_DIFF_SMOOTH` (default 1.5 token
     cells Gaussian blur) suppresses remaining speckle before thresholding. `CA_DIFF_SMOOTH=0`
     disables smoothing.
2. **Quantile mask**
   ```text
   D_k = mean_content_tokens(|A_tgt - A_src|)     (per-token normalized maps, smoothed)
   M_k = 1[ D_k > Quantile(D_k, CA_DIFF_QUANTILE) ]
   ```
   `CA_DIFF_QUANTILE=0.90` follows Eq. 8: threshold at the 90th percentile, i.e. keep roughly the
   **top 10% highest-difference cells** as edit cells.
3. **Mask signal options (`CA_DIFF_SIGNAL=ca|drop|fused`)**
   - `ca`: cross-attention difference only (previous behavior).
   - `drop`: bit-confidence drop from the same two-row pass:
     ```text
     drop = mean_b(max(P_source_prompt[source_bit] - P_target_prompt[source_bit], 0))
     ```
     (also saves `conf = mean_b(1 - P_target_prompt[source_bit])` as `conf_s13`).
   - `fused` (default): weighted normalized fusion
     ```text
     S = CA_DIFF_FUSE_W * norm(D_ca) + (1 - CA_DIFF_FUSE_W) * norm(D_drop)
     M = 1[S > Quantile(S, CA_DIFF_QUANTILE)]
     ```
     default `CA_DIFF_FUSE_W=0.5`. All three signals are computed in one run and saved
     (`mask_ca.png`, `mask_drop.png`, `mask_fused.png`, `signal_comparison.png`), so you can compare
     them without rerunning.
   - **Continuous multi-scale fusion** (`CA_DIFF_MULTISCALE=1`, default):
     maps are also computed at coarse scales `CA_DIFF_COARSE_SCALES=4,5,6`, bilinearly upsampled
     to the target scale (13 = 64×64), then fused before thresholding:
     ```text
     S = CA_DIFF_COARSE_W * mean(upsample(norm(D_4), norm(D_5), norm(D_6)))
         + (1 - CA_DIFF_COARSE_W) * norm(D_13)
     M = 1[S > Quantile(S, CA_DIFF_QUANTILE)]
     ```
     default `CA_DIFF_COARSE_W=0.6`. Coarse maps are never thresholded on the coarse grid, so the
     mask boundary remains at scale-13 precision while coarse scales pull the mask toward the
     body/pose region. Set `CA_DIFF_MULTISCALE=0` for the old single-scale mask.

4. **Mask-only output (`PIPELINE=ca_diff_mask`, default for this experiment)**
   - Does **not** run image editing. Outputs:
     - `mask_on_source.png`: source image with red edited-mask fill + yellow contour and labels,
     - `ca_diff_figure.png`: paper-style figure with source image, source+mask overlay, changed-word
       `A_s` / `A_t` maps, `D_k`, and binary `M_k`,
     - `signal_comparison.png`: side-by-side source overlays for CA-diff, bit-drop, and fused masks,
     - `mask_ca.png`, `mask_drop.png`, `mask_fused.png`: pixel masks for all three signals,
     - `ca_diff_mask.png`, `ca_diff_mask_grid.png`: selected-signal pixel/token-grid masks,
     - `ca_diff_maps.npz`: `A_src_s13`, `A_tgt_s13`, `raw_attn_*`, `ca_diff_*`, `drop_*`, `conf_s13`,
       `fused_*`, `selected_*`, `multiscale_{ca,drop,fused}_*`, `mask_pixel*`, `mask_input`,
     - `<out_dir>/overview_masks.png` and `overview_masks.html`: all cases as a contact sheet/page.
4. **Combined edit with AREdit bit flips (`PIPELINE=ca_diff`)**
   - Uses the same improved multi-scale CA-diff/fused mask as the spatial gate, and combines it with
     AREdit's per-bit probability drop. At every editable scale (`si >= GAMMA`):
     ```text
     bit_flip = (P_src[R_k] - P_tgt[R_k] > AREDIT_TAU) AND spatial_CA_mask
     R_k^tgt  = bit_flip ? R'_k (target sample) : R_k (source bit)
     ```
     `CA_DIFF_DROP_GATE=1` is the default; set `0` to flip every bit inside the mask without the
     AREdit drop test. `CA_DIFF_DROP_MODE` selects the drop threshold:
     - `auto` (default): `min(AREDIT_TAU, Quantile(drop_inside_mask, CA_DIFF_DROP_QUANTILE))`
       so it never becomes stricter than AREdit's tau, but falls back to the top drop bits when
       probabilities are nearly equal (e.g. generic source prompt vs target prompt);
     - `abs`: literal AREdit `drop > AREDIT_TAU`;
     - `relative`: `drop > Quantile(drop_inside_mask, CA_DIFF_DROP_QUANTILE)`.
     `CA_DIFF_DROP_QUANTILE=0.8` ranks **all bits spatially inside the mask** by AREdit drop
     and keeps the top ~20% (`(1 - q)` fraction); `auto` uses the absolute `tau` selection when
     it selects at least that many bits, otherwise falls back to the ranked top fraction.
     `CA_DIFF_EDIT_MASK_SCALE=13` resizes the mask to all edit scales;
     `CA_DIFF_MASK_COMBINE=none|given|bound`; `GAMMA` source-prefix scales.

Run the mask-only experiment on the GPU server:

```bash
# One-command minimal setup for this experiment only (server venv only; no eval models/flash-attn)
# Installs minimal packages, Infinity-2B + VAE + flan-t5-xl, checks dataset/prompts.
cd /workspace/LE-VAR
bash scripts/setup_ca_diff_mask.sh

# Setup + run all 42 cases in one go
bash scripts/setup_ca_diff_mask.sh --run

# Setup only specific steps / check later
STEPS=check bash scripts/setup_ca_diff_mask.sh
STEPS=weights bash scripts/setup_ca_diff_mask.sh
```

`setup_ca_diff_mask.sh` uses `/venv/main` when present (or a dedicated `/workspace/levar-venv`
when `/workspace` is writable) and refuses to use/install into `/home/ubuntu/...` Python.

```bash
# Quick 5-case check (CSV source prompts loaded automatically when SOURCE_PROMPT_FILE is empty)
PIPELINE=ca_diff_mask \
LIMIT=5 SAMPLE_MIX=dog:2,cat:2,other:1 \
OUT_DIR=outputs/ca_diff_mask_5 bash scripts/aredit_repro.sh

# All 42 retain_object=true foreground cases
PIPELINE=ca_diff_mask SOURCE_PROMPT_FILE=docs/source_target_prompts_imba42.csv \
LIMIT=-1 SAMPLE_MIX= \
OUT_DIR=outputs/ca_diff_mask_all42 bash scripts/aredit_repro.sh

# Optional if you want to also run the masked edit after masks
PIPELINE=ca_diff SOURCE_PROMPT_FILE=docs/source_target_prompts_imba42.csv \
LIMIT=-1 SAMPLE_MIX= \
OUT_DIR=outputs/ca_diff_mln_all42 bash scripts/aredit_repro.sh
```

Combined CA-diff mask + AREdit bit-flip edit:

```bash
PIPELINE=ca_diff SOURCE_PROMPT_FILE=docs/source_target_prompts_imba42.csv \
CA_DIFF_LAYER_START=3 CA_DIFF_LAYER_END=14 \
CA_DIFF_QUANTILE=0.90 CA_DIFF_SMOOTH=1.0 \
CA_DIFF_SIGNAL=fused CA_DIFF_FUSE_W=0.5 \
CA_DIFF_MULTISCALE=1 CA_DIFF_COARSE_SCALES=4,5,6 CA_DIFF_COARSE_W=0.6 \
CA_DIFF_DROP_GATE=1 AREDIT_TAU=0.2 GAMMA=3 \
CA_DIFF_MASK_COMBINE=bound \
LIMIT=5 SAMPLE_MIX=dog:2,cat:2,other:1 \
OUT_DIR=outputs/ca_diff_aredit_5 bash scripts/aredit_repro.sh
```

`CA_DIFF_DROP_GATE=1` (default) means: inside the multi-scale CA-diff mask, flip a bit only when
`P_src[R_k] - P_tgt[R_k] > AREDIT_TAU`; outside the mask keep source bits. `GAMMA=3` freezes
scales 1-3 exactly from source.

Useful ca_diff overrides: `CA_DIFF_SCALES` (default `13`), `CA_DIFF_LAYER_START` (default `0`),
`CA_DIFF_LAYER_END` (default `0` = all layers), `CA_DIFF_QUANTILE` (default `0.90`),
`CA_DIFF_SMOOTH` (default `1.5`; `0` disables), `CA_DIFF_SIGNAL` (`ca|drop|fused`, default `fused`),
`CA_DIFF_FUSE_W` (default `0.5`), `CA_DIFF_MULTISCALE` (`1|0`, default `1`),
`CA_DIFF_COARSE_SCALES` (default `4,5,6`), `CA_DIFF_COARSE_W` (default `0.6`),
`CA_DIFF_TOKEN_MODE` (`all|shared|unmatched`),
`CA_DIFF_EDIT_MASK_SCALE` (`13` or `0` per-scale),
`CA_DIFF_MASK_COMBINE` (`none|given|bound`), `CA_DIFF_DROP_GATE` (default `1` = combined AREdit bit flip),
`CA_DIFF_DROP_MODE` (`auto|abs|relative`, default `auto`), `CA_DIFF_DROP_QUANTILE` (default `0.8`).

## Code

- `infinity/models/aredit_editor.py` — AREdit cache pass, edit pass, drop mask, re-assembly,
  attention control, adaptive retain=true pipeline (`adaptive_aredit_edit`), mask conditioning,
  target cell mask update, cross-attention-difference mask discovery (`cross_attention_diff_masks`)
  and CA-diff edit pipeline (`ca_diff_edit`).
- `tools/run_aredit.py` — CPAM dataset runner (same data/mask/image loading and trajectory helper as
  `tools/run_cpam_edit.py`), outputs per-record folders with `source.png`, `recon.png`,
  `edited.png`, `mask_allowed.png`, `target_mask.png`, `aredit_maps.png/.npz`,
  `target_masks.png` (adaptive), `aredit_trajectory.png`, `grid.png`.
- `scripts/aredit_repro.sh` — default 5-case runner.
- `scripts/setup_ca_diff_mask.sh` — minimal one-command server setup for the mask-only CA-diff
  experiment (server venv only, minimal packages, Infinity-2B + VAE + flan-t5-xl, checks, optional --run).
- `tools/test_aredit_repro.py` — helper unit checks (no GPU/weights needed).

## Pull code and set up everything

### 1. Push from the local repo (once)

```bash
cd /home/ubuntu/Hoang/Research/LE-VAR-edit1
git push -u origin aredit-repro
```

### 2. Pull/checkout on the GPU server

Fresh clone:

```bash
git clone -b aredit-repro https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR
```

Existing clone:

```bash
cd /workspace/LE-VAR
git fetch origin aredit-repro
git switch -c aredit-repro --track origin/aredit-repro
# if the branch already exists locally:
# git switch aredit-repro && git pull --ff-only origin aredit-repro
```

### 3. Dataset (git-ignored)

If `data/CPAM/datasets/final_dataset_IMBA/` is missing on the server, copy it from your machine:

```bash
# from your local machine (replace PORT/HOST)
rsync -avz -e "ssh -p <PORT>" \
  /home/ubuntu/Hoang/Research/LE-VAR-edit1/data/CPAM/datasets/final_dataset_IMBA/ \
  root@<HOST>:/workspace/LE-VAR/data/CPAM/datasets/final_dataset_IMBA/
```

or from another copy on the same machine:

```bash
mkdir -p data/CPAM/datasets
cp -a /path/to/final_dataset_IMBA data/CPAM/datasets/
```

### 4. Packages, weights, and checks

Run once on the server (installs Python packages, Infinity-2B + VAE + flan-t5-xl weights, evaluation models, and
checks GPU/imports/weights/dataset):

```bash
cd /workspace/LE-VAR
bash scripts/setup.sh
```

What it runs:

```bash
# pip packages (torch 2.5.1 cu124 only if CUDA torch is missing), flash-attn optional
VENV=/venv/main              # scripts/env.sh activates this if present; VENV=none keeps current Python
# Infinite-2B weights + VAE + flan-t5-xl -> weights/
# CLIP-L/14, DINOv2-base, CLIPSeg -> HF cache
bash scripts/setup.sh
```

Subset or model override:

```bash
STEPS=check bash scripts/setup.sh          # only verify environment after setup
STEPS=weights bash scripts/setup.sh        # download weights only
MODEL=8b bash scripts/setup.sh             # 8B weights instead of 2B
MODEL=all bash scripts/setup.sh
```

If the dataset was copied after `setup.sh` ran, just re-check:

```bash
STEPS=check bash scripts/setup.sh
```

Quick manual verification before running AREdit:

```bash
source scripts/env.sh
require_env 2b
python3 -c "import json; print(len(json.load(open('data/CPAM/datasets/final_dataset_IMBA/data.json'))), 'records')"
python3 tools/test_aredit_repro.py
```

Expected dataset size: `104` records (42 `retain_object=true` foreground records used by the default experiments).

## Run

```bash
# Default 5 cases (2 dog, 2 cat, 1 other retain_object=true foreground), AREdit gamma=3 tau=0.2
VARIANTS= OUT_DIR=outputs/aredit_repro bash scripts/aredit_repro.sh

# All 42 retain_object=true foreground records
LIMIT=-1 SAMPLE_MIX= VARIANTS= OUT_DIR=outputs/aredit_repro_all42 bash scripts/aredit_repro.sh
```

Useful overrides:

```bash
# strict user-mask multiplication (AREdit literal), gamma=3, tau=0.2
AREDIT_MASK_MODE=given bash scripts/aredit_repro.sh

# Optional ablation: neutral source-like prompt derived from object_prompt
SOURCE_PROMPT_MODE=neutral bash scripts/aredit_repro.sh

# Optional AREdit attention-control mode (needs prompt alignment; use neutral or explicit prompt)
SOURCE_PROMPT_MODE=neutral ATTENTION_CONTROL=1 GAMMA=0 AREDIT_TAU=0.1 bash scripts/aredit_repro.sh

# Optional explicit source caption
SOURCE_PROMPT="A photo of a standing brown dog." bash scripts/aredit_repro.sh

# no guidance (pure target-prompt sampling) / background-preserving dilated bound smaller
CFG=1 AREDIT_MASK_BOUND=0.2 bash scripts/aredit_repro.sh
```

Key env variables: `GAMMA`, `AREDIT_TAU`, `CFG`, `TAU`, `TOP_K`, `TOP_P`,
`AREDIT_MASK_MODE` (`bound|given|none`), `AREDIT_MASK_BOUND`,
`ATTENTION_CONTROL`, `ATTENTION_MAX_RES`, `SOURCE_PROMPT`, `SOURCE_PROMPT_MODE`,
`LIMIT`, `SAMPLE_MIX`, `RETAIN_FILTER`, `OBJECT_FILTER`, `OUT_DIR`, `OVERWRITE`.
