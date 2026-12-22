# SPACE-VAR on Infinity (VAR) for PIE-Bench

**SPACE-VAR** = Scale-Phase Anchor-Context Editing for Visual Autoregressive Models.

Training-free, inversion-free editor using Infinity-2B/8B and the PIE-Bench given
edit mask. Fixed 1-based scale schedule:

| Phase | Scales | Mechanism |
|---|---:|---|
| Contextual Edit | `1..7` | CPAM/MasaCtrl-style contrast-gated mutual attention (CGMA) + soft differential edit (SDE) from source-vs-target prompt probability contrast. Default `ANCHOR_END=0`: no source copy; editing starts at scale 1 |
| Refine | `8..13` | target-prompt CFG sampling + position-wise residual gate |

Set `ANCHOR_END=3` if you want the earlier source-anchor-prefix variant (scales 1–3 copied from source, edit 4–7).

All edit/refine scales are written through a mask-gated residual field, so the
source residual outside the edit mask is preserved exactly (up to VAE decode
boundary effects).

## Retain-object labels

`data/PIE_Bench/retain_object.json` and `retain_object.csv` contain the
`retain_object` flag for all 700 cases; `index.csv` has the same columns.

- `true` (187 cases): same source object identity kept (pose, expression, color,
  material, state, shape, size, local content edits).
- `false` (513 cases): object replacement, addition, deletion, background,
  style, or other scene/weather/lighting transformation.

In the editor, `retain_object=true` lets CGMA use source context inside the mask
for low-contrast tokens (identity preservation); `retain_object=false` disables
inside-mask source context while still keeping source context outside the mask.
Set `USE_RETAIN_FLAG=0` to ignore the label.

## Files

| File | Purpose |
|---|---|
| `infinity/models/space_var_editor.py` | editor engine (`SpaceVarConfig`, `space_var_edit`) |
| `tools/run_pie_space_var.py` | PIE-Bench runner |
| `scripts/pie_space_var.sh` | shell wrapper / env settings |
| `tools/test_pie_space_var.py` | CPU mock test (no weights) |
| `tools/label_pie_retain_object.py` | regenerate retain-object labels |

## Pull and setup (server)

```bash
cd /workspace/LE-VAR
git fetch origin cpam
git checkout cpam
git pull origin cpam
```

Use `/venv/main` or a dedicated `/workspace/levar-venv`; do **not** install into
`/home/ubuntu/...`. Packages/weights follow `docs/PIE_MLN_MASK.md`:

```bash
# weights expected under weights/
#   weights/infinity_2b_reg.pth
#   weights/infinity_vae_d32reg.pth
#   weights/flan-t5-xl/
```

Run CPU mock tests (no weights/GPU):

```bash
python3 tools/test_pie_space_var.py
```

## Run

```bash
# 5 cases
CASES=5 OUT_DIR=outputs/pie_space_var_5 bash scripts/pie_space_var.sh

# 20 retain-only cases
CASES=20 RET=true OUT_DIR=outputs/pie_space_var_ret20 bash scripts/pie_space_var.sh

# all 700
CASES=all OUT_DIR=outputs/pie_space_var_all bash scripts/pie_space_var.sh

# ablation: no CGMA / no residual gate / no soft edit
CASES=20 USE_CGMA=0 OUT_DIR=outputs/ablate_nocgma bash scripts/pie_space_var.sh
CASES=20 USE_RESIDUAL_GATE=0 OUT_DIR=outputs/ablate_nogate bash scripts/pie_space_var.sh
CASES=20 USE_SOFT_EDIT=0 OUT_DIR=outputs/ablate_hard bash scripts/pie_space_var.sh
```

### Environment options

| Env | Default | Meaning |
|---|---|---|
| `CASES` | `all` | number of cases or `all` (or `LIMIT`) |
| `RET` | `all` | `all`, `true`, `false` retain-object filter |
| `OUT_DIR` | `outputs/pie_space_var` | output directory |
| `ANCHOR_END` | `0` | last source-anchored scale (1-based); `0` = edit from scale 1, no source copy |
| `EDIT_END` | `7` | last differential-edit scale (1-based) |
| `ETA_SCHEDULE` | `1.0,1.0,1.0,1.0,1.0,1.0,1.0` | per-scale edit strength over edit scales (all 1.0) |
| `EDIT_MODE` | `target` | `target`: target-prompt CFG probability inside mask; `differential`: old anchored `Q_t − Q_s` mode |
| `EDIT_STRENGTH` | `0.5` | blend strength toward target probability inside mask (`w = eta·M·strength`) |
| `CONTRAST_GATE` | `0.15` | per-bit gate `min(1, |Q_t − Q_s| / gate)`; `0` disables; larger preserves more |
| `SOURCE_RHO` | `0.80` | source-bit anchor probability (lower = stronger edit) |
| `CONF_MARGIN` | `0.0` | disabled; set >0 to revert bits with `|Q_edit - 0.5| < margin` to source anchor |
| `COARSE_MASK_FULL` | `2` | first N scales use full edit gate instead of area-averaged coarse mask |
| `USE_SOFT_EDIT` | `1` | continuous expected-bit edit state |
| `USE_CGMA` | `1` | contrast-gated mutual attention |
| `CGMA_LAMBDA` | `0.25` | source-context mixing strength |
| `CGMA_LAYER_START/END` | `0/-1` | 0-based block range; `-1` = last block |
| `CGMA_ROWS` | `e` | apply CGMA to target row only or `eu` (target+null) |
| `USE_RETAIN_FLAG` | `1` | use dataset `retain_object` flag for inside-mask CGMA |
| `USE_RESIDUAL_GATE` | `1` | mask-gated residual writing |
| `GATE_DILATE/BLUR` | `0/0` | mask dilation / blur at mask resolution |
| `PROBE_EDITABILITY` | `1` | teacher-forced source-prefix contrast probe |
| `CFG`, `TAU`, `SEED`, `TOP_K`, `TOP_P` | `4/0.5/0/900/0.97` (2B) | sampling settings |
| `SHEET_COLS` | `2` | columns in `compare_sheet.png` (`0` disables) |
| `SHEET_CELL_WIDTH` | `900` | width of one compare cell in pixels |
| `SHEET_MAX_CASES` | `40` | max cases per contact-sheet image; larger runs split into `compare_sheet_001.png`, ... |

## Outputs

Per case `<out_dir>/<case_id>/`:

- `edited.png` — edited image
- `compare.png` — source | source + given mask | edited
- `meta.json` — retain flag, prompts, config, per-scale phase info

Plus one contact sheet in `OUT_DIR`:

- `compare_sheet.png` — grid of all `compare.png` images from the run (labels:
  case id, retain flag, type, instruction). If more than `SHEET_MAX_CASES` cases
  are selected, split into `compare_sheet_001.png`, `compare_sheet_002.png`, ...

## Method details

For scale `k` in the edit phase (1..7 by default; 4..7 when `ANCHOR_END=3`), with shared edited prefix `Z_<k^e`:

1. Run target and source prompts on the same edited prefix to get per-bit
   probabilities `Q_k^t`, `Q_k^s`; contrast `D_k = Q_k^t - Q_k^s`.
2. Source-bit anchor `A_k = rho` if source bit is 1 else `1-rho`.
   Default `EDIT_MODE=target`: `Q_edit = A_k + w (Q_k^{cfg} - A_k)` with
   `w = clip(eta_k M_k EDIT_STRENGTH · gate_k, 0, 1)` where `Q_k^{cfg}` is the target-prompt CFG bit
   probability on the edited prefix. `EDIT_MODE=differential` uses
   `Q_edit = clip(A_k + eta_k M_k (Q_k^t - Q_k^s), 0, 1)`.
   Confidence margin is disabled by default (`conf_margin=0`).
3. Soft code `c_edit = (2 Q_edit - 1)/sqrt(32)` is fed forward (no hard
   quantization in the edit phase).
4. CGMA: self-attention queries come from the target row; keys/values are mixed
   with the teacher-forced source row using
   `Gamma_k(i) = lambda [1 - M_k(i) e_k(i)]` for `retain_object=true` and
   `lambda [1 - M_k(i)]` otherwise. `e_k` is a prompt-contrast editability map
   from a teacher-forced source-prefix probe.
5. Residual gate at the finest VAE grid:
   `c_out_k = c_src_k + G * (up(c_edit_k) - up(c_src_k))`.

For scales 8..13, standard target-prompt CFG sampling is used with the same
residual gate. Final latent is the sum of gated residuals and is VAE-decoded.
With `ANCHOR_END=0` no source residual is copied; source information enters only
through the source-bit anchor `A_k`, CGMA source attention, and the outside-mask
residual gate.
