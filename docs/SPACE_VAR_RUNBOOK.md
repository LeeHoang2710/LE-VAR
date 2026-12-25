# SPACE-VAR Runbook — Setup and Commands

Branch: `cpam`  
Dataset: original PIE-Bench, 700 cases in `data/PIE_Bench/`  
Backbone: Infinity-2B (default) or Infinity-8B  
Method: **SPACE-VAR with unified CPAM/MasaCtrl source attention (CGMA)** — scales 1–7 edit, scales 8–13 refine, same rule for all cases.

Gate modes (`GATE_MODE`):
- `shift` (new default): `s = |Q_target_cfg - r_src|`, `w = M_eff * s`, `Q_edit = A + w*(Q_target_cfg - A)`. No contrast `e`, no source row C.
- `contrast`: previous best-result version, `gate = min(1, |Q_t-Q_s|/0.05)`, `w = M_eff * EDIT_STRENGTH * gate`.
- Dynamic target support (default on, `USE_DYNAMIC_MASK=1`): the source mask is the editable core; the target support grows by `DYN_DILATE` pixels (default 16) around the source mask, and token demand `u = mean_b |Q_cfg - r_src|` expands it further where `u > DYN_TAU` (default 0.50, starting at `DYN_START=3`). Outside the source mask, target CFG writes directly, and the accumulated support is used by the residual gate so new objects are not clipped to the source mask.
- CGMA attention is still the simple mask-only version. Use `USE_DYNAMIC_MASK=0` to recover the fixed-mask residual behavior.

Illustrated explainer: `docs/SPACE_VAR_METHOD_EXPLAINED.pdf` (source: `docs/SPACE_VAR_METHOD_EXPLAINED.html`).

## 1. Pull code

```bash
cd /workspace/LE-VAR
git fetch origin cpam
git checkout cpam
git pull origin cpam
```

Fresh clone:

```bash
git clone -b cpam git@github.com:LeeHoang2710/LE-VAR.git /workspace/LE-VAR
cd /workspace/LE-VAR
```

## 2. Setup Python packages (server only)

Do **not** install packages into `/home/ubuntu/...` Python/venvs. Use `/venv/main`
if present, otherwise `/workspace/levar-venv`.

```bash
cd /workspace/LE-VAR
if [ -f /venv/main/bin/activate ]; then VENV=/venv/main; else VENV=/workspace/levar-venv; python3 -m venv "$VENV"; fi
source "$VENV/bin/activate"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"

python3 -m pip install -U pip
python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || \
python3 -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124

python3 -m pip install \
  "transformers==4.49.0" "timm==0.9.6" huggingface_hub sentencepiece \
  protobuf safetensors einops imageio opencv-python-headless pandas pillow \
  pyyaml pytz tqdm numpy
```

`flash_attn` is optional; `basic.py` falls back to PyTorch SDPA.

## 3. Download weights

```bash
cd /workspace/LE-VAR
mkdir -p weights
curl -L --fail -o weights/infinity_2b_reg.pth \
  https://huggingface.co/FoundationVision/Infinity/resolve/main/infinity_2b_reg.pth
curl -L --fail -o weights/infinity_vae_d32reg.pth \
  https://huggingface.co/FoundationVision/Infinity/resolve/main/infinity_vae_d32reg.pth
hf download google/flan-t5-xl --local-dir weights/flan-t5-xl
```

## 4. Sanity check

```bash
cd /workspace/LE-VAR
source "${VENV:-/venv/main}/bin/activate"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 tools/test_pie_space_var.py
```

## 5. Run

```bash
cd /workspace/LE-VAR

# 5 cases (new shift gate default)
CASES=5 OUT_DIR=outputs/space_var_5 bash scripts/pie_space_var.sh

# batched forward, 4 cases per batch (memory ~3-4x sequential; reduce if OOM)
CASES=all BATCH_SIZE=4 OUT_DIR=outputs/space_var_shift_b4 bash scripts/pie_space_var.sh

# previous best-result contrast gate
CASES=5 GATE_MODE=contrast EDIT_STRENGTH=1.0 CONTRAST_GATE=0   OUT_DIR=outputs/space_var_contrast bash scripts/pie_space_var.sh

# 20 cases with retain_object=true (filter only; method is identical for true/false)
CASES=20 RET=true OUT_DIR=outputs/space_var_ret20 bash scripts/pie_space_var.sh

# 20 cases with retain_object=false
CASES=20 RET=false OUT_DIR=outputs/space_var_noret20 bash scripts/pie_space_var.sh

# all 700
CASES=all OUT_DIR=outputs/space_var_all bash scripts/pie_space_var.sh

# overwrite / ids / slice
OVERWRITE=1 CASES=5 OUT_DIR=outputs/space_var_5 bash scripts/pie_space_var.sh
IDS=000000000001,000000000031 OUT_DIR=outputs/space_var_ids bash scripts/pie_space_var.sh
START=100 CASES=20 OUT_DIR=outputs/space_var_slice bash scripts/pie_space_var.sh
```

## 6. Ablations / options

```bash
CASES=20 USE_SOFT_EDIT=0 OUT_DIR=outputs/ablate_hard bash scripts/pie_space_var.sh
CASES=20 USE_RESIDUAL_GATE=0 OUT_DIR=outputs/ablate_nogate bash scripts/pie_space_var.sh
CASES=20 SHEET_COLS=4 SHEET_CELL_WIDTH=650 OUT_DIR=outputs/space_var_20_wide bash scripts/pie_space_var.sh
SHEET_COLS=0 ...  # disable contact sheet
```

## 7. Default configuration

| Env | Default | Meaning |
|---|---|---|
| `CASES` | `all` | number of cases or `all` |
| `RET` | `all` | `all` / `true` / `false` dataset filter only |
| `OUT_DIR` | `outputs/pie_space_var` | output directory |
| `SOURCE_RHO` | `0.80` | source-bit anchor probability |
| `EDIT_STRENGTH` | `0.5` | blend strength toward target CFG |
| `CONTRAST_GATE` | `0.05` | prompt-contrast gate scale (`0` disables) |
| `USE_SOFT_EDIT` | `1` | continuous expected-bit edit state; `0` = hard threshold |
| `USE_RESIDUAL_GATE` | `1` | source residual outside mask |
| `GATE_DILATE/BLUR` | `0/0` | optional mask dilation / box blur |
| `USE_CGMA` | `1` | CPAM/MasaCtrl source-attention mixing |
| `CGMA_LAMBDA` | `0.25` | source-attention strength outside mask (`Gamma=lambda*(1-M_eff)`) |
| `CFG` | `4` | CFG scale |
| `TAU` | `0.5` | sampling temperature |
| `TOP_K` | `900` | top-k |
| `TOP_P` | `0.97` | top-p |
| `SEED` | `0` | random seed |
| `SHEET_COLS` | `2` | columns in contact sheet (`0` disables) |
| `SHEET_CELL_WIDTH` | `900` | width of one compare cell |
| `SHEET_MAX_CASES` | `40` | max cases per contact-sheet image |

## 8. Outputs

```text
<OUT_DIR>/
  <case_id>/
    edited.png
    compare.png      # source | source + given mask | edited
    meta.json
  compare_sheet.png  # grid of compare.png for selected cases
```

## 9. Quantitative evaluation (PIE-Bench metrics)

Install evaluation packages once in the server venv (not `/home/ubuntu`):

```bash
source "${VENV:-/venv/main}/bin/activate"
python3 -m pip install torchmetrics lpips scikit-image
```

Run all official-style PIE-Bench metrics on all outputs:

```bash
cd /workspace/LE-VAR
OUT_DIR=outputs/space_var_all bash scripts/eval_pie_space_var.sh
```

Outputs:

```text
outputs/space_var_all/eval/
  per_case_metrics.csv
  metrics.json
  metrics.md          # our metrics + comparison with published VAR papers
```

Official-style metrics computed: `structure_distance`, `psnr_unedit_part`,
`lpips_unedit_part`, `mse_unedit_part`, `ssim_unedit_part`,
`clip_similarity_source_image`, `clip_similarity_target_image`,
`clip_similarity_target_image_edit_part`.

Notes:
- Edited outputs are resized to source resolution (512×512) for evaluation.
- Mask decoding follows PnPInversion (`mask_decode` with border forced to 1).
- Full-image masks give `nan` for `*_unedit_part` and are skipped in the mean;
  background metrics are averaged over local-mask cases.
- `structure_distance` uses DINO ViT-B/8 via `torch.hub`; if it cannot download,
  use `SKIP_STRUCTURE_DISTANCE=1`.

## 10. Method formula

Scales 1–7:

```text
e     = |Q_target_raw - Q_source_raw|
A     = 0.80 if source_bit=1 else 0.20
gate  = min(1, e / 0.05)
M_eff = 1 for scales 1-2; area mask for scales 3-7
w      = clamp(M_eff * 0.5 * gate, 0, 1)
Q_edit = A + w * (Q_target_cfg - A)
```

Scales 8–13: target-prompt CFG sampling.

All scales:

```text
c_out_k = c_src_k + G * (up(c_edit_k) - up(c_src_k))
```

CGMA (minimal CPAM/MasaCtrl source attention):

```text
Gamma  = lambda * (1 - M_eff)                   # outside mask = lambda, inside = 0
out_E  = (1 - Gamma)*Attn(q_E; K_E, V_E)
       + Gamma*Attn(q_E; K_S, V_S)               # source row S teacher-forced
```

Same rule for every case; all edit scales/blocks; scales 1-2 have M_eff=1 → Gamma=0.

`retain_object` labels are not used in the edit rule; the same pipeline is applied
to all cases.
