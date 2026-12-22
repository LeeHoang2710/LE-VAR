# SPACE-VAR Runbook — Setup and Commands

Branch: `cpam`  
Dataset: original PIE-Bench, 700 cases in `data/PIE_Bench/`  
Backbone: Infinity-2B (default) or Infinity-8B  
Method: **SPACE-VAR** — scales 1–3 source anchor, scales 4–7 contrast-gated mutual attention + soft differential edit, scales 8–13 target refinement with mask-gated residual writing.

## 1. Pull code

On the GPU server:

```bash
cd /workspace/LE-VAR

git fetch origin cpam
git checkout cpam
git pull origin cpam
```

Fresh clone alternative:

```bash
git clone -b cpam git@github.com:LeeHoang2710/LE-VAR.git /workspace/LE-VAR
cd /workspace/LE-VAR
```

PIE-Bench data, images, decoded masks, and `retain_object` labels are already in
`data/PIE_Bench/`.

## 2. Setup Python environment and packages

Do **not** install packages into `/home/ubuntu/...` Python or virtualenvs. Use
`/venv/main` if it exists, otherwise create `/workspace/levar-venv`.

```bash
cd /workspace/LE-VAR

if [ -f /venv/main/bin/activate ]; then
  VENV=/venv/main
else
  VENV=/workspace/levar-venv
  python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"

python3 -m pip install -U pip

# CUDA PyTorch; skip if torch with CUDA is already installed
python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || \
python3 -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124

python3 -m pip install \
  "transformers==4.49.0" \
  "timm==0.9.6" \
  huggingface_hub \
  sentencepiece \
  protobuf \
  safetensors \
  einops \
  imageio \
  opencv-python-headless \
  pandas \
  pillow \
  pyyaml \
  pytz \
  tqdm \
  numpy
```

`flash_attn` is optional; `infinity/models/basic.py` falls back to PyTorch SDPA
when it is not installed.

## 3. Download weights

```bash
cd /workspace/LE-VAR
mkdir -p weights

curl -L --fail -o weights/infinity_2b_reg.pth \
  https://huggingface.co/FoundationVision/Infinity/resolve/main/infinity_2b_reg.pth

curl -L --fail -o weights/infinity_vae_d32reg.pth \
  https://huggingface.co/FoundationVision/Infinity/resolve/main/infinity_vae_d32reg.pth

# flan-t5-xl (choose one)
hf download google/flan-t5-xl --local-dir weights/flan-t5-xl
# or: huggingface-cli download google/flan-t5-xl --local-dir weights/flan-t5-xl
```

Expected paths:

```text
weights/infinity_2b_reg.pth
weights/infinity_vae_d32reg.pth
weights/flan-t5-xl/
```

## 4. Sanity check

```bash
cd /workspace/LE-VAR
source "${VENV:-/venv/main}/bin/activate"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# CPU mock test for SPACE-VAR engine (no weights / GPU needed)
python3 tools/test_pie_space_var.py

python3 - <<'PY'
import os, torch, timm, transformers
import numpy, PIL, cv2, pandas, einops, sentencepiece
assert torch.cuda.is_available(), "CUDA GPU not visible"
for p in ["weights/infinity_2b_reg.pth", "weights/flan-t5-xl"]:
    assert os.path.exists(p), f"missing {p}"
assert any(f.startswith("infinity_vae_d32") and f.endswith(".pth")
           for f in os.listdir("weights")), "missing infinity VAE weights"
print("setup OK:", torch.__version__, transformers.__version__, timm.__version__)
PY
```

## 5. Run SPACE-VAR

Set `CASES` to `5`, `20`, or `all` (700). Use a different `OUT_DIR` per run.

### 5 cases

```bash
cd /workspace/LE-VAR
CASES=5 OUT_DIR=outputs/space_var_5 bash scripts/pie_space_var.sh
```

### 20 cases

```bash
CASES=20 OUT_DIR=outputs/space_var_20 bash scripts/pie_space_var.sh

# only retain_object=true cases
CASES=20 RET=true OUT_DIR=outputs/space_var_ret20 bash scripts/pie_space_var.sh

# only retain_object=false cases
CASES=20 RET=false OUT_DIR=outputs/space_var_noret20 bash scripts/pie_space_var.sh
```

### All 700 cases

```bash
CASES=all OUT_DIR=outputs/space_var_all bash scripts/pie_space_var.sh
```

### Specific case ids or slices

```bash
# comma-separated PIE case ids
IDS=000000000000,514000000002 OUT_DIR=outputs/space_var_ids bash scripts/pie_space_var.sh

# start at case index 100, run 20 cases
START=100 CASES=20 OUT_DIR=outputs/space_var_slice bash scripts/pie_space_var.sh

# overwrite existing results
OVERWRITE=1 CASES=5 OUT_DIR=outputs/space_var_5 bash scripts/pie_space_var.sh
```

## 6. Ablation commands

```bash
# no CGMA source-context attention
CASES=20 USE_CGMA=0 OUT_DIR=outputs/ablate_nocgma bash scripts/pie_space_var.sh

# no residual gate
CASES=20 USE_RESIDUAL_GATE=0 OUT_DIR=outputs/ablate_nogate bash scripts/pie_space_var.sh

# hard edit state instead of soft continuous expected bits
CASES=20 USE_SOFT_EDIT=0 OUT_DIR=outputs/ablate_hard bash scripts/pie_space_var.sh

# disable confidence margin
CASES=20 CONF_MARGIN=0 OUT_DIR=outputs/ablate_nomargin bash scripts/pie_space_var.sh

# ignore retain_object labels
CASES=20 USE_RETAIN_FLAG=0 OUT_DIR=outputs/ablate_noretainflag bash scripts/pie_space_var.sh

# disable source-prefix editability probe (mask-only CGMA gate)
CASES=20 PROBE_EDITABILITY=0 OUT_DIR=outputs/ablate_noprobe bash scripts/pie_space_var.sh
```

## 7. Default configuration

| Env | Default | Meaning |
|---|---|---|
| `CASES` | `all` | number of cases or `all` |
| `RET` | `all` | `all`, `true`, `false` (`retain_object` filter) |
| `OUT_DIR` | `outputs/pie_space_var` | output directory |
| `ANCHOR_END` | `3` | 1-based last source-anchored scale |
| `EDIT_END` | `7` | 1-based last differential-edit scale |
| `ETA_SCHEDULE` | `1.0,0.85,0.70,0.50` | edit strength for scales 4–7; scale 7 = `0.50` |
| `SOURCE_RHO` | `0.99` | source-bit anchor probability |
| `CONF_MARGIN` | `0.05` | if `|Q_edit - 0.5| < margin`, revert bit to source anchor |
| `USE_SOFT_EDIT` | `1` | continuous expected-bit edit state |
| `USE_CGMA` | `1` | contrast-gated mutual attention |
| `CGMA_LAMBDA` | `0.5` | source-context mixing strength |
| `CGMA_LAYER_START/END` | `0/-1` | 0-based block range; `-1` = all remaining blocks |
| `CGMA_ROWS` | `e` | `e` = target row only; `eu` = target + null rows |
| `USE_RETAIN_FLAG` | `1` | use dataset `retain_object` label for inside-mask CGMA |
| `USE_RESIDUAL_GATE` | `1` | mask-gated residual writing |
| `GATE_DILATE/BLUR` | `0/0` | optional mask dilation / box blur at mask resolution |
| `PROBE_EDITABILITY` | `1` | source-prefix prompt-contrast probe for CGMA gating |
| `CFG` | `4` | CFG scale (2B) |
| `TAU` | `0.5` | sampling temperature (2B) |
| `SEED` | `0` | random seed |
| `TOP_K` | `900` | sampling top-k |
| `TOP_P` | `0.97` | sampling top-p |

## 8. Outputs

For each case:

```text
<OUT_DIR>/
  <case_id>/
    edited.png      # edited image
    compare.png     # source | source + given mask | edited
    meta.json       # retain_object flag, prompts, config, per-scale phase info
```

Example:

```text
outputs/space_var_5/000000000000/edited.png
outputs/space_var_5/000000000000/compare.png
outputs/space_var_5/000000000000/meta.json
```

## 9. Method summary

For scale `k = 4..7` on the shared edited prefix:

```text
D_k = Q_k^t - Q_k^s
A_k = rho if source bit = 1 else 1 - rho
Q_edit = clip(A_k + eta_k * M_k * D_k, 0, 1)
if |Q_edit - 0.5| < CONF_MARGIN:
    Q_edit = A_k
c_edit = BSQ(2 * Q_edit - 1)        # soft continuous code when USE_SOFT_EDIT=1
```

Residual gate on edit/refine scales:

```text
c_out_k = c_src_k + G * (up(c_edit_k) - up(c_src_k))
```

where `G` is the given mask resampled to the final VAE latent grid. Scales 1–3
copy the exact source residual; scales 8–13 use target-prompt CFG sampling with
the same residual gate.
