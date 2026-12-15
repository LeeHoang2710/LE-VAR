#!/usr/bin/env bash
# Set up a GPU server for LE-VAR, once per instance: Python packages, model weights, evaluation models.
# Runs no experiment. Afterwards every run script (edit_cpam.sh, run_edit.sh, sweep_edit.sh, refine_sweep.sh,
# ca_probe.sh) only checks that this was done (scripts/env.sh: require_env) and never installs or downloads.
#
# ---- Copy the code + dataset to the instance (on your machine; <PORT>, <HOST> from the vast.ai "Connect" dialog) ----
#   rsync -avz -e "ssh -p <PORT>" --exclude weights --exclude outputs --exclude .git ./ root@<HOST>:/workspace/LE-VAR/
#   (data/ is git-ignored, so rsync is also how data/CPAM/datasets/final_dataset_IMBA gets there)
#
# ---- On the instance -------------------------------------------------------------------------------------------
#   cd /workspace/LE-VAR
#   bash scripts/setup.sh                      # env + Infinity-2B weights + evaluation models + checks
#   MODEL=8b bash scripts/setup.sh             # 8B weights instead (MODEL=all: both)
#   STEPS=weights bash scripts/setup.sh        # only some steps: comma list of env, weights, eval, check
#
# Steps:
#   env      pip packages into the active Python (VENV, default /venv/main; see scripts/env.sh); torch 2.5.1 cu124 only
#            if torch has no CUDA; flash-attn only as a prebuilt wheel matching torch / CUDA / python / ABI
#            (FLASH_COMPILE=1 builds from source; without it the code uses the PyTorch SDPA fallback)
#   weights  scripts/download_weights.sh MODEL WEIGHTS_DIR, skipped when the files are already there
#   eval     CLIP-L/14, DINOv2-base (tools/score_edits.py) and CLIPSeg (tools/ca_probe.py) into HF_HOME
#   check    GPU, imports, weights, dataset
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

MODEL="${MODEL:-2b}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
DATA_ROOT="${DATA_ROOT:-data/CPAM/datasets/final_dataset_IMBA}"
STEPS="${STEPS:-env,weights,eval,check}"
step() { [[ ",${STEPS}," == *",$1,"* ]]; }
log() { echo -e "\n[setup] $*"; }

# ---------------------------------------------------------------------------------------------------------------------
# env
# ---------------------------------------------------------------------------------------------------------------------
if step env; then
    log "python: $(command -v python3) ($(python3 --version 2>&1))"
    python3 -m pip install -q --upgrade pip
    if ! python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        log "installing torch 2.5.1 (cu124)"
        python3 -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    fi
    log "torch: $(python3 -c 'import torch; print(torch.__version__, torch.version.cuda)')"
    python3 -m pip install -q "transformers==4.49.0" huggingface_hub hf_transfer sentencepiece protobuf \
        timm==0.9.6 einops opencv-python-headless easydict typed-argument-parser omegaconf pyyaml pandas pillow \
        pytz matplotlib imageio safetensors tqdm seaborn colorama ftfy
    if ! python3 -c "import flash_attn" 2>/dev/null; then
        read -r TV CU PY ABI <<<"$(python3 -c "import torch, sys; v = torch.__version__.split('+')[0].split('.'); \
print(f'{v[0]}.{v[1]}', (torch.version.cuda or '0').split('.')[0], f'cp{sys.version_info.major}{sys.version_info.minor}', \
str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())")"
        log "looking for a flash-attn wheel: torch ${TV}, cu${CU}, ${PY}, cxx11abi${ABI}"
        ok=0
        for FV in 2.8.3 2.8.2 2.8.1 2.8.0.post2 2.7.4.post1 2.7.3 2.7.2.post1 2.6.3; do
            WHL="flash_attn-${FV}+cu${CU}torch${TV}cxx11abi${ABI}-${PY}-${PY}-linux_x86_64.whl"
            URL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FV}/${WHL}"
            if curl -sfIL "${URL}" >/dev/null 2>&1; then
                log "installing ${WHL}"
                python3 -m pip install -q "${URL}" && ok=1 && break
            fi
        done
        if [ "${ok}" = "0" ]; then
            if [ "${FLASH_COMPILE:-0}" = "1" ]; then
                log "no matching wheel; compiling flash-attn (10-30 min)"
                MAX_JOBS="${MAX_JOBS:-8}" python3 -m pip install flash-attn --no-build-isolation || true
            else
                log "no matching flash-attn wheel: the code will use the PyTorch SDPA fallback"
            fi
        fi
    fi
fi

# ---------------------------------------------------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------------------------------------------------
if step weights; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    for m in $([ "${MODEL}" = "all" ] && echo "2b 8b" || echo "${MODEL}"); do
        if require_weights "${m}" 2>/dev/null; then
            log "weights (${m}) present in ${WEIGHTS_DIR}"
        else
            log "downloading weights (${m}) to ${WEIGHTS_DIR}"
            bash scripts/download_weights.sh "${m}" "${WEIGHTS_DIR}"
        fi
    done
fi

# ---------------------------------------------------------------------------------------------------------------------
# eval models (Hugging Face cache)
# ---------------------------------------------------------------------------------------------------------------------
if step eval; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    log "evaluation models -> ${HF_HOME:-~/.cache/huggingface}"
    python3 - <<'PY'
from huggingface_hub import snapshot_download
for repo in ('openai/clip-vit-large-patch14', 'facebook/dinov2-base', 'CIDAS/clipseg-rd64-refined'):
    print(f'[setup] {repo}: {snapshot_download(repo_id=repo, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"])}', flush=True)
PY
fi

# ---------------------------------------------------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------------------------------------------------
if step check; then
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
    python3 -c "import torch, transformers; print('[setup] torch', torch.__version__, '| transformers', transformers.__version__)"
    python3 -c "import flash_attn; print('[setup] flash_attn', flash_attn.__version__)" 2>/dev/null \
        || echo "[setup] flash_attn: not installed (SDPA fallback)"
    require_python
    for m in $([ "${MODEL}" = "all" ] && echo "2b 8b" || echo "${MODEL}"); do
        require_weights "${m}"
    done
    if [ -f "${DATA_ROOT}/data.json" ]; then
        log "dataset: ${DATA_ROOT} ($(python3 -c "import json; print(len(json.load(open('${DATA_ROOT}/data.json'))))") records)"
    else
        echo "[setup] dataset not found at ${DATA_ROOT} (data/ is git-ignored). From your machine:" >&2
        echo "        rsync -avz -e 'ssh -p <PORT>' data/CPAM/datasets/ root@<HOST>:$(pwd)/data/CPAM/datasets/" >&2
        exit 1
    fi
    log "ready. Run e.g.:  LIMIT=5 VARIANTS=refine bash scripts/run_edit.sh"
fi
