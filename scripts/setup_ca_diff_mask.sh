#!/usr/bin/env bash
# Minimal server setup for the mask-only Cross-Attention-Driven Masking experiment
# (PIPELINE=ca_diff_mask, Infinity-2B, last scale 13, all layers 0-31 by default, q=0.90).
#
# Installs/checks ONLY:
#   - Python packages needed by the mask-only path (no flash-attn, no eval models)
#   - Infinity-2B transformer + BSQ VAE + flan-t5-xl in WEIGHTS_DIR
#   - dataset + 42-case source-target prompt CSV
# It NEVER installs packages into /home/ubuntu/... Python/virtualenvs.
#
# Usage on the GPU server:
#   cd /workspace/LE-VAR
#   bash scripts/setup_ca_diff_mask.sh            # setup + check, then print run command
#   bash scripts/setup_ca_diff_mask.sh --run      # setup + check + run all 42 cases
#   STEPS=check bash scripts/setup_ca_diff_mask.sh
#   STEPS=weights bash scripts/setup_ca_diff_mask.sh
#
# Optional env:
#   VENV=/venv/main | /path/to/venv | none   (default: /venv/main if present, else dedicated /workspace/levar-venv)
#   WEIGHTS_DIR=weights
#   DATA_ROOT=data/CPAM/datasets/final_dataset_IMBA
#   OUT_DIR=outputs/ca_diff_mask_all42
#   LIMIT=-1 SAMPLE_MIX=   (default all 42 retain_object=true foreground cases)
#   CA_DIFF_SCALES=13 CA_DIFF_LAYER_START=0 CA_DIFF_LAYER_END=0 CA_DIFF_QUANTILE=0.90 CA_DIFF_SMOOTH=1.5
#   CA_DIFF_SIGNAL=fused|ca|drop CA_DIFF_FUSE_W=0.5
#   CA_DIFF_MULTISCALE=1 CA_DIFF_COARSE_SCALES=4,5,6 CA_DIFF_COARSE_W=0.6
#   CA_DIFF_DROP_GATE=1 CA_DIFF_DROP_MODE=auto CA_DIFF_DROP_QUANTILE=0.8
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"

STEPS="${STEPS-env,weights,check}"
step() { [[ ",${STEPS}," == *",$1,"* ]]; }
log() { echo -e "\n[setup-ca-diff] $*"; }

# ---- optional --run flag ---------------------------------------------------------------------------
RUN="${RUN:-0}"
for arg in "$@"; do
    case "$arg" in
        --run) RUN=1 ;;
        --no-run) RUN=0 ;;
        --help|-h)
            sed -n '1,35p' "$0"
            exit 0
            ;;
        *) echo "unknown argument: $arg (use --run or env vars)" >&2; exit 2 ;;
    esac
done

# ---- choose Python environment (avoid /home/ubuntu venvs) -----------------------------------------
if [ -n "${VENV:-}" ]; then
    VENV_DIR="${VENV}"
elif [ -f /venv/main/bin/activate ]; then
    VENV_DIR="/venv/main"
elif [ -n "${VIRTUAL_ENV:-}" ] && [[ "${VIRTUAL_ENV}" != /home/ubuntu/* ]]; then
    VENV_DIR="${VIRTUAL_ENV}"
elif [ -w /workspace ]; then
    VENV_DIR="/workspace/levar-venv"
else
    echo "[setup-ca-diff] No server venv found. Set VENV=/path/to/venv (do not use /home/ubuntu)." >&2
    exit 1
fi

if [ "${VENV_DIR}" != "none" ]; then
    if [ ! -f "${VENV_DIR}/bin/activate" ]; then
        if [ "${VENV_DIR}" = "/workspace/levar-venv" ]; then
            log "creating dedicated venv ${VENV_DIR}"
            python3 -m venv "${VENV_DIR}"
        else
            echo "[setup-ca-diff] VENV=${VENV_DIR} has no bin/activate" >&2
            exit 1
        fi
    fi
    case $- in *u*) _u=1; set +u ;; *) _u=0 ;; esac
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
    [ "${_u}" = "1" ] && set -u
fi

PY3="$(command -v python3)"
log "using python: ${PY3} ($(python3 --version 2>&1))"
if [[ "${PY3}" == /home/ubuntu/* ]]; then
    echo "[setup-ca-diff] Refusing to use/install into Ubuntu/home Python ${PY3}." >&2
    echo "                 Set VENV=/venv/main (or /workspace/levar-venv) and retry." >&2
    exit 1
fi

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
if [ -z "${HF_HOME:-}" ] && [ -d /workspace ]; then
    export HF_HOME=/workspace/.hf_home
fi
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
DATA_ROOT="${DATA_ROOT:-data/CPAM/datasets/final_dataset_IMBA}"
export VENV="${VENV_DIR}" WEIGHTS_DIR DATA_ROOT

# ---- packages --------------------------------------------------------------------------------------
if step env; then
    log "installing minimal packages for mask-only CA-diff experiment"
    python3 -m pip install -q --upgrade pip

    if ! python3 -c "import torch, torchvision, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        log "installing CUDA torch 2.5.1 + torchvision 0.20.1"
        python3 -m pip install -q torch==2.5.1 torchvision==0.20.1 \
            --index-url https://download.pytorch.org/whl/cu124
    else
        log "torch + torchvision with CUDA already present"
    fi

    python3 -m pip install -q \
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
fi

# ---- model weights (Infinity-2B + VAE + flan-t5-xl only) ------------------------------------------
weights_ready() {
    [ -f "${WEIGHTS_DIR}/infinity_2b_reg.pth" ] \
        && ls "${WEIGHTS_DIR}"/infinity_vae_d32*reg*.pth >/dev/null 2>&1 \
        && { ls "${WEIGHTS_DIR}"/flan-t5-xl/*.safetensors >/dev/null 2>&1 \
             || ls "${WEIGHTS_DIR}"/flan-t5-xl/*.bin >/dev/null 2>&1; }
}

if step weights; then
    if weights_ready; then
        log "Infinity-2B + VAE + flan-t5-xl already present in ${WEIGHTS_DIR}"
    else
        log "downloading Infinity-2B + VAE + flan-t5-xl into ${WEIGHTS_DIR}"
        bash scripts/download_weights.sh 2b "${WEIGHTS_DIR}"
    fi
fi

# ---- checks ----------------------------------------------------------------------------------------
if step check; then
    log "checking imports and GPU"
    python3 - <<'PY'
import sys
import numpy, PIL, pytz, tqdm, yaml, cv2, pandas, imageio, einops, safetensors, sentencepiece
import torch, torchvision, transformers, timm
assert torch.cuda.is_available(), "CUDA GPU is not visible to torch"
print(f"[setup-ca-diff] torch={torch.__version__} cuda={torch.version.cuda} "
      f"transformers={transformers.__version__} timm={timm.__version__}")
PY

    if ! weights_ready; then
        echo "[setup-ca-diff] missing required weights in ${WEIGHTS_DIR}:" >&2
        echo "  need infinity_2b_reg.pth, infinity_vae_d32*reg*.pth, flan-t5-xl/" >&2
        echo "  fix: STEPS=weights bash scripts/setup_ca_diff_mask.sh" >&2
        exit 1
    fi
    log "weights OK in ${WEIGHTS_DIR}"

    if [ ! -f "${DATA_ROOT}/data.json" ] || [ ! -d "${DATA_ROOT}/images" ] || [ ! -d "${DATA_ROOT}/masks" ]; then
        echo "[setup-ca-diff] dataset not found at ${DATA_ROOT}" >&2
        echo "  copy from local machine:" >&2
        echo "  rsync -avz -e 'ssh -p <PORT>' data/CPAM/datasets/final_dataset_IMBA/ root@<HOST>:${ROOT}/data/CPAM/datasets/final_dataset_IMBA/" >&2
        exit 1
    fi
    python3 - <<PY
import json
n = len(json.load(open("${DATA_ROOT}/data.json")))
print(f"[setup-ca-diff] dataset OK: ${DATA_ROOT} ({n} records)")
PY

    PROMPTS_CSV="docs/source_target_prompts_imba42.csv"
    if [ ! -f "${PROMPTS_CSV}" ]; then
        echo "[setup-ca-diff] missing prompt CSV: ${PROMPTS_CSV}" >&2
        exit 1
    fi
    python3 - <<PY
import csv
rows = list(csv.DictReader(open("${PROMPTS_CSV}")))
assert len(rows) == 42, f"expected 42 prompt rows, found {len(rows)}"
print(f"[setup-ca-diff] prompts OK: ${PROMPTS_CSV} ({len(rows)} cases)")
PY

    python3 tools/test_aredit_repro.py
    log "all checks passed"
fi

# ---- optional run ----------------------------------------------------------------------------------
OUT_DIR="${OUT_DIR:-outputs/ca_diff_mask_all42}"
LIMIT="${LIMIT:--1}"
SAMPLE_MIX="${SAMPLE_MIX:-}"

if [ "${RUN}" = "1" ]; then
    log "running mask-only CA-diff experiment -> ${OUT_DIR}"
    VENV="${VENV_DIR}" WEIGHTS_DIR="${WEIGHTS_DIR}" DATA_ROOT="${DATA_ROOT}" \
    PIPELINE=ca_diff_mask \
    SOURCE_PROMPT_FILE=docs/source_target_prompts_imba42.csv \
    LIMIT="${LIMIT}" SAMPLE_MIX="${SAMPLE_MIX}" \
    OUT_DIR="${OUT_DIR}" \
    bash scripts/aredit_repro.sh
else
    log "setup complete. Run the experiment with:"
    echo
    echo "VENV=${VENV_DIR} WEIGHTS_DIR=${WEIGHTS_DIR} DATA_ROOT=${DATA_ROOT} \\"
    echo "PIPELINE=ca_diff_mask SOURCE_PROMPT_FILE=docs/source_target_prompts_imba42.csv \\"
    echo "LIMIT=${LIMIT} SAMPLE_MIX='${SAMPLE_MIX}' OUT_DIR=${OUT_DIR} \\"
    echo "bash scripts/aredit_repro.sh"
    echo
    echo "Or re-run this script with --run."
fi
