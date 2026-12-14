#!/usr/bin/env bash
# One-shot run on a vast.ai GPU instance: set up the environment, download weights, run the editor on the CPAM
# dataset, and pack the outputs (edited images + predicted masks + per-scale maps) into one tarball.
#
# ---- On your machine (once per instance; <PORT> and <HOST> from the vast.ai "Connect" dialog) ----------------------
#   rsync -avz -e "ssh -p <PORT>" --exclude weights --exclude outputs --exclude .git \
#         ./ root@<HOST>:/workspace/LE-VAR/
#   (data/ is git-ignored, so rsync is also how the CPAM dataset gets there: data/CPAM/datasets/final_dataset_IMBA)
#
# ---- On the instance --------------------------------------------------------------------------------------------
#   cd /workspace/LE-VAR
#   tmux new -s edit                                  # keeps running if SSH drops
#   bash scripts/vast_run.sh                          # setup + weights + all records (fixed + refine)
#   LIMIT=5 bash scripts/vast_run.sh                  # quick check on 5 records
#   NAMES=dog2_standing VARIANTS=refine bash scripts/vast_run.sh
#   SETUP=0 DOWNLOAD=0 RUN_NAME=sweep_a REFINE_BOUND=0.2 bash scripts/vast_run.sh   # later runs: skip setup
#   Any variable of scripts/edit_cpam.sh (CFG, BLEND_START_SCALE, SRC_BIAS, REFINE_*, RETAIN_*, ...) can be set the same way.
#
# ---- Back on your machine ---------------------------------------------------------------------------------------
#   scp -P <PORT> root@<HOST>:/workspace/LE-VAR/outputs/<RUN_NAME>.tar.gz .
#
# Outputs: outputs/<RUN_NAME>/<idx>_<stem>/
#     source.png recon.png mask_input.png
#     <variant>_edited.png  <variant>_mask_pred.png  <variant>_grid.png  <variant>_maps.png  <variant>_maps.npz
#   outputs/<RUN_NAME>/results.jsonl, args.json, run.log;   outputs/<RUN_NAME>.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-2b}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
METHOD="${METHOD:-c2f}"
RUN_NAME="${RUN_NAME:-${METHOD}_${MODEL}_$(date +%Y%m%d_%H%M%S)}"
DATA_ROOT="${DATA_ROOT:-data/CPAM/datasets/final_dataset_IMBA}"
SETUP="${SETUP:-1}"
DOWNLOAD="${DOWNLOAD:-1}"
PACK="${PACK:-1}"

log() { echo -e "\n[vast_run] $*"; }

# ---------------------------------------------------------------------------------------------------------------------
# 0) checks
# ---------------------------------------------------------------------------------------------------------------------
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || {
    echo "no GPU visible (nvidia-smi missing)" >&2; exit 1; }
if [ ! -f "${DATA_ROOT}/data.json" ]; then
    echo "dataset not found at ${DATA_ROOT} (data/ is git-ignored). From your machine:" >&2
    echo "  rsync -avz -e 'ssh -p <PORT>' data/CPAM/datasets/ root@<HOST>:$(pwd)/data/CPAM/datasets/" >&2
    exit 1
fi

# ---------------------------------------------------------------------------------------------------------------------
# 1) environment
# ---------------------------------------------------------------------------------------------------------------------
if [ "${SETUP}" = "1" ]; then
    log "python: $(python3 --version)"
    python3 -m pip install -q --upgrade pip
    if ! python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        log "installing torch 2.5.1 (cu124)"
        python3 -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    fi
    log "torch: $(python3 -c 'import torch; print(torch.__version__, torch.version.cuda)')"
    python3 -m pip install -q transformers huggingface_hub hf_transfer sentencepiece protobuf \
        timm==0.9.6 einops opencv-python-headless easydict typed-argument-parser omegaconf pyyaml pandas pillow
    # flash-attn: only a prebuilt wheel matching torch / CUDA / python / C++ ABI (compiling from source fails on
    # recent torch). Without one, the code falls back to PyTorch SDPA (infinity/models/basic.py): same maths, slower.
    # FLASH_COMPILE=1 forces a source build anyway.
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
                log "no matching flash-attn wheel: continuing with the PyTorch SDPA fallback"
            fi
        fi
    fi
    python3 -c "import torch, transformers; print('[vast_run] torch', torch.__version__, '| transformers', transformers.__version__)"
    python3 -c "import flash_attn; print('[vast_run] flash_attn', flash_attn.__version__)" 2>/dev/null \
        || echo "[vast_run] flash_attn: not installed (SDPA fallback)"
fi

# ---------------------------------------------------------------------------------------------------------------------
# 2) weights
# ---------------------------------------------------------------------------------------------------------------------
if [ "${DOWNLOAD}" = "1" ]; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    need=0
    if [ "${MODEL}" = "2b" ]; then
        [ -f "${WEIGHTS_DIR}/infinity_2b_reg.pth" ] || need=1
        ls "${WEIGHTS_DIR}"/infinity_vae_d32*reg*.pth >/dev/null 2>&1 || need=1
    else
        [ -d "${WEIGHTS_DIR}/infinity_8b_weights" ] || need=1
        [ -f "${WEIGHTS_DIR}/infinity_vae_d56_f8_14_patchify.pth" ] || need=1
    fi
    ls "${WEIGHTS_DIR}"/flan-t5-xl/*.safetensors >/dev/null 2>&1 || ls "${WEIGHTS_DIR}"/flan-t5-xl/*.bin >/dev/null 2>&1 || need=1
    if [ "${need}" = "1" ]; then
        log "downloading weights (${MODEL}) to ${WEIGHTS_DIR}"
        bash scripts/download_weights.sh "${MODEL}" "${WEIGHTS_DIR}"
    else
        log "weights present in ${WEIGHTS_DIR}"
    fi
fi

# ---------------------------------------------------------------------------------------------------------------------
# 3) run
# ---------------------------------------------------------------------------------------------------------------------
OUT_DIR="outputs/${RUN_NAME}"
mkdir -p "${OUT_DIR}"
log "running ${METHOD} (${MODEL}) -> ${OUT_DIR}"
set +e
MODEL="${MODEL}" WEIGHTS_DIR="${WEIGHTS_DIR}" METHOD="${METHOD}" DATA_ROOT="${DATA_ROOT}" OUT_DIR="${OUT_DIR}" \
    bash scripts/edit_cpam.sh 2>&1 | tee "${OUT_DIR}/run.log"
status=${PIPESTATUS[0]}
set -e

n_ok=$(grep -c '"variant"' "${OUT_DIR}/results.jsonl" 2>/dev/null || true)
n_fail=$(grep -c 'FAILED record' "${OUT_DIR}/run.log" 2>/dev/null || true)
log "finished with status ${status}: ${n_ok:-0} outputs, ${n_fail:-0} failed records (see ${OUT_DIR}/run.log)"

# ---------------------------------------------------------------------------------------------------------------------
# 4) pack
# ---------------------------------------------------------------------------------------------------------------------
if [ "${PACK}" = "1" ]; then
    tar -czf "outputs/${RUN_NAME}.tar.gz" -C outputs "${RUN_NAME}"
    log "packed: $(pwd)/outputs/${RUN_NAME}.tar.gz ($(du -h "outputs/${RUN_NAME}.tar.gz" | cut -f1))"
    echo "  scp -P <PORT> root@<HOST>:$(pwd)/outputs/${RUN_NAME}.tar.gz ."
fi
exit "${status}"
