#!/usr/bin/env bash
# Every quantitative metric for IMBA run folders (NNN_name/edited.png, source.png, optional recon.png).
#   model-free:  RMSE, PSNR, SSIM, MSE on the background
#   with models: CLIP score, LPIPS, DreamSim, DINO structure distance (about 4 GB of weights, downloaded on first use)
# Meant for a rented GPU machine:
#   INSTALL=1 bash scripts/eval_imba_all_metrics.sh eval/ours eval/chatgpt
# Without any model or download:
#   PIXELS_ONLY=1 bash scripts/eval_imba_all_metrics.sh eval/ours eval/chatgpt
set -euo pipefail
cd "$(dirname "$0")/.."
VENV_DIR="${VENV:-/venv/main}"
if [ -f "${VENV_DIR}/bin/activate" ]; then source "${VENV_DIR}/bin/activate"; fi
PYTHON="${PYTHON:-python3}"
OUT="${OUT:-outputs/imba_metrics}"
if [ "$#" -lt 1 ]; then echo "usage: $0 RUN_DIR [RUN_DIR ...]" >&2; exit 2; fi
if [ -n "${INSTALL:-}" ] && [ -z "${PIXELS_ONLY:-}" ]; then "${PYTHON}" -m pip install lpips dreamsim transformers torchvision; fi
mkdir -p "${OUT}"
PYTHONPATH="${PWD}:${PYTHONPATH:-}" "${PYTHON}" tools/eval_imba_cpam.py "$@" \
  --data "${DATA_JSON:-data/IMBA/final_dataset_IMBA/data.json}" --out "${OUT}/metrics.csv" \
  $([ -n "${PIXELS_ONLY:-}" ] && echo --pixels_only || echo "--structure --clip_b16") | tee "${OUT}/metrics.txt"
