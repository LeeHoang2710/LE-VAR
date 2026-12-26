#!/usr/bin/env bash
# Evaluate AREdit IMBA outputs with CPAM Table-II style metrics:
# CLIP (whole image vs target prompt), LPIPS/DS/RMSE on preserved background.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV_DIR="${VENV:-/venv/main}"
if [ -f "${VENV_DIR}/bin/activate" ]; then source "${VENV_DIR}/bin/activate"; fi
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python3}"
OUT_DIR="${OUT_DIR:-outputs/imba_aredit_all}"
DATA_JSON="${DATA_JSON:-data/IMBA/final_dataset_IMBA/data.json}"
NO_RECON="${NO_RECON:-}"
SKIP_LPIPS="${SKIP_LPIPS:-}"
SKIP_DREAMSIM="${SKIP_DREAMSIM:-}"
"${PYTHON}" tools/eval_imba_cpam.py "${OUT_DIR}" \
  --data "${DATA_JSON}" \
  --out "${OUT_DIR}/cpam_metrics.csv" \
  ${NO_RECON:+--no_recon} ${SKIP_LPIPS:+--skip_lpips} ${SKIP_DREAMSIM:+--skip_dreamsim}

"${PYTHON}" tools/make_imba_cpam_report.py \
  --csv "${OUT_DIR}/cpam_metrics.csv" \
  --out "${OUT_DIR}/CPAM_COMPARISON.md" \
  --method-name "${METHOD_NAME:-AREdit (Infinity-2B)}"
