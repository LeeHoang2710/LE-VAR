#!/usr/bin/env bash
# Quantitative PIE-Bench evaluation for SPACE-VAR outputs.
#
# Install packages once in the server venv (NOT /home/ubuntu):
#   python3 -m pip install torchmetrics lpips scikit-image
#
# Usage:
#   OUT_DIR=outputs/space_var_all bash scripts/eval_pie_space_var.sh
#   OUT_DIR=outputs/space_var_ret20 RESULT_DIR=outputs/space_var_ret20/eval bash scripts/eval_pie_space_var.sh
#   SKIP_STRUCTURE_DISTANCE=1 ... bash scripts/eval_pie_space_var.sh
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR="${VENV:-/venv/main}"
if [ -f "${VENV_DIR}/bin/activate" ]; then
  # shellcheck disable=SC1090
  source "${VENV_DIR}/bin/activate"
fi
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

PYTHON="${PYTHON:-python3}"
OUT_DIR="${OUT_DIR:-outputs/space_var_all}"
PIE_ROOT="${PIE_ROOT:-data/PIE_Bench}"
RESULT_DIR="${RESULT_DIR:-${OUT_DIR}/eval}"
METRICS="${METRICS:-structure_distance psnr_unedit_part lpips_unedit_part mse_unedit_part ssim_unedit_part clip_similarity_source_image clip_similarity_target_image clip_similarity_target_image_edit_part}"

ARGS=(
  --out_dir "${OUT_DIR}"
  --pie_root "${PIE_ROOT}"
  --result_dir "${RESULT_DIR}"
  --device "${EVAL_DEVICE:-cuda}"
  --metrics ${METRICS}
)
if [ "${SKIP_STRUCTURE_DISTANCE:-0}" = "1" ]; then
  ARGS+=(--skip_structure_distance)
fi
if [ -n "${LIMIT:-}" ]; then ARGS+=(--limit "${LIMIT}"); fi
if [ -n "${START:-}" ]; then ARGS+=(--start "${START}"); fi
if [ -n "${IDS:-}" ]; then ARGS+=(--ids "${IDS}"); fi

"${PYTHON}" tools/eval_pie_bench.py "${ARGS[@]}"
