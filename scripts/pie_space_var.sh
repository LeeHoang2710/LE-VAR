#!/usr/bin/env bash
# SPACE-VAR editing on PIE-Bench with Infinity-2B/8B.
#
# Fixed scale schedule (1-based):
#   ANCHOR_END (default 0): no source copy -> edit starts at scale 1
#   scales ANCHOR_END+1..EDIT_END (default 1..7): CGMA + soft differential edit
#   scales EDIT_END+1..13 (default 8..13): target-prompt CFG refinement
# All scales pass through the given-mask residual gate outside the edit region.
# After each run a compare_sheet.png contact sheet of the selected cases is written.
#
# Examples:
#   CASES=5   ITER=1 bash scripts/pie_space_var.sh
#   CASES=20  RET=1 bash scripts/pie_space_var.sh
#   CASES=all OUT_DIR=outputs/pie_space_var_all bash scripts/pie_space_var.sh
set -euo pipefail
cd "$(dirname "$0")/.."

VENV_DIR="${VENV:-/venv/main}"
if [ -f "${VENV_DIR}/bin/activate" ]; then
  # shellcheck disable=SC1090
  source "${VENV_DIR}/bin/activate"
fi
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-2b}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"

if [ "${MODEL}" = "2b" ]; then
  MODEL_TYPE=infinity_2b
  MODEL_PATH="${MODEL_PATH:-${WEIGHTS_DIR}/infinity_2b_reg.pth}"
  CHECKPOINT_TYPE=torch
  VAE_TYPE=32
  VAE_PATH="${VAE_PATH:-$(ls ${WEIGHTS_DIR}/infinity_vae_d32*reg*.pth 2>/dev/null | head -n 1)}"
  APPLY_SPATIAL_PATCHIFY=0
  CFG="${CFG:-4}"
  TAU="${TAU:-0.5}"
elif [ "${MODEL}" = "8b" ]; then
  MODEL_TYPE=infinity_8b
  MODEL_PATH="${MODEL_PATH:-${WEIGHTS_DIR}/infinity_8b_weights}"
  CHECKPOINT_TYPE=torch_shard
  VAE_TYPE=14
  VAE_PATH="${VAE_PATH:-${WEIGHTS_DIR}/infinity_vae_d56_f8_14_patchify.pth}"
  APPLY_SPATIAL_PATCHIFY=1
  CFG="${CFG:-3}"
  TAU="${TAU:-1.0}"
else
  echo "MODEL must be 2b or 8b" >&2
  exit 1
fi

if [ "${REQUIRE_ENV:-1}" = "1" ]; then
  if [ -z "${VAE_PATH}" ] || [ ! -e "${VAE_PATH}" ]; then
    echo "VAE not found: ${VAE_PATH}" >&2
    exit 1
  fi
  if [ ! -e "${MODEL_PATH}" ]; then
    echo "Infinity model not found: ${MODEL_PATH}" >&2
    exit 1
  fi
  if [ ! -d "${WEIGHTS_DIR}/flan-t5-xl" ]; then
    echo "text encoder not found: ${WEIGHTS_DIR}/flan-t5-xl" >&2
    exit 1
  fi
fi

PIE_ROOT="${PIE_ROOT:-data/PIE_Bench}"
if [ ! -f "${PIE_ROOT}/mapping_file.json" ]; then
  echo "PIE-Bench mapping not found: ${PIE_ROOT}/mapping_file.json" >&2
  exit 1
fi

CASES="${CASES:-all}"
if [ -n "${LIMIT:-}" ]; then
  LIMIT_VAL="${LIMIT}"
elif [ "${CASES}" = "all" ]; then
  LIMIT_VAL=-1
else
  LIMIT_VAL="${CASES}"
fi

case "${RET:-all}" in
  all|true|false) RET_VAL="${RET:-all}" ;;
  *) echo "RET must be all, true or false" >&2; exit 1 ;;
esac

"${PYTHON}" "${SCRIPT:-tools/run_pie_space_var.py}" \
  --pn 1M \
  --model_type "${MODEL_TYPE}" \
  --model_path "${MODEL_PATH}" \
  --checkpoint_type "${CHECKPOINT_TYPE}" \
  --vae_type "${VAE_TYPE}" \
  --vae_path "${VAE_PATH}" \
  --apply_spatial_patchify "${APPLY_SPATIAL_PATCHIFY}" \
  --text_encoder_ckpt "${WEIGHTS_DIR}/flan-t5-xl" \
  --text_channels 2048 \
  --add_lvl_embeding_only_first_block 1 \
  --use_bit_label 1 \
  --rope2d_each_sa_layer 1 \
  --rope2d_normalized_by_hw 2 \
  --use_scale_schedule_embedding 0 \
  --use_flex_attn 0 \
  --bf16 1 \
  --cfg "${CFG}" \
  --tau "${TAU}" \
  --seed "${SEED:-0}" \
  --pie_root "${PIE_ROOT}" \
  --out_dir "${OUT_DIR:-outputs/pie_space_var}" \
  --start "${START:-0}" \
  --limit "${LIMIT_VAL}" \
  --ids "${IDS:-}" \
  --overwrite "${OVERWRITE:-0}" \
  --retain_filter "${RET_VAL}" \
  --anchor_end "${ANCHOR_END:-0}" \
  --edit_end "${EDIT_END:-7}" \
  --eta_schedule "${ETA_SCHEDULE:-1.0,1.0,1.0,1.0,1.0,1.0,1.0}" \
  --edit_mode "${EDIT_MODE:-target}" \
  --edit_strength "${EDIT_STRENGTH:-0.5}" \
  --contrast_gate "${CONTRAST_GATE:-0.05}" \
  --source_rho "${SOURCE_RHO:-0.80}" \
  --conf_margin "${CONF_MARGIN:-0.0}" \
  --coarse_mask_full "${COARSE_MASK_FULL:-2}" \
  --use_soft_edit "${USE_SOFT_EDIT:-1}" \
  --use_cgma "${USE_CGMA:-1}" \
  --cgma_lambda "${CGMA_LAMBDA:-0.25}" \
  --cgma_start_scale "${CGMA_START_SCALE:-3}" \
  --cgma_layer_start "${CGMA_LAYER_START:-14}" \
  --cgma_layer_end "${CGMA_LAYER_END:--1}" \
  --cgma_rows "${CGMA_ROWS:-e}" \
  --use_retain_flag "${USE_RETAIN_FLAG:-1}" \
  --use_residual_gate "${USE_RESIDUAL_GATE:-1}" \
  --gate_dilate "${GATE_DILATE:-0}" \
  --gate_blur "${GATE_BLUR:-0}" \
  --probe_editability "${PROBE_EDITABILITY:-1}" \
  --top_k "${TOP_K:-900}" \
  --top_p "${TOP_P:-0.97}" \
  --sheet_cols "${SHEET_COLS:-2}" \
  --sheet_cell_width "${SHEET_CELL_WIDTH:-900}" \
  --sheet_max_cases "${SHEET_MAX_CASES:-40}"
