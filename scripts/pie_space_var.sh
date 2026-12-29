#!/usr/bin/env bash
# SPACE-VAR editing on PIE-Bench with Infinity-2B/8B.
#
# Simple unified SPACE-VAR schedule (same for retain_object true and false):
#   gate_mode=shift (new default):
#     scales 1-7: Q_edit = A + M*s*(Q_target_cfg - A), s = |Q_target_cfg - r_src|
#                 (no contrast e=|Q_t-Q_s|, no row C)
#   gate_mode=contrast (previous best-result version):
#     scales 1-7: Q_edit = A + M*0.5*gate*(Q_target_cfg - A),
#                 gate = min(1, |Q_t-Q_s|/0.05)
#   scales 8-13: target-prompt CFG refinement
#   all scales: residual gate writes source outside the editable support
#   dynamic target support (USE_DYNAMIC_MASK=1):
#     - source mask is always editable core; new object may expand outside it
#     - target growth halo: source mask dilated by DYN_DILATE px is target-editable
#     - token demand u=mean_b|Q_cfg-r_src| expands support further where u > DYN_TAU
#     - outside source mask, target CFG writes directly (no source anchor)
#     - expanded support is accumulated across edit scales and used as residual mask
#   CGMA: CPAM/MasaCtrl source-attention mixing: Gamma = lambda*(1-M_eff)
#         (source attention outside mask, target attention inside; all cases)
#         unchanged simple version; demand-gated CGMA and mask halo not enabled.
# After each run a compare_sheet.png contact sheet of the selected cases is written.
#
# Batching: BATCH_SIZE=4 runs 4 cases per forward (default 1 = sequential).
# GPU memory scales roughly linearly with BATCH_SIZE; if OOM, use 2 or 1.
#
# Examples:
#   CASES=5   ITER=1 bash scripts/pie_space_var.sh
#   CASES=20  RET=1 bash scripts/pie_space_var.sh
#   CASES=all OUT_DIR=outputs/pie_space_var_all BATCH_SIZE=4 bash scripts/pie_space_var.sh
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
  --batch_size "${BATCH_SIZE:-1}" \
  --retain_filter "${RET_VAL}" \
  --source_rho "${SOURCE_RHO:-0.80}" \
  --gate_mode "${GATE_MODE:-shift}" \
  --edit_strength "${EDIT_STRENGTH:-0.5}" \
  --contrast_gate "${CONTRAST_GATE:-0.05}" \
  --use_soft_edit "${USE_SOFT_EDIT:-1}" \
  --use_residual_gate "${USE_RESIDUAL_GATE:-1}" \
  --full_cells "${FULL_CELLS:-0}" \
  --closed_loop "${CLOSED_LOOP:-0}" \
  --source_scales "${SOURCE_SCALES:-0}" \
  --pixel_gate "${PIXEL_GATE:-0}" \
  --use_dynamic_mask "${USE_DYNAMIC_MASK:-1}" \
  --dyn_start "${DYN_START:-3}" \
  --dyn_tau "${DYN_TAU:-0.50}" \
  --dyn_dilate "${DYN_DILATE:-16}" \
  --gate_dilate "${GATE_DILATE:-0}" \
  --gate_blur "${GATE_BLUR:-0}" \
  --use_cgma "${USE_CGMA:-1}" \
  --cgma_lambda "${CGMA_LAMBDA:-0.25}" \
  --top_k "${TOP_K:-900}" \
  --top_p "${TOP_P:-0.97}" \
  --sheet_cols "${SHEET_COLS:-2}" \
  --sheet_cell_width "${SHEET_CELL_WIDTH:-900}" \
  --sheet_max_cases "${SHEET_MAX_CASES:-40}"
