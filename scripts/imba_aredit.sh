#!/usr/bin/env bash
# AREdit on IMBA with the newly manually labeled source prompts (Infinity-2B/8B).
# Source prompt is REQUIRED: reads data/IMBA/source_prompts.json by IMBA record idx.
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
  echo "MODEL must be 2b or 8b" >&2; exit 1
fi

if [ "${REQUIRE_ENV:-1}" = "1" ]; then
  if [ -z "${VAE_PATH}" ] || [ ! -e "${VAE_PATH}" ]; then echo "VAE not found: ${VAE_PATH}" >&2; exit 1; fi
  if [ ! -e "${MODEL_PATH}" ]; then echo "Infinity model not found: ${MODEL_PATH}" >&2; exit 1; fi
  if [ ! -d "${WEIGHTS_DIR}/flan-t5-xl" ]; then echo "text encoder not found: ${WEIGHTS_DIR}/flan-t5-xl" >&2; exit 1; fi
fi

DATA_ROOT="${DATA_ROOT:-data/IMBA/final_dataset_IMBA}"
if [ ! -f "${DATA_ROOT}/data.json" ]; then
  for cand in datasets/final_dataset_IMBA \
              /workspace/LE-VAR/datasets/final_dataset_IMBA \
              /workspace/LE-VAR/data/CPAM/datasets/final_dataset_IMBA \
              /home/ubuntu/Hoang/Research/LE-VAR/datasets/final_dataset_IMBA; do
    if [ -f "${cand}/data.json" ]; then DATA_ROOT="${cand}"; break; fi
  done
fi
SOURCE_PROMPT_FILE="${SOURCE_PROMPT_FILE:-data/IMBA/source_prompts.json}"
OUT_DIR="${OUT_DIR:-outputs/imba_aredit}"

LIMIT="${LIMIT:--1}"

RETAIN_FILTER="${RETAIN_FILTER:-all}"
OBJECT_FILTER="${OBJECT_FILTER:-all}"

"${PYTHON}" tools/run_imba_aredit.py \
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
  --data_root "${DATA_ROOT}" \
  --source_prompt_file "${SOURCE_PROMPT_FILE}" \
  --out_dir "${OUT_DIR}" \
  --start "${START:-0}" \
  --limit "${LIMIT}" \
  --ids "${IDS:-}" \
  --retain_filter "${RETAIN_FILTER}" \
  --object_filter "${OBJECT_FILTER}" \
  --overwrite "${OVERWRITE:-0}" \
  --save_adaptive_masks "${SAVE_ADAPTIVE_MASKS:-1}" \
  --retain_gamma "${RETAIN_GAMMA:-3}" \
  --free_gamma "${FREE_GAMMA:-0}" \
  --tau_drop "${TAU_DROP:-0.2}" \
  --mask_mode "${MASK_MODE:-given}" \
  --mask_bound "${MASK_BOUND:-0.3}" \
  --attention_control "${ATTENTION_CONTROL:-0}" \
  --attention_control_max_res "${ATTENTION_MAX_RES:-16}" \
  --top_k "${TOP_K:-900}" \
  --top_p "${TOP_P:-0.97}" \
  --sheet_cols "${SHEET_COLS:-2}" \
  --sheet_cell_width "${SHEET_CELL_WIDTH:-900}" \
  --sheet_max_cases "${SHEET_MAX_CASES:-40}"
