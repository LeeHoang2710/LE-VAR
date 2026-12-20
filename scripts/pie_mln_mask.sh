#!/usr/bin/env bash
# MLN-style cross-attention mask analysis on Infinity for PIE-Bench.
#
# Two scale options:
#   SCALE_MODE=last_scale    official MLN reference code: final-scale attention on fixed source prefix
#   SCALE_MODE=from_scale7   fix scales 1-6 from source; regenerate scales 7..last per prompt;
#                            compare final-scale attention from the two regenerated prefixes
#
# Shared:
#   layers 3..15 inclusive (0-based blocks)
#   q = 0.90, threshold inside the given PIE-Bench edit mask
#   output per case: <OUT_DIR>/<case_id>/{attention_diff.png,src_with_mask.png}
#
# Examples:
#   CASES=5  SCALE_MODE=last_scale  OUT_DIR=outputs/pie_mln_last_5  bash scripts/pie_mln_mask.sh
#   CASES=20 SCALE_MODE=from_scale7 OUT_DIR=outputs/pie_mln_from7_20 bash scripts/pie_mln_mask.sh
#   CASES=all SCALE_MODE=last_scale OUT_DIR=outputs/pie_mln_last_all bash scripts/pie_mln_mask.sh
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
SCALE_MODE="${SCALE_MODE:-${SCALE:-last_scale}}"
if [ "${SCALE_MODE}" != "last_scale" ] && [ "${SCALE_MODE}" != "from_scale7" ]; then
  echo "SCALE_MODE must be last_scale or from_scale7 (got ${SCALE_MODE})" >&2
  exit 1
fi

"${PYTHON}" "${SCRIPT:-tools/run_pie_mln_mask.py}" \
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
  --out_dir "${OUT_DIR:-outputs/pie_mln_mask}" \
  --start "${START:-0}" \
  --limit "${LIMIT_VAL}" \
  --ids "${IDS:-}" \
  --overwrite "${OVERWRITE:-0}" \
  --scale_mode "${SCALE_MODE}" \
  --regen_start "${REGEN_START:-7}" \
  --layer_start "${LAYER_START:-3}" \
  --layer_end "${LAYER_END:-15}" \
  --quantile "${MLN_Q:-0.90}" \
  --regen_tau "${REGEN_TAU:-0.5}" \
  --regen_top_k "${REGEN_TOP_K:-900}" \
  --regen_top_p "${REGEN_TOP_P:-0.97}" \
  --regen_seed "${REGEN_SEED:-0}"
