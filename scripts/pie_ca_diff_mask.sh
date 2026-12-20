#!/usr/bin/env bash
# Cross-Attention-Driven Masking experiment on Infinity for all 700 PIE-Bench cases.
# q=0.90, layers 3..15 (inclusive, 0-based blocks), difference restricted to the
# given PIE-Bench edit mask. Each case outputs exactly:
#   <OUT_DIR>/<case_id>/attention_diff.png
#   <OUT_DIR>/<case_id>/src_with_mask.png
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f "${VENV:-/venv/main}/bin/activate" ]; then
  # shellcheck disable=SC1090
  source "${VENV:-/venv/main}/bin/activate"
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

"${PYTHON}" "${SCRIPT:-tools/run_pie_ca_diff_mask.py}" \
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
  --out_dir "${OUT_DIR:-outputs/pie_ca_diff_mask}" \
  --start "${START:-0}" \
  --limit "${LIMIT:--1}" \
  --ids "${IDS:-}" \
  --overwrite "${OVERWRITE:-0}" \
  --scale "${CA_DIFF_SCALE:-${CA_DIFF_SCALES:-13}}" \
  --layer_start "${CA_DIFF_LAYER_START:-3}" \
  --layer_end "${CA_DIFF_LAYER_END:-15}" \
  --quantile "${CA_DIFF_QUANTILE:-0.90}" \
  --smooth "${CA_DIFF_SMOOTH:-1.5}" \
  --signal "${CA_DIFF_SIGNAL:-ca}" \
  --fuse_weight "${CA_DIFF_FUSE_W:-0.5}" \
  --multiscale "${CA_DIFF_MULTISCALE:-1}" \
  --coarse_scales "${CA_DIFF_COARSE_SCALES:-4,5,6}" \
  --coarse_weight "${CA_DIFF_COARSE_W:-0.6}" \
  --token_mode "${CA_DIFF_TOKEN_MODE:-all}"
