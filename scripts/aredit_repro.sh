#!/usr/bin/env bash
# AREdit reproduction adapted to our inputs: source image + source mask + target prompt.
# Implements AREdit pipeline: source cache pass, gamma source-scale reuse, per-bit probability-drop
# mask, bit reassembly, optional attention control.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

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
    require_env "${MODEL}"
    if [ -z "${VAE_PATH}" ] || [ ! -e "${VAE_PATH}" ]; then echo "VAE not found (${VAE_PATH}): bash scripts/setup.sh" >&2; exit 1; fi
    if [ ! -e "${MODEL_PATH}" ]; then echo "model not found (${MODEL_PATH}): bash scripts/setup.sh" >&2; exit 1; fi
fi

export RETAIN_FILTER="${RETAIN_FILTER-true}"
export OBJECT_FILTER="${OBJECT_FILTER-foreground}"
export SAMPLE_MIX="${SAMPLE_MIX-dog:2,cat:2,other:1}"
export LIMIT="${LIMIT-5}"
export GAMMA="${GAMMA:-3}"
export AREDIT_TAU="${AREDIT_TAU:-0.2}"
export AREDIT_MASK_MODE="${AREDIT_MASK_MODE:-bound}"
export AREDIT_MASK_BOUND="${AREDIT_MASK_BOUND:-0.3}"
export ATTENTION_CONTROL="${ATTENTION_CONTROL:-0}"
export ATTENTION_MAX_RES="${ATTENTION_MAX_RES:-16}"
export SOURCE_PROMPT="${SOURCE_PROMPT:-}"
export SOURCE_PROMPT_FILE="${SOURCE_PROMPT_FILE:-}"
export SOURCE_PROMPT_MODE="${SOURCE_PROMPT_MODE:-null}"
export MASK_DILATE="${MASK_DILATE:-0}"
export TOP_K="${TOP_K:-900}"
export TOP_P="${TOP_P:-0.97}"

python3 "${SCRIPT:-tools/run_aredit.py}" \
    --pn 1M \
    --model_type ${MODEL_TYPE} \
    --model_path "${MODEL_PATH}" \
    --checkpoint_type ${CHECKPOINT_TYPE} \
    --vae_type ${VAE_TYPE} \
    --vae_path "${VAE_PATH}" \
    --apply_spatial_patchify ${APPLY_SPATIAL_PATCHIFY} \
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
    --data_root "${DATA_ROOT:-data/CPAM/datasets/final_dataset_IMBA}" \
    --out_dir "${OUT_DIR:-outputs/aredit_repro}" \
    --start "${START:-0}" \
    --limit "${LIMIT}" \
    --per_image "${PER_IMAGE:-0}" \
    --names "${NAMES:-}" \
    --retain_filter "${RETAIN_FILTER}" \
    --object_filter "${OBJECT_FILTER}" \
    --sample_mix "${SAMPLE_MIX}" \
    --aredit_gamma "${GAMMA}" \
    --aredit_tau_drop "${AREDIT_TAU}" \
    --aredit_mask_mode "${AREDIT_MASK_MODE}" \
    --aredit_mask_bound "${AREDIT_MASK_BOUND}" \
    --attention_control "${ATTENTION_CONTROL}" \
    --attention_control_max_res "${ATTENTION_MAX_RES}" \
    --source_prompt "${SOURCE_PROMPT}" \
    --source_prompt_file "${SOURCE_PROMPT_FILE}" \
    --source_prompt_mode "${SOURCE_PROMPT_MODE}" \
    --mask_dilate "${MASK_DILATE}" \
    --top_k "${TOP_K}" \
    --top_p "${TOP_P}" \
    --trajectory "${TRAJECTORY:-1}" \
    --overwrite "${OVERWRITE:-0}" \
    "$@"
