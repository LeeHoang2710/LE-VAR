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
# CA-diff pipeline defaults to the labeled 42-case source prompts when no prompt is given.
if { [ "${PIPELINE:-standard}" = "ca_diff" ] || [ "${PIPELINE:-standard}" = "ca_diff_mask" ]; } \
        && [ -z "${SOURCE_PROMPT_FILE}" ] && [ -z "${SOURCE_PROMPT}" ] \
        && [ "${SOURCE_PROMPT_MODE}" = "null" ] && [ -f "docs/source_target_prompts_imba42.csv" ]; then
    export SOURCE_PROMPT_FILE="docs/source_target_prompts_imba42.csv"
fi
export MASK_DILATE="${MASK_DILATE:-0}"
export TOP_K="${TOP_K:-900}"
export TOP_P="${TOP_P:-0.97}"
# Adaptive retain=true pipeline (source image + mask + target prompt)
export PIPELINE="${PIPELINE:-adaptive}"
export REF_CONDITIONING="${REF_CONDITIONING:-null}"
export REF_MASK_SCALE="${REF_MASK_SCALE:-6}"
export REF_MASK_ALPHA="${REF_MASK_ALPHA:-0.5}"
export REF_MASK_THRESH="${REF_MASK_THRESH:-0.25}"
export REF_MASK_MAX_TOKENS="${REF_MASK_MAX_TOKENS:-128}"
export APPROACH="${APPROACH:-2}"
export APPROACH1_S3_THRESH="${APPROACH1_S3_THRESH:-0.20}"
export APPROACH1_FORCE="${APPROACH1_FORCE:-auto}"
export APPROACH2_S3_BUDGET="${APPROACH2_S3_BUDGET:-0.15}"
export APPROACH2_S4_BUDGET="${APPROACH2_S4_BUDGET:-0.70}"
export APPROACH2_FLIP_TAU="${APPROACH2_FLIP_TAU:-0.05}"
export MASK_SCHEDULE="${MASK_SCHEDULE:-1.0,0.6,0.3}"
export MASK_THRESH_ADD="${MASK_THRESH_ADD:-0.55}"
export MASK_THRESH_KEEP="${MASK_THRESH_KEEP:-0.42}"
export MASK_THRESH_REMOVE="${MASK_THRESH_REMOVE:-0.30}"
export MASK_PERSIST="${MASK_PERSIST:-2}"
export MASK_FREEZE_SCALE="${MASK_FREEZE_SCALE:-6}"
export MASK_SIGNAL_MODE="${MASK_SIGNAL_MODE:-target_conf}"
export MASK_SIGNAL_WEIGHTS="${MASK_SIGNAL_WEIGHTS:-0,1,0}"
export MASK_CA_LAYER_START="${MASK_CA_LAYER_START:-8}"
export MASK_CA_LAYER_END="${MASK_CA_LAYER_END:-24}"
export MASK_CA_MODE="${MASK_CA_MODE:-token}"
export ADAPTIVE_CA_TOKENS="${ADAPTIVE_CA_TOKENS:-action}"
# Cross-attention-difference mask experiment (MLN-style) on Infinity
# Last scale 13, all layers by default (layer_start=0, layer_end=0 = all), threshold quantile q=0.90.
export CA_DIFF_SCALES="${CA_DIFF_SCALES:-13}"
export CA_DIFF_LAYER_START="${CA_DIFF_LAYER_START:-0}"
export CA_DIFF_LAYER_END="${CA_DIFF_LAYER_END:-0}"
export CA_DIFF_QUANTILE="${CA_DIFF_QUANTILE:-0.90}"
export CA_DIFF_SMOOTH="${CA_DIFF_SMOOTH:-1.5}"
export CA_DIFF_SIGNAL="${CA_DIFF_SIGNAL:-fused}"
export CA_DIFF_FUSE_W="${CA_DIFF_FUSE_W:-0.5}"
export CA_DIFF_MULTISCALE="${CA_DIFF_MULTISCALE:-1}"
export CA_DIFF_COARSE_SCALES="${CA_DIFF_COARSE_SCALES:-4,5,6}"
export CA_DIFF_COARSE_W="${CA_DIFF_COARSE_W:-0.6}"
export CA_DIFF_TOKEN_MODE="${CA_DIFF_TOKEN_MODE:-all}"
export CA_DIFF_EDIT_MASK_SCALE="${CA_DIFF_EDIT_MASK_SCALE:-13}"
export CA_DIFF_MASK_COMBINE="${CA_DIFF_MASK_COMBINE:-none}"
export CA_DIFF_DROP_GATE="${CA_DIFF_DROP_GATE:-1}"
export CA_DIFF_DROP_MODE="${CA_DIFF_DROP_MODE:-auto}"
export CA_DIFF_DROP_QUANTILE="${CA_DIFF_DROP_QUANTILE:-0.8}"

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
    --edit_pipeline "${PIPELINE}" \
    --ref_conditioning "${REF_CONDITIONING}" \
    --ref_mask_scale "${REF_MASK_SCALE}" \
    --ref_mask_alpha "${REF_MASK_ALPHA}" \
    --ref_mask_thresh "${REF_MASK_THRESH}" \
    --ref_mask_max_tokens "${REF_MASK_MAX_TOKENS}" \
    --approach "${APPROACH}" \
    --approach1_s3_thresh "${APPROACH1_S3_THRESH}" \
    --approach1_force "${APPROACH1_FORCE}" \
    --approach2_s3_budget "${APPROACH2_S3_BUDGET}" \
    --approach2_s4_budget "${APPROACH2_S4_BUDGET}" \
    --approach2_flip_tau "${APPROACH2_FLIP_TAU}" \
    --mask_schedule "${MASK_SCHEDULE}" \
    --mask_thresh_add "${MASK_THRESH_ADD}" \
    --mask_thresh_keep "${MASK_THRESH_KEEP}" \
    --mask_thresh_remove "${MASK_THRESH_REMOVE}" \
    --mask_persist "${MASK_PERSIST}" \
    --mask_freeze_scale "${MASK_FREEZE_SCALE}" \
    --mask_signal_mode "${MASK_SIGNAL_MODE}" \
    --mask_signal_weights "${MASK_SIGNAL_WEIGHTS}" \
    --mask_ca_layer_start "${MASK_CA_LAYER_START}" \
    --mask_ca_layer_end "${MASK_CA_LAYER_END}" \
    --mask_ca_mode "${MASK_CA_MODE}" \
    --adaptive_ca_tokens "${ADAPTIVE_CA_TOKENS}" \
    --ca_diff_scales "${CA_DIFF_SCALES}" \
    --ca_diff_layer_start "${CA_DIFF_LAYER_START}" \
    --ca_diff_layer_end "${CA_DIFF_LAYER_END}" \
    --ca_diff_quantile "${CA_DIFF_QUANTILE}" \
    --ca_diff_smooth "${CA_DIFF_SMOOTH}" \
    --ca_diff_signal "${CA_DIFF_SIGNAL}" \
    --ca_diff_fuse_weight "${CA_DIFF_FUSE_W}" \
    --ca_diff_multiscale "${CA_DIFF_MULTISCALE}" \
    --ca_diff_coarse_scales "${CA_DIFF_COARSE_SCALES}" \
    --ca_diff_coarse_weight "${CA_DIFF_COARSE_W}" \
    --ca_diff_token_mode "${CA_DIFF_TOKEN_MODE}" \
    --ca_diff_edit_mask_scale "${CA_DIFF_EDIT_MASK_SCALE}" \
    --ca_diff_mask_combine "${CA_DIFF_MASK_COMBINE}" \
    --ca_diff_drop_gate "${CA_DIFF_DROP_GATE}" \
    --ca_diff_drop_mode "${CA_DIFF_DROP_MODE}" \
    --ca_diff_drop_quantile "${CA_DIFF_DROP_QUANTILE}" \
    "$@"
