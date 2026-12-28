#!/usr/bin/env bash
# edit4 probe (docs/EDIT4_MATCH.md): can Infinity's own likelihood match the source object's parts to the new pose?
# Runs the CPU self-test first, then one retain-free pose pass per case. It does not edit with the matches yet.
#
# Usage (repo root, GPU server; set up once with scripts/setup.sh, this script installs nothing):
#   bash scripts/match_probe.sh                                  # 6 cases -> outputs/edit4_match/match_*.png
#   INDICES=19 bash scripts/match_probe.sh
#   MATCH_SCALES=7-9 MATCH_GRID=8 OUT_DIR=outputs/edit4_match_s7 bash scripts/match_probe.sh
#
# MATCH_SCALES  1-based scales the likelihood is read from      MATCH_GRID    1-based scale of the common token grid
# MATCH_EPS     Sinkhorn temperature (lower = sharper)          MATCH_LOGITS  raw | cfg
# CELL_COVER    a cell belongs to an object above this coverage (default 0.25; 0.5 drops the ears)
# SELF_MATCH=0  skip matching the source to itself (a check of the score with a known answer)
# DINO=0        skip the DINOv2 reference (it only scores the matches)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

MODEL="${MODEL:-2b}"
WEIGHTS_DIR="${WEIGHTS_DIR:-weights}"
if [ "${MODEL}" = "2b" ]; then
    MODEL_TYPE=infinity_2b; MODEL_PATH="${MODEL_PATH:-${WEIGHTS_DIR}/infinity_2b_reg.pth}"; CHECKPOINT_TYPE=torch
    VAE_TYPE=32; VAE_PATH="${VAE_PATH:-$(ls ${WEIGHTS_DIR}/infinity_vae_d32*reg*.pth 2>/dev/null | head -n 1)}"
    APPLY_SPATIAL_PATCHIFY=0; CFG="${CFG:-4}"; TAU="${TAU:-0.5}"
elif [ "${MODEL}" = "8b" ]; then
    MODEL_TYPE=infinity_8b; MODEL_PATH="${MODEL_PATH:-${WEIGHTS_DIR}/infinity_8b_weights}"; CHECKPOINT_TYPE=torch_shard
    VAE_TYPE=14; VAE_PATH="${VAE_PATH:-${WEIGHTS_DIR}/infinity_vae_d56_f8_14_patchify.pth}"
    APPLY_SPATIAL_PATCHIFY=1; CFG="${CFG:-3}"; TAU="${TAU:-1.0}"
else
    echo "MODEL must be 2b or 8b" >&2; exit 1
fi
require_env "${MODEL}"

python3 tools/test_edit4_match.py

# Pose pass = the no-retain pass of the best edit3 setting (docs/RESEARCH_LOG_2026-12-23.md, 7.3)
python3 tools/probe_match.py \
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
    --out_dir "${OUT_DIR:-outputs/edit4_match}" \
    --indices "${INDICES:-0,3,10,19,40,43}" \
    --mask_dilate "${MASK_DILATE:-0.1}" \
    --blend_region "${BLEND_REGION:-dilate}" \
    --blend_pad "${BLEND_PAD:-0.3}" \
    --keep_scales "${KEEP_SCALES:-2}" \
    --src_mix "${SRC_MIX:-0.5}" \
    --src_mix_mode "${SRC_MIX_MODE:-lerp}" \
    --match_scales "${MATCH_SCALES:-6-9}" \
    --match_grid "${MATCH_GRID:-7}" \
    --match_eps "${MATCH_EPS:-0.5}" \
    --match_logits "${MATCH_LOGITS:-raw}" \
    --cell_cover "${CELL_COVER:-0.25}" \
    --self_match "${SELF_MATCH:-1}" \
    --dino "${DINO:-1}" \
    "$@"
