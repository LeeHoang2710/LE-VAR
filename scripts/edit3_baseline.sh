#!/usr/bin/env bash
# edit3 baseline (docs/EDIT3_BASELINE.md): edit stream from SOS(target), target prompt + CFG at every scale,
# soft retain (own K/V + inverted source K/V, one softmax) for the queries inside the mask, background blend.
#
# Usage (repo root, GPU server; set up once with scripts/setup.sh, this script installs nothing):
#   bash scripts/edit3_baseline.sh                                  # default 5 cases, variants base,noretain,t2i
#   NAMES=dog2_standing bash scripts/edit3_baseline.sh
#   SRC_KEYS=object SRC_LOGIT=-1 RETAIN_SCALES=4-13 OUT_DIR=outputs/edit3_x bash scripts/edit3_baseline.sh
#   SRC_PROMPT=class bash scripts/edit3_baseline.sh                 # source row S under 'A photo of a dog.'
#
# SRC_PROMPT (prompt of the source row S): null (default) | class (head noun of object_prompt, retain_object records
# only; other records fall back to null, logged as src_prompt in results.jsonl) | target.
#
# BLEND_REGION = where the edit may change the image: mask (default) | dilate | bbox (both + BLEND_PAD) | full | x0,y0,x1,y1.
# Pose check, no source K/V:  VARIANTS=noretain BLEND_REGION=bbox BLEND_PAD=0.1 bash scripts/edit3_baseline.sh
#
# ONLY_IDX=0,3 picks records by index and replaces the other filters. GUIDE=source|box: scripts/edit4_guide.sh.
#
# SCRIPT=tools/probe_parts.py runs another tool that takes the same options (scripts/part_probe.sh).
#
# Scale bands are 1-based (scale 1 = 1x1 ... 13 = 64x64); block bands are 0..31 (2B).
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
if [ -z "${VAE_PATH}" ] || [ ! -e "${VAE_PATH}" ]; then echo "VAE not found (${VAE_PATH}): bash scripts/setup.sh" >&2; exit 1; fi
if [ ! -e "${MODEL_PATH}" ]; then echo "model not found (${MODEL_PATH}): bash scripts/setup.sh" >&2; exit 1; fi

# class prompt template ({} = 'a dog'); set outside ${...:-...}, whose default would end at the '}' of '{}'
_default_template='A photo of {}.'
SRC_CLASS_TEMPLATE="${SRC_CLASS_TEMPLATE:-$_default_template}"

# Default case set = the edit1 one: retain_object=true foreground, 2 dog + 2 cat + 1 other.
# ${VAR-default} (not :-) so an explicitly empty filter disables it.
python3 "${SCRIPT:-tools/run_edit3_baseline.py}" \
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
    --out_dir "${OUT_DIR:-outputs/edit3_baseline_${MODEL}}" \
    --start "${START:-0}" \
    --limit "${LIMIT-5}" \
    --per_image "${PER_IMAGE:-0}" \
    --names "${NAMES:-}" \
    --retain_filter "${RETAIN_FILTER-true}" \
    --object_filter "${OBJECT_FILTER-foreground}" \
    --sample_mix "${SAMPLE_MIX-dog:2,cat:2,other:1}" \
    --variants "${VARIANTS:-base,noretain,t2i}" \
    --overwrite "${OVERWRITE:-0}" \
    --only_idx "${ONLY_IDX:-}" \
    --guide "${GUIDE:-none}" \
    --guide_scales "${GUIDE_SCALES:-3-6}" \
    --guide_weights "${GUIDE_WEIGHTS:-0.5,0.4,0.3,0.2}" \
    --guide_pad "${GUIDE_PAD:-0.3}" \
    --mask_dilate "${MASK_DILATE:-0.1}" \
    --blend_region "${BLEND_REGION:-mask}" \
    --blend_pad "${BLEND_PAD:-0}" \
    --keep_scales "${KEEP_SCALES:-0}" \
    --src_mix "${SRC_MIX:-0}" \
    --src_mix_mode "${SRC_MIX_MODE:-bits}" \
    --src_pos "${SRC_POS:-same}" \
    --src_exclude "${SRC_EXCLUDE:-0}" \
    --fill "${FILL:-shift}" \
    --fill_start "${FILL_START:-10}" \
    --bg_kv "${BG_KV:-excl}" \
    --q_thresh "${Q_THRESH:-0}" \
    --k_thresh "${K_THRESH:-0.5}" \
    --retain_scales "${RETAIN_SCALES:-}" \
    --retain_layers "${RETAIN_LAYERS:-}" \
    --src_keys "${SRC_KEYS:-all}" \
    --src_logit "${SRC_LOGIT:-0}" \
    --retain_rows "${RETAIN_ROWS:-eu}" \
    --src_prompt "${SRC_PROMPT:-null}" \
    --src_class_template "${SRC_CLASS_TEMPLATE}" \
    --log_src_mass "${LOG_SRC_MASS:-1}" \
    "$@"
