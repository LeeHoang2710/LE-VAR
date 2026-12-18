#!/usr/bin/env bash
# Masked editing with Infinity on the CPAM dataset.
# Design and findings: docs/CPAM_VAR_EDITING.md
#
#   METHOD=c2f   (default) coarse-to-fine editing. Schedule (13 scales at 1M px):
#                  P prompt + CFG on every token           all scales
#                  B background blend (hard)               all scales from BLEND_START_SCALE (default 0)
#                  L soft source bias (optional, SRC_BIAS) scales 0-2, retain records only, off by default
#                  R mask refinement (variant 'refine')    after scales 4-7, frozen from 8, bounded, growth-only
#                  S soft retain                           scales 8-12, blocks >= 14, retain_object records
#                                                                                  -> outputs/c2f_edit_<model>
#   METHOD=cpam  the original CPAM port (per-token prompt routing, background -> source attention, hard retain)
#                                                                                  -> outputs/cpam_edit_<model>
#
# Usage (from the repo root; set up the server once with scripts/setup.sh, this script installs nothing):
#   bash scripts/edit_cpam.sh                        # all records, fixed + refine
#   LIMIT=5 VARIANTS=refine bash scripts/edit_cpam.sh # quick check
#   NAMES=dog2_standing bash scripts/edit_cpam.sh    # selected records (comma list of image stems)
#   METHOD=cpam LIMIT=5 bash scripts/edit_cpam.sh    # original CPAM port, for comparison
#
# Outputs: <OUT_DIR>/<idx>_<stem>/{source,recon,mask_input}.png and per variant
#          <variant>_{edited,mask_pred,grid,maps}.png + <variant>_maps.npz; <OUT_DIR>/results.jsonl
#
# Every option below can be overridden from the environment, e.g. CFG=3 BLEND_START_SCALE=2 RETAIN_START_SCALE=9.
#
# Mask refinement from the source mask (all off by default = old behaviour; see scripts/refine_sweep.sh):
#   REFINE_PRIOR=0.15            R starts from blur(M_0) (radius 0.15 * sqrt(area)) instead of the first map
#   REFINE_OBSERVE_START=2       maps from scale 2 enter R ...
#   REFINE_APPLY_START=4         ... but M changes only from the maps of scale 4 (REFINE_BETA: one value per scale)
#   REFINE_CA_MODE=token         cue C = per-token maps normalised over positions (old 'sum' is ~constant)
#   REFINE_CA_TOKENS=head        cue C on the head noun of object_prompt only
#   REFINE_CA_SELECT=<json>      (block, head) pairs picked by tools/ca_probe.py
#   LOOSE_REGION=bbox|bound      blend with a loose region up to REFINE_APPLY_START, then rebuild with M
#   PROMPT_MASK_START=8          PROMPT_MASK only from this scale (full target prompt while the mask is refined)
#   AREDIT_MASK=1                edit1: AREdit cue p_src(source_bit)-p_tgt(source_bit) > AREDIT_BIT_THRESH for mask
#   AREDIT_START_SCALE=3         first zero-based AREdit scale (3 = 6x6, one-based scale 4)
#   AREDIT_END_SCALE=5           last zero-based AREdit scale inclusive (5 = 12x12, one-based scale 6)
#   AREDIT_BIT_THRESH=0.2        AREdit probability-drop threshold
#   AREDIT_INIT_COVERAGE=0.35    at the first AREdit apply, select at least this fraction of the growth bound
#   AREDIT_REASSEMBLY=1          optional literal AREdit bit reassembly (keep source bit when drop <= tau)
#   AREDIT_RULE=src|uncond|cfg   drop compared: p_S-p_E (raw) | p_U-p_E (same prefix) | p_S-p_cfg (docs/EDIT1_TWEAKS.md)
#   MATCH_LAMBDA=8               in-pass content-matched source blend (rows E/S hidden states at MATCH_LAYER, scales
#                                MATCH_SCALES, weight ramp MATCH_SIM_LO..HI); single pass, 0 = off
#   CORR_FROM=<run dir>          two-pass correspondence bias (docs/EDIT1_SCALE3_MIX.md): first-pass run whose edit and
#                                T are matched to the source with DINOv2; with CORR_LAMBDA, CORR_SCALES, CORR_SIM_LO/HI
#                                CORR_LAMBDA_S3 (scale 3 only), CORR_S3_GATE=none|bit|token with CORR_S3_GATE_LO/HI (exp13)
#   RETAIN_SRC_POS=same|bbox     soft retain: source keys at their own / box-mapped positions bbox(M_0)->bbox(T)
#   RETAIN_SRC_EXCLUDE=0.1       soft retain: hide source keys within 0.1 (fraction of image side) of the query
#   RETAIN_ROWS=eu|e             soft retain on rows E and U / on row E only (CFG amplifies identity)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh                      # server python, PYTHONPATH, HF_HOME; require_env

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

METHOD="${METHOD:-c2f}"
if [ "${METHOD}" = "c2f" ]; then
    D_ROUTE=0; D_RETAIN_MODE=soft; D_RETAIN_START_SCALE=8; D_RETAIN_SRC_MIN_SCALE=8; D_KEEP_SCALES=0; D_BLEND_BG=1
elif [ "${METHOD}" = "cpam" ]; then
    D_ROUTE=1; D_RETAIN_MODE=hard; D_RETAIN_START_SCALE=2; D_RETAIN_SRC_MIN_SCALE=0; D_KEEP_SCALES=0; D_BLEND_BG=0
else
    echo "METHOD must be c2f or cpam" >&2; exit 1
fi

if [ "${REQUIRE_ENV:-1}" = "1" ]; then       # REQUIRE_ENV=0: no check (e.g. ca_probe.sh re-aggregating without a GPU)
    require_env "${MODEL}"
    if [ -z "${VAE_PATH}" ] || [ ! -e "${VAE_PATH}" ]; then echo "VAE not found (${VAE_PATH}): bash scripts/setup.sh" >&2; exit 1; fi
    if [ ! -e "${MODEL_PATH}" ]; then echo "model not found (${MODEL_PATH}): bash scripts/setup.sh" >&2; exit 1; fi
fi

# SCRIPT: the python entry point (tools/ca_probe.py reuses these arguments); extra arguments are passed through
python3 "${SCRIPT:-tools/run_cpam_edit.py}" \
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
    --out_dir "${OUT_DIR:-outputs/${METHOD}_edit_${MODEL}}" \
    --start "${START:-0}" \
    --limit "${LIMIT:--1}" \
    --per_image "${PER_IMAGE:-0}" \
    --names "${NAMES:-}" \
    --indices "${INDICES:-}" \
    --retain_filter "${RETAIN_FILTER:-}" \
    --object_filter "${OBJECT_FILTER:-}" \
    --sample_mix "${SAMPLE_MIX:-}" \
    --variants "${VARIANTS:-fixed,refine}" \
    --trajectory "${TRAJECTORY:-1}" \
    --overwrite "${OVERWRITE:-0}" \
    --mask_dilate "${MASK_DILATE:-0.1}" \
    --route "${ROUTE:-${D_ROUTE}}" \
    --retain_mode "${RETAIN_MODE:-${D_RETAIN_MODE}}" \
    --retain_start_scale "${RETAIN_START_SCALE:-${D_RETAIN_START_SCALE}}" \
    --retain_start_layer_frac "${RETAIN_START_LAYER_FRAC:-0.45}" \
    --retain_layer_bands "${RETAIN_LAYER_BANDS:-}" \
    --retain_scale_bands "${RETAIN_SCALE_BANDS:-}" \
    --retain_src_min_scale "${RETAIN_SRC_MIN_SCALE:-${D_RETAIN_SRC_MIN_SCALE}}" \
    --retain_src_logit "${RETAIN_SRC_LOGIT:-0}" \
    --retain_src_rope "${RETAIN_SRC_ROPE:-1}" \
    --retain_src_pos "${RETAIN_SRC_POS:-same}" \
    --retain_src_exclude "${RETAIN_SRC_EXCLUDE:-0}" \
    --retain_rows "${RETAIN_ROWS:-eu}" \
    --retain_bg_kv "${RETAIN_BG_KV:-0}" \
    --prompt_mask "${PROMPT_MASK:-0}" \
    --prompt_mask_start "${PROMPT_MASK_START:-0}" \
    --vacate_bg_kv "${VACATE_BG_KV:-0}" \
    --vacate_mode "${VACATE_MODE:-soft}" \
    --vacate_thresh "${VACATE_THRESH:-0.5}" \
    --k_obj_thresh "${K_OBJ_THRESH:-0.5}" \
    --keep_scales "${KEEP_SCALES:-${D_KEEP_SCALES}}" \
    --blend_bg "${BLEND_BG:-${D_BLEND_BG}}" \
    --blend_start_scale "${BLEND_START_SCALE:-0}" \
    --src_bias "${SRC_BIAS:-0}" \
    --src_bias_retain_only "${SRC_BIAS_RETAIN_ONLY:-1}" \
    --refine_start_scale "${REFINE_START_SCALE:-4}" \
    --refine_end_scale "${REFINE_END_SCALE:-8}" \
    --refine_layer_start_frac "${REFINE_LAYER_START_FRAC:-0.25}" \
    --refine_layer_end_frac "${REFINE_LAYER_END_FRAC:-0.75}" \
    --refine_alpha "${REFINE_ALPHA:-0.5}" \
    --refine_beta "${REFINE_BETA:-0.3,0.4,0.5,0.6}" \
    --refine_quantile "${REFINE_QUANTILE:-0.99}" \
    --refine_thresh "${REFINE_THRESH:--1}" \
    --refine_bound "${REFINE_BOUND:-0.3}" \
    --refine_observe_start "${REFINE_OBSERVE_START:--1}" \
    --refine_apply_start "${REFINE_APPLY_START:--1}" \
    --refine_prior "${REFINE_PRIOR:-0}" \
    --refine_obj_scale "${REFINE_OBJ_SCALE:--1}" \
    --refine_ca_mode "${REFINE_CA_MODE:-sum}" \
    --refine_ca_tokens "${REFINE_CA_TOKENS:-object}" \
    --refine_ca_select "${REFINE_CA_SELECT:-}" \
    --loose_region "${LOOSE_REGION:-none}" \
    --loose_free_last_keep "${LOOSE_FREE_LAST_KEEP:-0}" \
    --scale3_keep_source "${SCALE3_KEEP_SOURCE:-0}" \
    --scale3_change_budget "${SCALE3_CHANGE_BUDGET:-0.25}" \
    --scale3_flip_max_prob "${SCALE3_FLIP_MAX_PROB:-0.25}" \
    --match_lambda "${MATCH_LAMBDA:-0}" \
    --match_scales "${MATCH_SCALES:-4-6}" \
    --match_layer "${MATCH_LAYER:-15}" \
    --match_sim_lo "${MATCH_SIM_LO:-0.5}" \
    --match_sim_hi "${MATCH_SIM_HI:-0.8}" \
    --corr_from "${CORR_FROM:-}" \
    --corr_lambda "${CORR_LAMBDA:-0}" \
    --corr_scales "${CORR_SCALES:-3-6}" \
    --corr_lambda_s3 "${CORR_LAMBDA_S3:--1}" \
    --corr_s3_gate "${CORR_S3_GATE:-none}" \
    --corr_s3_gate_lo "${CORR_S3_GATE_LO:-0.2}" \
    --corr_s3_gate_hi "${CORR_S3_GATE_HI:-0.4}" \
    --corr_sim_lo "${CORR_SIM_LO:-0.55}" \
    --corr_sim_hi "${CORR_SIM_HI:-0.75}" \
    --aredit_mask "${AREDIT_MASK:-0}" \
    --aredit_start_scale "${AREDIT_START_SCALE:-3}" \
    --aredit_end_scale "${AREDIT_END_SCALE:-5}" \
    --aredit_bit_thresh "${AREDIT_BIT_THRESH:-0.2}" \
    --aredit_init_coverage "${AREDIT_INIT_COVERAGE:-0.35}" \
    --aredit_reassembly "${AREDIT_REASSEMBLY:-1}" \
    --aredit_rule "${AREDIT_RULE:-src}" \
    "$@"
