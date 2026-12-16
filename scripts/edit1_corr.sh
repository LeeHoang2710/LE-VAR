#!/usr/bin/env bash
# edit1 experiment v2: pose-first coarse generation + DINOv2 correspondence identity + old-pose cleanup.
#
# What changes vs scripts/edit1_aredit.sh:
#   - KEEP_SCALES=3 (s0-s2 source prefix), mask updated through zero-based s5 (one-based scale 6),
#     frozen from s6: same mask schedule as before.
#   - AREDIT_REASSEMBLY=0, AREDIT_MASK=0: no source bit anchoring by coordinate inside the target T
#     (that caused the golden-head + shepherd-body hybrid).
#   - CORR_RETAIN=1: after s5, DINOv2 dense features match each target token in T to top-k source object
#     tokens in M_0; matched source K/V are injected into blocks >= 14 at s6-s12 (semantic identity transfer,
#     not coordinate/RoPE-aligned source retention).
#   - CORR_DISABLE_RETAIN=1: old pooled/RoPE soft retain is off while correspondence is on.
#   - VACATE_CLEANUP=1: M_0 \ T (vacated old pose) latent cells are filled from surrounding clean source
#     background latent before the next scale, instead of carrying old-object residuals.
#
# Scale indices are ZERO-BASED: s5 = 12x12 (one-based scale 6), s6 = 16x16 (one-based scale 7).
#
# Usage (from repo root on the GPU server):
#   VARIANTS=refine OUT_DIR=outputs/edit1_corr_5cases bash scripts/edit1_corr.sh
#   NAMES=dog2_standing VARIANTS=refine OUT_DIR=outputs/edit1_corr_dog bash scripts/edit1_corr.sh
#   LIMIT=-1 VARIANTS=refine OUT_DIR=outputs/edit1_corr_all bash scripts/edit1_corr.sh
#
# Useful overrides:
#   CORR_ANCHOR_SCALE=5 CORR_START_SCALE=6 CORR_TOPK=4 CORR_ALPHA=1.0
#   CORR_DINO_LOGIT=0.5 CORR_SIM_TEMP=1.0 CORR_SRC_SCALE=-1 CORR_DINO_SIZE=448
#   VACATE_BG_KV=1 VACATE_MODE=soft VACATE_THRESH=0.1   # additionally route vacated queries to source bg K/V
#   CORR_DISABLE_RETAIN=0                               # keep old soft retain alongside correspondence
set -euo pipefail
cd "$(dirname "$0")/.."

export KEEP_SCALES="${KEEP_SCALES:-3}"
export VARIANTS="${VARIANTS:-refine}"

# Sample selection: retain_object=true and object=foreground, 2 dog + 2 cat + 1 other.
export RETAIN_FILTER="${RETAIN_FILTER-true}"
export OBJECT_FILTER="${OBJECT_FILTER-foreground}"
export SAMPLE_MIX="${SAMPLE_MIX-dog:2,cat:2,other:1}"
export LIMIT="${LIMIT-5}"

# No coordinate-aligned source bits inside T (pose-first coarse generation).
export AREDIT_MASK="${AREDIT_MASK:-0}"
export AREDIT_REASSEMBLY="${AREDIT_REASSEMBLY:-0}"

# Same mask refinement schedule: observe/apply at s3-s5, frozen from s6, loose bound at s3.
export REFINE_CLOSE_PX="${REFINE_CLOSE_PX:-8}"
export LOOSE_FREE_LAST_KEEP="${LOOSE_FREE_LAST_KEEP:-1}"
export REFINE_OBSERVE_START="${REFINE_OBSERVE_START:-3}"
export REFINE_APPLY_START="${REFINE_APPLY_START:-3}"
export REFINE_END_SCALE="${REFINE_END_SCALE:-6}"
export REFINE_PRIOR="${REFINE_PRIOR:-0}"
export REFINE_BOUND="${REFINE_BOUND:-0.2}"
export REFINE_BETA="${REFINE_BETA:-0.5}"
export REFINE_ALPHA="${REFINE_ALPHA:-1}"
export REFINE_CA_MODE="${REFINE_CA_MODE:-token}"
export REFINE_CA_TOKENS="${REFINE_CA_TOKENS:-content}"
export REFINE_CA_SELECT="${REFINE_CA_SELECT:-}"
export LOOSE_REGION="${LOOSE_REGION:-bound}"

# DINOv2 correspondence retain + old-pose background cleanup.
export CORR_RETAIN="${CORR_RETAIN:-1}"
export CORR_MODEL="${CORR_MODEL:-facebook/dinov2-base}"
export CORR_DINO_SIZE="${CORR_DINO_SIZE:-448}"
export CORR_ANCHOR_SCALE="${CORR_ANCHOR_SCALE:-5}"
export CORR_START_SCALE="${CORR_START_SCALE:-6}"
export CORR_START_LAYER_FRAC="${CORR_START_LAYER_FRAC:-0.45}"
export CORR_TOPK="${CORR_TOPK:-4}"
export CORR_ALPHA="${CORR_ALPHA:-1.0}"
export CORR_SIM_TEMP="${CORR_SIM_TEMP:-1.0}"
export CORR_DINO_LOGIT="${CORR_DINO_LOGIT:-0.0}"
export CORR_SRC_MASK_THRESH="${CORR_SRC_MASK_THRESH:-0.25}"
export CORR_SRC_SCALE="${CORR_SRC_SCALE:--1}"
export CORR_DISABLE_RETAIN="${CORR_DISABLE_RETAIN:-1}"

export VACATE_CLEANUP="${VACATE_CLEANUP:-1}"
export VACATE_FILL_ITERS="${VACATE_FILL_ITERS:-64}"
export VACATE_FILL_THRESH="${VACATE_FILL_THRESH:-0.25}"
# Optional extra background routing for vacated queries (off by default; latent fill is the main cleanup).
export VACATE_BG_KV="${VACATE_BG_KV:-0}"
export VACATE_MODE="${VACATE_MODE:-soft}"
export VACATE_THRESH="${VACATE_THRESH:-0.5}"

# Old pooled soft retain schedule kept for the optional combine mode.
export RETAIN_MODE="${RETAIN_MODE:-soft}"
export RETAIN_START_SCALE="${RETAIN_START_SCALE:-6}"
export RETAIN_SRC_MIN_SCALE="${RETAIN_SRC_MIN_SCALE:-0}"
export RETAIN_START_LAYER_FRAC="${RETAIN_START_LAYER_FRAC:-0.45}"

exec bash scripts/edit_cpam.sh "$@"
