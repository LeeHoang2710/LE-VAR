#!/usr/bin/env bash
# Experiment 2: per-layer target-probe attention maps (32 layers) at selected scales.
# Default: 5 different objects (dog, cat, bird, giraffe, teddy bear), one record each,
# scales 4,5,6 (mask refinement scales) and 13 (final-detail reference).
#
# Output per record/scale (under $OUT_DIR):
#   <idx>_<stem>/layer_probe_s<scale>.png   # 4x8 grid of Layer 00..31
#   <idx>_<stem>/layer_probe_s<scale>.npz   # raw maps [32, h, w]
#
# Usage:
#   bash scripts/exp2_layer_probe.sh
#   PROBE_SCALES=4,5,6 bash scripts/exp2_layer_probe.sh
#   PROBE_MODE=gen PROBE_SCALES=13 bash scripts/exp2_layer_probe.sh
#   NAMES=dog2_standing,cat_3,bird,giraffe,teddy_1 PER_IMAGE=1 bash scripts/exp2_layer_probe.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export SCRIPT=tools/layer_attention_probe.py
export OUT_DIR="${OUT_DIR:-outputs/exp2_layer_probe}"
export SAMPLE_MIX="${SAMPLE_MIX-}"
export LIMIT="${LIMIT--1}"
export NAMES="${NAMES-dog2_standing,cat_3,bird,giraffe,teddy_1}"
export PER_IMAGE="${PER_IMAGE-1}"
export RETAIN_FILTER="${RETAIN_FILTER-true}"
export OBJECT_FILTER="${OBJECT_FILTER-foreground}"
export VARIANTS="${VARIANTS:-refine}"
export TRAJECTORY="${TRAJECTORY:-0}"

bash scripts/edit1_aredit.sh \
    --probe_scales "${PROBE_SCALES:-4,5,6,13}" \
    --probe_mode "${PROBE_MODE:-edit}" \
    --probe_map "${PROBE_MAP:-token}" \
    --probe_tokens "${PROBE_TOKENS:-content}" \
    --probe_percentile "${PROBE_PERCENTILE:-99.5}" \
    --probe_tile "${PROBE_TILE:-128}" \
    --probe_cols "${PROBE_COLS:-8}" \
    "$@"
