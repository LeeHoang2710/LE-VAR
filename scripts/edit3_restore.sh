#!/usr/bin/env bash
# edit3, no identity yet: new pose in a loosened mask, then mask refinement + background restoration (variant restore).
#   bash scripts/edit3_restore.sh
#   BLEND_PAD=0.4 SEED=1 OUT_DIR=outputs/x bash scripts/edit3_restore.sh
# FILL=shift|smooth|none, FILL_START=1..14 (14 = the model never repaints the vacated area), BG_KV=none|soft|excl|hard
set -euo pipefail
cd "$(dirname "$0")/.."
export VARIANTS="${VARIANTS:-restore}" BLEND_REGION="${BLEND_REGION:-dilate}" BLEND_PAD="${BLEND_PAD:-0.3}"
export OUT_DIR="${OUT_DIR:-outputs/edit3_restore}"
exec bash scripts/edit3_baseline.sh "$@"
