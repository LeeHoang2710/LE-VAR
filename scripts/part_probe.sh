#!/usr/bin/env bash
# edit5 probe (docs/EDIT5_PARTS.md): do "head", "body", "legs" light up the right part of the object, on the source
# image and on the new pose? Self-test first, then per case: one pose pass per seed + one with a source class prompt.
#
# Usage (repo root, GPU server; set up once with scripts/setup.sh, this script installs nothing):
#   bash scripts/part_probe.sh                                   # 4 cases -> outputs/edit5_parts/parts_*.png
#   INDICES=0 PARTS=head,ears,body,legs OUT_DIR=outputs/edit5_ears bash scripts/part_probe.sh
#
# SEEDS        pose passes; the maps are read on the first seed (the others only give pose images for hand-drawn boxes)
# PARTS        part words for every case (default head,body,legs; birds: head,body,wings)
# PART_SCALES  1-based scales of the maps                       PART_LAYERS  block bands shown side by side
set -euo pipefail
cd "$(dirname "$0")/.."
export OUT_DIR="${OUT_DIR:-outputs/edit5_parts}"

( source scripts/env.sh && python3 tools/test_edit5_parts.py )

# Pose pass = the no-retain pass of the best edit3 setting (docs/RESEARCH_LOG_2026-12-23.md, 7.3)
export KEEP_SCALES="${KEEP_SCALES:-2}" SRC_MIX="${SRC_MIX:-0.5}" SRC_MIX_MODE="${SRC_MIX_MODE:-lerp}"
export BLEND_REGION="${BLEND_REGION:-dilate}" BLEND_PAD="${BLEND_PAD:-0.3}"
status=0
SCRIPT=tools/probe_parts.py ONLY_IDX="${INDICES:-0,19,9,40}" bash scripts/edit3_baseline.sh \
    --seeds "${SEEDS:-0,1,2}" \
    --parts "${PARTS:-}" \
    --part_scales "${PART_SCALES:-6-9}" \
    --part_layers "${PART_LAYERS:-3-13,14-23,24-31}" \
    "$@" || status=$?

[ -d "$OUT_DIR" ] && tar czf "$OUT_DIR.summary.tar.gz" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "[edit5] sheets: $OUT_DIR/parts_*.png; download $OUT_DIR.summary.tar.gz before the server is released"
exit "$status"
