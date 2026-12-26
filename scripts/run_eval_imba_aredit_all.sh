#!/usr/bin/env bash
# One-command IMBA AREdit full run + CPAM-style evaluation.
#   retain_object=true  -> RETAIN_GAMMA=3 (keep scales 1-3)
#   retain_object=false -> FREE_GAMMA=1  (keep scale 1, edit from scale 2)
#   contact sheets      -> 3x3 grid of compare.png (3 cols, 9 cases per sheet)
set -euo pipefail
cd "$(dirname "$0")/.."

export OUT_DIR="${OUT_DIR:-outputs/imba_aredit_all}"
export RETAIN_GAMMA="${RETAIN_GAMMA:-3}"
export FREE_GAMMA="${FREE_GAMMA:-1}"
export SHEET_COLS="${SHEET_COLS:-3}"
export SHEET_MAX_CASES="${SHEET_MAX_CASES:-9}"
export SHEET_CELL_WIDTH="${SHEET_CELL_WIDTH:-900}"

RETAIN_FILTER=all OBJECT_FILTER=all OVERWRITE="${OVERWRITE:-1}" \
  bash scripts/imba_aredit.sh

bash scripts/eval_imba_aredit.sh
