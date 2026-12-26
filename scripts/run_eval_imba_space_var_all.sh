#!/usr/bin/env bash
# One-command SPACE-VAR contrast-gate run on all 104 IMBA cases + CPAM metrics + report.
set -euo pipefail
cd "$(dirname "$0")/.."
export OUT_DIR="${OUT_DIR:-outputs/imba_space_var_all}"
export GATE_MODE="${GATE_MODE:-contrast}"
export EDIT_STRENGTH="${EDIT_STRENGTH:-1.0}"
export CONTRAST_GATE="${CONTRAST_GATE:-0.05}"
export SOURCE_RHO="${SOURCE_RHO:-0.80}"
export USE_CGMA="${USE_CGMA:-1}"
export CGMA_LAMBDA="${CGMA_LAMBDA:-0.25}"
export USE_DYNAMIC_MASK="${USE_DYNAMIC_MASK:-0}"
export SHEET_COLS="${SHEET_COLS:-3}"
export SHEET_MAX_CASES="${SHEET_MAX_CASES:-9}"

RETAIN_FILTER=all OBJECT_FILTER=all OVERWRITE="${OVERWRITE:-1}" \
  bash scripts/imba_space_var.sh

OUT_DIR="${OUT_DIR}" METHOD_NAME="SPACE-VAR (Infinity-2B)" \
  bash scripts/eval_imba_aredit.sh
