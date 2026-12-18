#!/usr/bin/env bash
# Experiment 14: single-pass edit1 with a looser scale 3. edit1 keeps the source bits at scale 3 and lets the target
# flip a bit only where it is strongly against it (p_target(source bit) <= SCALE3_FLIP_MAX_PROB), on at most
# SCALE3_CHANGE_BUDGET of the canvas tokens (default 0.25). Per bit p is ~0 or ~1 (exp13), so the budget is the knob.
# Everything else is edit1 (reassembly at scales 4-6, soft retain). No second pass, no correspondence.
#
#   b40 / b60 / b80 / b100   SCALE3_CHANGE_BUDGET 0.4 / 0.6 / 0.8 / 1.0
#
# References: exp7 ref_copy (= edit1, budget 0.25), exp7 s3_full (scale 3 free + reassembly), exp13 tk32_65.
# Usage (repo root, GPU server): bash scripts/exp14_s3_budget.sh
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_ROOT="${OUT_ROOT:-outputs/exp14_s3_budget}"
REF_ROOT="${REF_ROOT:-outputs/exp7_gate}"
SKIP_DONE="${SKIP_DONE:-1}"
export INDICES="${INDICES:-0,19,17,40,57,37}"
export TRAJECTORY="${TRAJECTORY:-0}"
export VARIANTS="${VARIANTS:-refine}"

mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"
[ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"

run_one() {   # name VAR=value ...
    local name="$1"; shift
    local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then
        echo "[exp14] skip $name (done)"; return
    fi
    echo "[exp14] ==== $name : ${*:-defaults}"
    printf '%s\t%s\n' "$name" "${*:-defaults}" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}

run_one b40  SCALE3_CHANGE_BUDGET=0.4
run_one b60  SCALE3_CHANGE_BUDGET=0.6
run_one b80  SCALE3_CHANGE_BUDGET=0.8
run_one b100 SCALE3_CHANGE_BUDGET=1.0

source scripts/env.sh
dirs=()
for d in "$REF_ROOT"/{ref_copy,noreasm}/ "$REF_ROOT"/s3_full/ outputs/exp13_s3_token_gate/tk32_65/ "$OUT_ROOT"/*/; do
    [ -s "$d/results.jsonl" ] && dirs+=("$d")
done
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
python3 -I tools/montage_runs.py --variant refine --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
    || echo "[exp14] montage skipped"
echo "[exp14] done: $OUT_ROOT"
