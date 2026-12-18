#!/usr/bin/env bash
# Experiment 17: identity on s3free through WHERE the default soft retain acts (no other retain switch changed).
# s3free uses RETAIN_LAYER_BANDS=3-15 (blocks, 0-31) and RETAIN_SCALE_BANDS=1-13 (scales, 1-based).
#   scale bands (blocks 3-15):  sc4_13, sc5_13, sc7_13 (start later: pose and head view form at scales 3-4)
#                               sc1_6 (coarse-to-mid only)
#   block bands (scales 1-13):  L3_21, L3_31 (more blocks), L16_31 (late blocks only), L0_31 (all)
# Cases: 12 retain records (pose / action). Reference: outputs/full_imba/edit1_s3free (same records).
# Usage (repo root, GPU server): bash scripts/exp17_retain_bands.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_ROOT="${OUT_ROOT:-outputs/exp17_retain_bands}"
REF="${REF:-outputs/full_imba/edit1_s3free}"
SKIP_DONE="${SKIP_DONE:-1}"
export INDICES="${INDICES:-0,19,17,40,57,37,1,3,41,43,61,80}"
export TRAJECTORY=0 VARIANTS=refine LIMIT=-1 RETAIN_FILTER= OBJECT_FILTER= SAMPLE_MIX=
mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"; [ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"
run_one() {   # name VAR=value ...
    local name="$1"; shift; local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then echo "[exp17] skip $name"; return; fi
    echo "[exp17] ==== $name : $*"; printf '%s\t%s\n' "$name" "$*" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}
B=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3)
run_one sc4_13 "${B[@]}" RETAIN_SCALE_BANDS=4-13
run_one sc5_13 "${B[@]}" RETAIN_SCALE_BANDS=5-13
run_one sc7_13 "${B[@]}" RETAIN_SCALE_BANDS=7-13
run_one sc1_6  "${B[@]}" RETAIN_SCALE_BANDS=1-6
run_one L3_21  "${B[@]}" RETAIN_LAYER_BANDS=3-21
run_one L3_31  "${B[@]}" RETAIN_LAYER_BANDS=3-31
run_one L16_31 "${B[@]}" RETAIN_LAYER_BANDS=16-31
run_one L0_31  "${B[@]}" RETAIN_LAYER_BANDS=0-31

mkdir -p "$OUT_ROOT/s3free_ref"
for i in ${INDICES//,/ }; do cp -r "$REF"/$(printf '%03d' "$i")_* "$OUT_ROOT/s3free_ref/"; done
grep -E "\"idx\": ($(echo "$INDICES" | sed 's/,/|/g'))," "$REF/results.jsonl" > "$OUT_ROOT/s3free_ref/results.jsonl"

source scripts/env.sh
dirs=(outputs/exp7_gate/ref_copy "$OUT_ROOT"/s3free_ref "$OUT_ROOT"/{sc4_13,sc5_13,sc7_13,sc1_6,L3_21,L3_31,L16_31,L0_31})
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" > "$OUT_ROOT/scores.txt" 2>&1
python3 -I tools/eval_cpam.py --no_recon --out "$OUT_ROOT/cpam_metrics.csv" "${dirs[@]:1}" > "$OUT_ROOT/cpam_metrics.txt" 2>&1
echo "[exp17] done: $OUT_ROOT"
