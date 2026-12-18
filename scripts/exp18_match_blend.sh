#!/usr/bin/env bash
# Experiment 18: in-pass content-matched source blend on s3free (MATCH_LAMBDA, single pass). At the match scales,
# every target-object token of row E is matched to its most similar source-object token of row S (centred hidden
# states after block MATCH_LAYER), and gets + lambda * w * onehot(matched source bit); w ramps 0 -> 1 over cosine
# 0.30 -> 0.55. Follows the new pose instead of copying by position. Retain stays at the s3free default.
#   m8 / m4        lambda 8 / 4, scales 4-6, block 15
#   m8_s58         lambda 8, scales 5-8 (scale 4, where the head's view forms, left free)
#   m8_s4_10       lambda 8, scales 4-10
#   m8_L8          lambda 8, scales 4-6, block 8
# Cases: 12 retain records (pose / action). Reference: outputs/full_imba/edit1_s3free (same records).
# Usage (repo root, GPU server): bash scripts/exp18_match_blend.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_ROOT="${OUT_ROOT:-outputs/exp18_match_blend}"
REF="${REF:-outputs/full_imba/edit1_s3free}"
SKIP_DONE="${SKIP_DONE:-1}"
export INDICES="${INDICES:-0,19,17,40,57,37,1,3,41,43,61,80}"
export TRAJECTORY=0 VARIANTS=refine LIMIT=-1 RETAIN_FILTER= OBJECT_FILTER= SAMPLE_MIX=
mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"; [ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"
run_one() {   # name VAR=value ...
    local name="$1"; shift; local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then echo "[exp18] skip $name"; return; fi
    echo "[exp18] ==== $name : $*"; printf '%s\t%s\n' "$name" "$*" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}
B=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3)
M=(MATCH_SIM_LO=0.30 MATCH_SIM_HI=0.55)
run_one m8       "${B[@]}" "${M[@]}" MATCH_LAMBDA=8
run_one m4       "${B[@]}" "${M[@]}" MATCH_LAMBDA=4
run_one m8_s58   "${B[@]}" "${M[@]}" MATCH_LAMBDA=8 MATCH_SCALES=5-8
run_one m8_s4_10 "${B[@]}" "${M[@]}" MATCH_LAMBDA=8 MATCH_SCALES=4-10
run_one m8_L8    "${B[@]}" "${M[@]}" MATCH_LAMBDA=8 MATCH_LAYER=8

mkdir -p "$OUT_ROOT/s3free_ref"
for i in ${INDICES//,/ }; do cp -r "$REF"/$(printf '%03d' "$i")_* "$OUT_ROOT/s3free_ref/"; done
grep -E "\"idx\": ($(echo "$INDICES" | sed 's/,/|/g'))," "$REF/results.jsonl" > "$OUT_ROOT/s3free_ref/results.jsonl"

source scripts/env.sh
dirs=(outputs/exp7_gate/ref_copy "$OUT_ROOT"/s3free_ref "$OUT_ROOT"/{m8,m4,m8_s58,m8_s4_10,m8_L8})
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" > "$OUT_ROOT/scores.txt" 2>&1
python3 -I tools/eval_cpam.py --no_recon --out "$OUT_ROOT/cpam_metrics.csv" "${dirs[@]:1}" > "$OUT_ROOT/cpam_metrics.txt" 2>&1
echo "[exp18] done: $OUT_ROOT"
