#!/usr/bin/env bash
# Experiment 16: identity on s3free (edit1, scale 3 free) through the existing soft-retain switches, single pass.
# Soft retain = object queries also attend to the source object's K/V (content matching, so moved parts can find
# their source part). Switches (docs/EDIT1_TWEAKS.md), never run on s3free:
#   rows_e        RETAIN_ROWS=e: retain on row E only, so CFG (w=4) amplifies identity instead of cancelling it
#   logit07/14    RETAIN_SRC_LOGIT 0.7 / 1.39: source keys weighted x2 / x4
#   bbox          RETAIN_SRC_POS=bbox: source keys at positions box-mapped bbox(M0) -> bbox(T)
#   excl10        RETAIN_SRC_EXCLUDE=0.1: ignore source keys within 0.1 of the query (no copying the old pose)
#   rows_e_bbox   rows_e + bbox
# Cases: 12 retain records (pose / action). Reference: outputs/full_imba/edit1_s3free (same records).
# Usage (repo root, GPU server): bash scripts/exp16_retain_s3free.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_ROOT="${OUT_ROOT:-outputs/exp16_retain_s3free}"
REF="${REF:-outputs/full_imba/edit1_s3free}"
SKIP_DONE="${SKIP_DONE:-1}"
export INDICES="${INDICES:-0,19,17,40,57,37,1,3,41,43,61,80}"
export TRAJECTORY=0 VARIANTS=refine LIMIT=-1 RETAIN_FILTER= OBJECT_FILTER= SAMPLE_MIX=
mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"; [ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"
run_one() {   # name VAR=value ...
    local name="$1"; shift; local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then echo "[exp16] skip $name"; return; fi
    echo "[exp16] ==== $name : $*"; printf '%s\t%s\n' "$name" "$*" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}
B=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3)
run_one rows_e      "${B[@]}" RETAIN_ROWS=e
run_one logit07     "${B[@]}" RETAIN_SRC_LOGIT=0.7
run_one logit14     "${B[@]}" RETAIN_SRC_LOGIT=1.39
run_one bbox        "${B[@]}" RETAIN_SRC_POS=bbox
run_one excl10      "${B[@]}" RETAIN_SRC_EXCLUDE=0.1
run_one rows_e_bbox "${B[@]}" RETAIN_ROWS=e RETAIN_SRC_POS=bbox

mkdir -p "$OUT_ROOT/s3free_ref"
for i in ${INDICES//,/ }; do cp -r "$REF"/$(printf '%03d' "$i")_* "$OUT_ROOT/s3free_ref/"; done
grep -E "\"idx\": ($(echo "$INDICES" | sed 's/,/|/g'))," "$REF/results.jsonl" > "$OUT_ROOT/s3free_ref/results.jsonl"

source scripts/env.sh
dirs=(outputs/exp7_gate/ref_copy "$OUT_ROOT"/s3free_ref "$OUT_ROOT"/{rows_e,logit07,logit14,bbox,excl10,rows_e_bbox})
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" > "$OUT_ROOT/scores.txt" 2>&1
python3 -I tools/eval_cpam.py --no_recon --out "$OUT_ROOT/cpam_metrics.csv" "${dirs[@]:1}" > "$OUT_ROOT/cpam_metrics.txt" 2>&1
echo "[exp16] done: $OUT_ROOT"
