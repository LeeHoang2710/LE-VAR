#!/usr/bin/env bash
# Experiment 19: the identity settings of exp16-18 on the noreasm base (scale 3 free AND no AREdit reassembly at
# scales 4-6). Reassembly keeps source bits by position where drop <= 0.2; at the new head that is the old neck /
# back / sky, which turns the face into a fur blob (dog_01 has a face only in runs with AREDIT_REASSEMBLY=0).
#   noreasm             base
#   noreasm_rows_e_bbox RETAIN_ROWS=e RETAIN_SRC_POS=bbox
#   noreasm_L3_21       RETAIN_LAYER_BANDS=3-21
#   noreasm_m8_s58      MATCH_LAMBDA=8 MATCH_SCALES=5-8 (cosine ramp 0.30 -> 0.55)
# Cases: 12 retain records (pose / action). Reference: outputs/full_imba/edit1_s3free (same records).
# Usage (repo root, GPU server): bash scripts/exp19_noreasm_identity.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_ROOT="${OUT_ROOT:-outputs/exp19_noreasm_identity}"
REF="${REF:-outputs/full_imba/edit1_s3free}"
SKIP_DONE="${SKIP_DONE:-1}"
export INDICES="${INDICES:-0,19,17,40,57,37,1,3,41,43,61,80}"
export TRAJECTORY=0 VARIANTS=refine LIMIT=-1 RETAIN_FILTER= OBJECT_FILTER= SAMPLE_MIX=
mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"; [ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"
run_one() {   # name VAR=value ...
    local name="$1"; shift; local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then echo "[exp19] skip $name"; return; fi
    echo "[exp19] ==== $name : $*"; printf '%s\t%s\n' "$name" "$*" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}
B=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 AREDIT_REASSEMBLY=0)
run_one noreasm             "${B[@]}"
run_one noreasm_rows_e_bbox "${B[@]}" RETAIN_ROWS=e RETAIN_SRC_POS=bbox
run_one noreasm_L3_21       "${B[@]}" RETAIN_LAYER_BANDS=3-21
run_one noreasm_m8_s58      "${B[@]}" MATCH_SIM_LO=0.30 MATCH_SIM_HI=0.55 MATCH_LAMBDA=8 MATCH_SCALES=5-8

mkdir -p "$OUT_ROOT/s3free_ref"
for i in ${INDICES//,/ }; do cp -r "$REF"/$(printf '%03d' "$i")_* "$OUT_ROOT/s3free_ref/"; done
grep -E "\"idx\": ($(echo "$INDICES" | sed 's/,/|/g'))," "$REF/results.jsonl" > "$OUT_ROOT/s3free_ref/results.jsonl"

source scripts/env.sh
dirs=(outputs/exp7_gate/ref_copy "$OUT_ROOT"/s3free_ref "$OUT_ROOT"/{noreasm,noreasm_rows_e_bbox,noreasm_L3_21,noreasm_m8_s58})
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" > "$OUT_ROOT/scores.txt" 2>&1
python3 -I tools/eval_cpam.py --no_recon --out "$OUT_ROOT/cpam_metrics.csv" "${dirs[@]:1}" > "$OUT_ROOT/cpam_metrics.txt" 2>&1
echo "[exp19] done: $OUT_ROOT"
