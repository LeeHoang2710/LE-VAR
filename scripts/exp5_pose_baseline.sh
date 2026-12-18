#!/usr/bin/env bash
# Experiment 5: does any setting actually give the target pose? (follow-up to exp4, docs/EDIT1_SCALE3_MIX.md)
# In exp4, ref_free (SCALE3_KEEP_SOURCE=0) did not make the dogs sit: scale 3 still ran AREdit reassembly
# (source bit kept where drop <= tau) and scales 4-6 reassemble inside T. This ladder removes them one at a time,
# on the same 5-case set, so the pose end of the trade-off is measured before any identity fix is tried again.
#
#   s3_full      scale 3 fully free inside the loose canvas (AREDIT_START_SCALE=3, 0-based: reassembly from scale 4)
#   s34_full     scales 3-4 free (reassembly from scale 5)
#   noreasm      no AREdit reassembly at any scale (pose upper bound)
#   noreasm_k2   + KEEP_SCALES=2: scale 2 (2x2) also freed in the loose canvas, only scale 1 copied
#
# Usage (repo root, GPU server): bash scripts/exp5_pose_baseline.sh
# References ref_copy / ref_free are read from outputs/exp4_scale3_mix (REF_ROOT) for the scores and montage.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_ROOT="${OUT_ROOT:-outputs/exp5_pose_baseline}"
REF_ROOT="${REF_ROOT:-outputs/exp4_scale3_mix}"
SKIP_DONE="${SKIP_DONE:-1}"
export TRAJECTORY="${TRAJECTORY:-0}"
export VARIANTS="${VARIANTS:-refine}"

mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"
[ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"

run_one() {   # name VAR=value ...
    local name="$1"; shift
    local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then
        echo "[exp5] skip $name (done)"; return
    fi
    echo "[exp5] ==== $name : $*"
    printf '%s\t%s\n' "$name" "$*" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}

FREE=(SCALE3_KEEP_SOURCE=0)
run_one s3_full    "${FREE[@]}" AREDIT_START_SCALE=3
run_one s34_full   "${FREE[@]}" AREDIT_START_SCALE=4
run_one noreasm    "${FREE[@]}" AREDIT_REASSEMBLY=0
run_one noreasm_k2 "${FREE[@]}" AREDIT_REASSEMBLY=0 KEEP_SCALES=2

source scripts/env.sh
dirs=()
for d in "$REF_ROOT/ref_copy" "$REF_ROOT/ref_free" "$OUT_ROOT"/*/; do [ -s "$d/results.jsonl" ] && dirs+=("$d"); done
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
python3 -I tools/montage_runs.py --variant refine --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
    || echo "[exp5] montage skipped"
echo "[exp5] done: $OUT_ROOT"
