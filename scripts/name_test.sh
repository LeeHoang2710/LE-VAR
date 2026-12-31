#!/usr/bin/env bash
# Name test (docs/EDIT10_NAMES.md): the best edit3 setting with the animal named in no prompt, in the target prompt, or
# in both the target and the source prompt. 3 cases x 3 settings x 3 seeds = 27 images; the model loads once.
#
# Usage (repo root, GPU server; set up once with scripts/setup.sh, this script installs nothing):
#   bash scripts/name_test.sh                                       # outputs/edit10_names/names.png
#   CASES=dog SEEDS=0 OUT_DIR=outputs/names_quick bash scripts/name_test.sh
# Finished images are kept: run the same command again to continue. SCORE=0 skips DINOv2.
set -euo pipefail
cd "$(dirname "$0")/.."
export OUT_DIR="${OUT_DIR:-outputs/edit10_names}"
source scripts/env.sh
python3 tools/test_name_test.py

mkdir -p "$OUT_DIR"
RECORDS="$(cd "$OUT_DIR" && pwd)/records.json"
NEW="$(mktemp)"
trap 'rm -f "$NEW"' EXIT
n="$(python3 tools/name_test.py records --out "$NEW" --cases "${CASES:-dog,shiba,bird}" --seeds "${SEEDS:-0,1,2}")"
if [ -f "$RECORDS" ] && ! cmp -s "$NEW" "$RECORDS"; then
    echo "[names] $OUT_DIR holds a run with other cases or seeds: choose another OUT_DIR" >&2; exit 1
fi
cp "$NEW" "$RECORDS"

# docs/CONCLUSION_COPY2_MIX3_RETAIN.md, section 2. Seed and source prompt come from the records.
export VARIANTS=restore_retain KEEP_SCALES=2 SRC_MIX=0.5 SRC_MIX_MODE=lerp SRC_KEYS=object RETAIN_SCALES=5-8
export SRC_POS=box SRC_EXCLUDE=0.05 SAMPLE_MIX=""
ONLY_IDX="$(seq -s, 0 $((n - 1)))" bash scripts/edit3_restore.sh --data_file "$RECORDS" "$@"

if [ "${SCORE:-1}" = "1" ]; then
    python3 -I tools/score_edits.py --out "$OUT_DIR/scores.csv" "$OUT_DIR" > "$OUT_DIR/scores.txt" \
        || echo "[names] scoring failed, the sheet has no DINOv2 numbers"
fi
python3 tools/name_test.py sheet --records "$RECORDS" --run "$OUT_DIR" --scores "$OUT_DIR/scores.csv"

tar czf "$OUT_DIR.summary.tar.gz" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "[names] sheet: $OUT_DIR/names.png; download $OUT_DIR.summary.tar.gz before the server is released"
done_n="$(find "$OUT_DIR" -name 'restore_retain_edited.png' | wc -l | tr -d ' ')"
if [ "$done_n" -lt "$n" ]; then echo "[names] INCOMPLETE: $done_n of $n images, see the tracebacks above" >&2; exit 1; fi
