#!/usr/bin/env bash
# edit11 (docs/EDIT11_TRANSPORT.md): the source object's own bits, moved to the new pose, on top of the edit10 baseline.
#   bash scripts/edit11_transport.sh                    # dog, Shiba, bird; seed 0
#   SEEDS=0,1,2 RUNS=base,inf_8-13_w1 OUT_DIR=outputs/x bash scripts/edit11_transport.sh
# RECORDS=file.json: these records (fields of data.json + case, seed) instead of CASES x SEEDS.
# SETTING=1_current: the dataset's own prompt, without the animal's name (control).
set -euo pipefail
cd "$(dirname "$0")/.."
export OUT_DIR="${OUT_DIR:-outputs/edit11_transport}"
source scripts/env.sh
mkdir -p "$OUT_DIR"
REC="$(cd "$OUT_DIR" && pwd)/records.json"
if [ -n "${RECORDS:-}" ]; then cp "$RECORDS" "$REC"; else
python3 - "$REC" "${CASES:-dog,shiba,bird}" "${SEEDS:-0}" "${SETTING:-3_name_both}" <<'PY'
import json, sys
sys.path.insert(0, 'tools')
from name_test import build_records
r = build_records(sys.argv[2].split(','), [int(s) for s in sys.argv[3].split(',')])
json.dump([x for x in r if x['setting'] == sys.argv[4]], open(sys.argv[1], 'w'), indent=1)
PY
fi
export KEEP_SCALES=2 SRC_MIX=0.5 SRC_MIX_MODE=lerp SRC_KEYS=object RETAIN_SCALES=5-8 SRC_POS=box SRC_EXCLUDE=0.05
export BLEND_REGION=dilate BLEND_PAD=0.3 SCRIPT="${TOOL:-tools/run_edit11_transport.py}"
exec bash scripts/edit3_baseline.sh --data_file "$REC" ${RUNS:+--runs "$RUNS"} "$@"
