#!/usr/bin/env bash
# Full IMBA benchmark (104 records), single-pass edit1 (scripts/edit1_aredit.sh), scored with the CPAM metrics
# (tools/eval_cpam.py). Foreground records run the refine variant; background records (object=background, 7) skip
# refine in run_cpam_edit.py, so they run the fixed variant.
#
# Usage (repo root, GPU server):
#   bash scripts/full_imba.sh                                   # edit1 defaults (scale 3 change budget 0.25)
#   NAME=edit1_b60 SCALE3_CHANGE_BUDGET=0.6 bash scripts/full_imba.sh
#   any edit1_aredit.sh / edit_cpam.sh variable passes through
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_ROOT="${OUT_ROOT:-outputs/full_imba}"
NAME="${NAME:-edit1}"
DATA="${DATA:-data/CPAM/datasets/final_dataset_IMBA/data.json}"
export TRAJECTORY=0 LIMIT=-1 RETAIN_FILTER= OBJECT_FILTER= SAMPLE_MIX=
mkdir -p "$OUT_ROOT"

ids() {   # fg | bg  -> comma list of data.json rows
    python3 -I - "$DATA" "$1" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); bg = sys.argv[2] == 'bg'
print(','.join(str(i) for i, r in enumerate(d) if (r['object'] == 'background') == bg))
PYEOF
}
OUT="$OUT_ROOT/$NAME"
INDICES="$(ids fg)" VARIANTS=refine OUT_DIR="$OUT" bash scripts/edit1_aredit.sh
INDICES="$(ids bg)" VARIANTS=fixed  OUT_DIR="$OUT" bash scripts/edit1_aredit.sh

source scripts/env.sh
python3 -I tools/eval_cpam.py --data "$DATA" --out "$OUT/cpam_metrics.csv" "$OUT" | tee "$OUT/cpam_metrics.txt"
echo "[full] done: $OUT"
