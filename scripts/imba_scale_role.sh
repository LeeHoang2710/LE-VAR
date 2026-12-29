#!/usr/bin/env bash
# Scale-role editing on IMBA (GPU). Options: OUT_DIR, IDS, OVERWRITE, SET="grow=0.1 alpha_identity=0"
set -euo pipefail
cd "$(dirname "$0")/.."
VENV_DIR="${VENV:-/venv/main}"
if [ -f "${VENV_DIR}/bin/activate" ]; then source "${VENV_DIR}/bin/activate"; fi
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
DATA_ROOT="${DATA_ROOT:-data/IMBA/final_dataset_IMBA}"
for cand in datasets/final_dataset_IMBA /workspace/LE-VAR/data/IMBA/final_dataset_IMBA \
            /workspace/LE-VAR/datasets/final_dataset_IMBA; do
  if [ ! -f "${DATA_ROOT}/data.json" ] && [ -f "${cand}/data.json" ]; then DATA_ROOT="${cand}"; fi
done
opts=()
for kv in ${SET:-}; do opts+=(--set "${kv}"); done
"${PYTHON:-python3}" tools/run_imba_scale_role.py \
  --weights "${WEIGHTS_DIR:-weights}" --data_root "${DATA_ROOT}" \
  --out_dir "${OUT_DIR:-outputs/imba_scale_role}" --ids "${IDS:-}" \
  --overwrite "${OVERWRITE:-0}" ${opts[@]+"${opts[@]}"}
