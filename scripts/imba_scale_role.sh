#!/usr/bin/env bash
# Scale-role editing on IMBA (GPU). Options: SAM (needed for METHOD=twin), METHOD=twin|staged, IDS, SEEDS, PICK, DRAFTS_ONLY, PROMPTS,
# SMALL_CHANGE_IDS, COLOUR, SIZE, LIFT, OUT_DIR, OVERWRITE, SET="grow=0.1 look=0". See docs/TWIN_EDIT.md, docs/SCALE_ROLE_EDIT.md.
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
  --sam "${SAM:-}" --method "${METHOD:-twin}" --seeds "${SEEDS:-}" --pick "${PICK:-}" --drafts_only "${DRAFTS_ONLY:-0}" \
  --prompts "${PROMPTS:-}" --small_change_ids "${SMALL_CHANGE_IDS:-}" --colour "${COLOUR:-0.8}" --size "${SIZE:-}" --lift "${LIFT:-}" \
  --overwrite "${OVERWRITE:-0}" ${opts[@]+"${opts[@]}"}
