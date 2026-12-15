#!/usr/bin/env bash
# Run the editor on the CPAM dataset as one named run: log + outputs in outputs/<RUN_NAME>/, packed as a tarball.
# Installs and downloads nothing: run scripts/setup.sh once per instance first (this script checks it was done).
#
#   tmux new -s edit                                  # keeps running if SSH drops
#   bash scripts/run_edit.sh                          # all records (fixed + refine)
#   LIMIT=5 bash scripts/run_edit.sh                  # quick check on 5 records
#   NAMES=dog2_standing VARIANTS=refine RUN_NAME=sweep_a REFINE_BOUND=0.2 bash scripts/run_edit.sh
#   Any variable of scripts/edit_cpam.sh (CFG, BLEND_START_SCALE, REFINE_*, RETAIN_*, ...) can be set the same way.
#   PACK=0: no tarball.
#
# Back on your machine:  scp -P <PORT> root@<HOST>:/workspace/LE-VAR/outputs/<RUN_NAME>.tar.gz .
#
# Outputs: outputs/<RUN_NAME>/<idx>_<stem>/
#     source.png recon.png mask_input.png
#     <variant>_edited.png  <variant>_mask_pred.png  <variant>_grid.png  <variant>_maps.png  <variant>_maps.npz
#   outputs/<RUN_NAME>/results.jsonl, args.json, run.log;   outputs/<RUN_NAME>.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

MODEL="${MODEL:-2b}"
METHOD="${METHOD:-c2f}"
RUN_NAME="${RUN_NAME:-${METHOD}_${MODEL}_$(date +%Y%m%d_%H%M%S)}"
DATA_ROOT="${DATA_ROOT:-data/CPAM/datasets/final_dataset_IMBA}"
PACK="${PACK:-1}"
log() { echo -e "\n[run_edit] $*"; }

require_env "${MODEL}"
if [ ! -f "${DATA_ROOT}/data.json" ]; then
    echo "dataset not found at ${DATA_ROOT}: see the rsync line in scripts/setup.sh" >&2
    exit 1
fi
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

OUT_DIR="outputs/${RUN_NAME}"
mkdir -p "${OUT_DIR}"
log "running ${METHOD} (${MODEL}) -> ${OUT_DIR}"
set +e
MODEL="${MODEL}" METHOD="${METHOD}" DATA_ROOT="${DATA_ROOT}" OUT_DIR="${OUT_DIR}" \
    bash scripts/edit_cpam.sh 2>&1 | tee "${OUT_DIR}/run.log"
status=${PIPESTATUS[0]}
set -e

n_ok=$(grep -c '"variant"' "${OUT_DIR}/results.jsonl" 2>/dev/null || true)
n_fail=$(grep -c 'FAILED record' "${OUT_DIR}/run.log" 2>/dev/null || true)
log "finished with status ${status}: ${n_ok:-0} outputs, ${n_fail:-0} failed records (see ${OUT_DIR}/run.log)"

if [ "${PACK}" = "1" ]; then
    tar -czf "outputs/${RUN_NAME}.tar.gz" -C outputs "${RUN_NAME}"
    log "packed: $(pwd)/outputs/${RUN_NAME}.tar.gz ($(du -h "outputs/${RUN_NAME}.tar.gz" | cut -f1))"
    echo "  scp -P <PORT> root@<HOST>:$(pwd)/outputs/${RUN_NAME}.tar.gz ."
fi
exit "${status}"
