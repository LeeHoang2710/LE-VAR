#!/usr/bin/env bash
# Ablation sweep for "edits come out as a copy of the source": same records, several settings, one summary.
# Run on the server after scripts/setup.sh (once per instance):
#   LIMIT=20 bash scripts/sweep_edit.sh                 # first 20 records (mixed kinds)
#   NAMES=dog2_standing,apples bash scripts/sweep_edit.sh
#   CONFIGS="hard cfg_early late3" bash scripts/sweep_edit.sh
# Each config -> outputs/sweep_<TAG>_<config>/, then tools/summarize_edits.py over all of them.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
require_env "${MODEL:-2b}"
TAG="${TAG:-$(date +%m%d_%H%M)}"
CONFIGS="${CONFIGS:-hard cfg_early late2 late3 noblend}"
export LIMIT="${LIMIT:-20}" NAMES="${NAMES:-}" VARIANTS="${VARIANTS:-fixed}" PACK=0

run() {   # run <config> [VAR=value ...]
    local name="$1"; shift
    echo -e "\n######## ${name}: $*"
    env "$@" RUN_NAME="sweep_${TAG}_${name}" bash scripts/run_edit.sh || true
}
for c in ${CONFIGS}; do
    case "${c}" in
        hard)      run hard      ;;                                  # hard blend from scale 0 (default)
        cfg_early) run cfg_early CFG=7,7,7,7,6,5,4,4,4,4,4,4,4 ;;    # stronger prompt where layout is set
        late2)     run late2     BLEND_START_SCALE=2 ;;              # scales 0-1 free of source context
        late3)     run late3     BLEND_START_SCALE=3 ;;              # scales 0-2 free
        late4)     run late4     BLEND_START_SCALE=4 ;;
        noretain)  run noretain  RETAIN_START_SCALE=99 ;;           # is retain pulling it back?
        noblend)   run noblend   BLEND_BG=0 ;;                       # upper bound on prompt following
        *) echo "unknown config ${c}" >&2 ;;
    esac
done
python3 tools/summarize_edits.py outputs/sweep_${TAG}_*/ | tee "outputs/sweep_${TAG}_summary.txt"
tar -czf "outputs/sweep_${TAG}.tar.gz" -C outputs $(cd outputs && ls -d sweep_${TAG}_*)
echo "packed: $(pwd)/outputs/sweep_${TAG}.tar.gz"
