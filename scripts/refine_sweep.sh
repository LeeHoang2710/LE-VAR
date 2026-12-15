#!/usr/bin/env bash
# Mask refinement from the source mask: probe, then an ablation on the 4 tuning images (15 pose records), retain off.
#
#   bash scripts/refine_sweep.sh                 # everything (~45 min on one A100: probe ~12 min, 6 configs ~5 min each)
#   STEPS=edit,score bash scripts/refine_sweep.sh   # skip the probe (reuses outputs/ca_probe_gen/ca_select.json)
#   NAMES=... SWEEP_DIR=... bash scripts/refine_sweep.sh
#
# Configs (all VARIANTS=refine, RETAIN_START_SCALE=99 = retain off, so only the mask and prompt change):
#   r0_base         current refinement: cue C 'sum' + D, scales 4-7, no prior
#   r1_tokC         cue C = per-token maps on the (block, head) pairs picked by the probe
#   r2_prior        r1 + R starts from blur(M_0); observe from scale 2, apply from scale 4
#   r3_loose        r2 + scales 0-4 blended with the bbox of the refine bound, rebuilt with M at scale 5
#   r4_loose_D      r3 with REFINE_ALPHA=0 (D alone): does cue C help at all?
#   r5_loose_pm     r3 + PROMPT_MASK from scale 8 (target prompt on every token while the mask is refined)
# One run at a time (one run uses ~35 GB). Scores: <SWEEP_DIR>/scores.csv; montages: <SWEEP_DIR>/montage_*.png
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh                      # server python, PYTHONPATH, HF_HOME (installs nothing: scripts/setup.sh)
require_env "${MODEL:-2b}"

STEPS="${STEPS:-probe,edit,score}"
SWEEP_DIR="${SWEEP_DIR:-outputs/refine_sweep}"
PROBE_DIR="${PROBE_DIR:-outputs/ca_probe_gen}"
export NAMES="${NAMES:-dog2_standing,dog_01,giraffe,teddy_1}"
export VARIANTS=refine RETAIN_START_SCALE=99
mkdir -p "${SWEEP_DIR}"

if [[ ",${STEPS}," == *",probe,"* ]]; then
    echo "=== probe -> ${PROBE_DIR}"
    NAMES= OUT_DIR="${PROBE_DIR}" bash scripts/ca_probe.sh 2>&1 | tee "${SWEEP_DIR}/probe.log"
fi

SEL="${PROBE_DIR}/ca_select.json"
if [ -f "${SEL}" ]; then
    CA_MODE=$(python3 -c "import json; print(json.load(open('${SEL}'))['refine_ca_mode'])")
    CA_TOKENS=$(python3 -c "import json; print(json.load(open('${SEL}'))['refine_ca_tokens'])")
    echo "probe selection: mode=${CA_MODE} tokens=${CA_TOKENS} (${SEL})"
else
    echo "no ${SEL}: r1+ use per-token maps on the head noun over blocks 8-23, all heads"
    SEL=""; CA_MODE=token; CA_TOKENS=head
fi
TOK=(REFINE_CA_MODE="${CA_MODE}" REFINE_CA_TOKENS="${CA_TOKENS}" REFINE_CA_SELECT="${SEL}")
PRIOR=(REFINE_PRIOR=0.15 REFINE_OBSERVE_START=2 REFINE_APPLY_START=4 REFINE_BETA=0.05,0.1,0.3,0.4,0.5,0.6)

run() {   # run <name> VAR=value ...
    local name="$1"; shift
    echo "=== ${name}: $*"
    env "$@" OUT_DIR="${SWEEP_DIR}/${name}" bash scripts/edit_cpam.sh 2>&1 | tee "${SWEEP_DIR}/${name}.log" | grep -E "saved|FAILED|Error" || true
}

if [[ ",${STEPS}," == *",edit,"* ]]; then
    run r0_base     X=0
    run r1_tokC     "${TOK[@]}"
    run r2_prior    "${TOK[@]}" "${PRIOR[@]}"
    run r3_loose    "${TOK[@]}" "${PRIOR[@]}" LOOSE_REGION=bbox
    run r4_loose_D  "${TOK[@]}" "${PRIOR[@]}" LOOSE_REGION=bbox REFINE_ALPHA=0
    run r5_loose_pm "${TOK[@]}" "${PRIOR[@]}" LOOSE_REGION=bbox PROMPT_MASK=1 PROMPT_MASK_START=8
fi

if [[ ",${STEPS}," == *",score,"* ]]; then
    RUNS=$(ls -d "${SWEEP_DIR}"/r*_*/ 2>/dev/null | sort)
    python3 -I tools/score_edits.py --out "${SWEEP_DIR}/scores.csv" ${RUNS} \
        | tee "${SWEEP_DIR}/scores.txt"
    python3 -I tools/montage_runs.py --variant refine --out "${SWEEP_DIR}/montage.png" ${RUNS}
fi
echo "done: ${SWEEP_DIR}  (probe: ${PROBE_DIR}/summary.md, auroc_per_scale.png)"
