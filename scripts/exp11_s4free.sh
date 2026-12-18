#!/usr/bin/env bash
# Experiment 11: free scale 4 (6x6, where the head's view forms). In the noreasm base scale 4 still gets soft retain
# (source K/V, RETAIN_SCALE_BANDS 1-13) and, in exp10's corr runs, the correspondence bias (CORR_SCALES 3-6). exp10:
# corr_l8 brings coat colour back (cat_3, dog2) but dog_01's frontal head turns into fur. Is scale 4 the culprit?
#
# Same cases as exp7 (INDICES 0,19,17,40,57,37). References from outputs/exp7_gate and exp10's corr_l8 in the scores.
#
#   s4full           noreasm + no retain at scale 4 (RETAIN_SCALE_BANDS=1-3,5-13), no corr
#   corr_l8_s4free   corr lambda 8 at scales 3,5-6 (none at 4), retain kept
#   corr_l8_s4full   corr lambda 8 at scales 3,5-6, no retain at scale 4
#
# Usage (repo root, GPU server): bash scripts/exp11_s4free.sh
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_ROOT="${OUT_ROOT:-outputs/exp11_s4free}"
REF_ROOT="${REF_ROOT:-outputs/exp7_gate}"
PASS1="${PASS1:-outputs/exp7_gate/noreasm}"   # pass 1 (scale 3 free, no reassembly); scripts/edit2_corr.sh makes one
SKIP_DONE="${SKIP_DONE:-1}"
export INDICES="${INDICES:-0,19,17,40,57,37}"
export TRAJECTORY="${TRAJECTORY:-0}"
export VARIANTS="${VARIANTS:-refine}"

mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"
[ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"

run_one() {   # name VAR=value ...
    local name="$1"; shift
    local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then
        echo "[exp11] skip $name (done)"; return
    fi
    echo "[exp11] ==== $name : ${*:-defaults}"
    printf '%s\t%s\n' "$name" "${*:-defaults}" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}

BASE=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 AREDIT_REASSEMBLY=0 CORR_FROM="$PASS1")

NORE=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 AREDIT_REASSEMBLY=0)
NO_RET4=(RETAIN_SCALE_BANDS=1-3,5-13)

run_one s4full         "${NORE[@]}" "${NO_RET4[@]}"
run_one corr_l8_s4free "${BASE[@]}" CORR_LAMBDA=8 CORR_SCALES=3,5-6
run_one corr_l8_s4full "${BASE[@]}" CORR_LAMBDA=8 CORR_SCALES=3,5-6 "${NO_RET4[@]}"

source scripts/env.sh
dirs=()
for d in "$REF_ROOT"/{ref_copy,noreasm,noreasm_O2s46}/ outputs/exp10_corr_bias/corr_l8/ "$OUT_ROOT"/*/; do
    [ -s "$d/results.jsonl" ] && dirs+=("$d")
done
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
python3 -I tools/montage_runs.py --variant refine --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
    || echo "[exp11] montage skipped"
python3 -I - "${dirs[@]}" <<'PYEOF' | tee "$OUT_ROOT/corr_log.txt"
import json, sys, os
print(f'{"run":16s} {"n":>3s} {"sim":>5s}  per scale: active tokens / mean w / same position')
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(d, 'results.jsonl'))]
    c = [r['corr'] for r in rows if r.get('corr')]
    name = os.path.basename(os.path.normpath(d))
    if not c:
        print(f'{name:16s} {len(rows):3d}   (corr off)'); continue
    sim = sum(x['stats']['sim_mean'] for x in c) / len(c)
    per = {}
    for x in c:
        for s in x['scales']:
            per.setdefault(s['scale'], []).append(s)
    txt = '  '.join(f"s{k + 1}:{sum(v['n_active'] for v in vs) / len(vs):.0f}/"
                    f"{sum(v['mean_w'] for v in vs) / len(vs):.2f}/"
                    f"{sum(v['same_pos'] for v in vs) / len(vs):.2f}" for k, vs in sorted(per.items()))
    print(f'{name:16s} {len(c):3d} {sim:5.2f}  {txt}')
PYEOF
echo "[exp11] done: $OUT_ROOT"
