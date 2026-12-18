#!/usr/bin/env bash
# Experiment 10: two-pass correspondence-aligned source bias (docs/EDIT1_SCALE3_MIX.md, after exp9).
# exp5-exp9: every way of putting the source back (bits at the same position, AdaIN over the object or its overlap
# with M_0) fights the target where the part moved or changed view. Here the source votes through a DINOv2 match:
# pass 1 = outputs/exp7_gate/noreasm (scale 3 free, no reassembly: new pose, clean head); each of its object
# patches is matched to a source object patch (tools/check_correspondence.py checked the matches: head -> head,
# legs -> legs). Pass 2 re-runs the same setting with logits + lambda * w * onehot(source bit of the matched source
# token) on pass 1's object tokens; w = match confidence (sim 0.55 -> 0, 0.75 -> 1).
#
# Same cases as exp7 (INDICES 0,19,17,40,57,37). References from outputs/exp7_gate in the scores.
#
#   corr_l1         lambda 1, scales 3-6
#   corr_l3         lambda 3, scales 3-6
#   corr_l8         lambda 8, scales 3-6
#   corr_l3_s3_10   lambda 3, scales 3-10
#
# Usage (repo root, GPU server): bash scripts/exp10_corr_bias.sh
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_ROOT="${OUT_ROOT:-outputs/exp10_corr_bias}"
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
        echo "[exp10] skip $name (done)"; return
    fi
    echo "[exp10] ==== $name : ${*:-defaults}"
    printf '%s\t%s\n' "$name" "${*:-defaults}" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}

BASE=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 AREDIT_REASSEMBLY=0 CORR_FROM="$PASS1")

run_one corr_l1       "${BASE[@]}" CORR_LAMBDA=1
run_one corr_l3       "${BASE[@]}" CORR_LAMBDA=3
run_one corr_l8       "${BASE[@]}" CORR_LAMBDA=8
run_one corr_l3_s3_10 "${BASE[@]}" CORR_LAMBDA=3 CORR_SCALES=3-10

source scripts/env.sh
dirs=()
for d in "$REF_ROOT"/{ref_copy,gate,noreasm,noreasm_O2s46}/ "$OUT_ROOT"/*/; do
    [ -s "$d/results.jsonl" ] && dirs+=("$d")
done
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
python3 -I tools/montage_runs.py --variant refine --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
    || echo "[exp10] montage skipped"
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
echo "[exp10] done: $OUT_ROOT"
