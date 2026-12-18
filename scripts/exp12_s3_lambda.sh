#!/usr/bin/env bash
# Experiment 12: how strongly should scale 3 take the source? edit2 (scripts/edit2_corr.sh: matched-source bias
# lambda 8 at scales 3 and 5-6, none at scale 4) with only the scale 3 strength changed (CORR_LAMBDA_S3). 64 is close
# to copying the matched source bits at scale 3. results.jsonl logs, per scale, p_src_pre (target's own probability
# of the matched source bit) and agree (fraction of sampled bits equal to it).
#
# Same cases as exp7 (INDICES 0,19,17,40,57,37). References: exp7 ref_copy / noreasm (pass 1).
#
#   s3l8    edit2 as is (rerun for the agree log)
#   s3l16   lambda 16 at scale 3
#   s3l32   lambda 32 at scale 3
#   s3l64   lambda 64 at scale 3
#
# Usage (repo root, GPU server): bash scripts/exp12_s3_lambda.sh
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_ROOT="${OUT_ROOT:-outputs/exp12_s3_lambda}"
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
        echo "[exp12] skip $name (done)"; return
    fi
    echo "[exp12] ==== $name : ${*:-defaults}"
    printf '%s\t%s\n' "$name" "${*:-defaults}" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}

BASE=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 AREDIT_REASSEMBLY=0 CORR_FROM="$PASS1")

E2=("${BASE[@]}" CORR_LAMBDA=8 CORR_SCALES=3,5-6)

run_one s3l8  "${E2[@]}"
run_one s3l16 "${E2[@]}" CORR_LAMBDA_S3=16
run_one s3l32 "${E2[@]}" CORR_LAMBDA_S3=32
run_one s3l64 "${E2[@]}" CORR_LAMBDA_S3=64

source scripts/env.sh
dirs=()
for d in "$REF_ROOT"/{ref_copy,noreasm}/ "$OUT_ROOT"/*/; do
    [ -s "$d/results.jsonl" ] && dirs+=("$d")
done
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
python3 -I tools/montage_runs.py --variant refine --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
    || echo "[exp12] montage skipped"
python3 -I - "${dirs[@]}" <<'PYEOF' | tee "$OUT_ROOT/corr_log.txt"
import json, sys, os
print(f'{"run":16s} {"n":>3s} {"sim":>5s}  per scale: target p(matched source bit) before bias / sampled agreement')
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
    avg = lambda vs, k: sum(v.get(k, float('nan')) for v in vs) / len(vs)
    txt = '  '.join(f"s{k + 1}:pre {avg(vs, 'p_src_pre'):.2f} agree {avg(vs, 'agree'):.2f}"
                    for k, vs in sorted(per.items()))
    print(f'{name:16s} {len(c):3d} {sim:5.2f}  {txt}')
PYEOF
echo "[exp12] done: $OUT_ROOT"
