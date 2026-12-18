#!/usr/bin/env bash
# Experiment 13: per-token scale 3 constraint. exp12 showed a uniform scale 3 bias trades pose for identity
# (lambda_s3 >= 32 copies the source layout back). Here the scale 3 bias is gated per token by the target's own
# mean probability p of the matched source bits (CORR_S3_GATE=token): tokens the target mostly agrees with get
# their remaining disagreeing bits pushed to the source (appearance), tokens it mostly disagrees with (new layout,
# turned view) are left to the target. Per-bit gating is useless: at temperature 0.5 p is ~0 or ~1 per bit.
#
#   tk32_55   lambda_s3 32, token gate 0.55 -> 0.70
#   tk32_65   lambda_s3 32, token gate 0.65 -> 0.80
#   tk64_60   lambda_s3 64, token gate 0.60 -> 0.75
#   tk32_75   lambda_s3 32, token gate 0.75 -> 0.85 (only the most agreeing tokens)
#
# References: exp12 s3l8 (edit2) / s3l32, exp7 ref_copy / noreasm.
# Usage (repo root, GPU server): bash scripts/exp13_s3_token_gate.sh
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_ROOT="${OUT_ROOT:-outputs/exp13_s3_token_gate}"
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
        echo "[exp13] skip $name (done)"; return
    fi
    echo "[exp13] ==== $name : ${*:-defaults}"
    printf '%s\t%s\n' "$name" "${*:-defaults}" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}

BASE=(SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 AREDIT_REASSEMBLY=0 CORR_FROM="$PASS1")

E2=("${BASE[@]}" CORR_LAMBDA=8 CORR_SCALES=3,5-6)

G=("${E2[@]}" CORR_S3_GATE=token)
run_one tk32_55 "${G[@]}" CORR_LAMBDA_S3=32 CORR_S3_GATE_LO=0.55 CORR_S3_GATE_HI=0.70
run_one tk32_65 "${G[@]}" CORR_LAMBDA_S3=32 CORR_S3_GATE_LO=0.65 CORR_S3_GATE_HI=0.80
run_one tk64_60 "${G[@]}" CORR_LAMBDA_S3=64 CORR_S3_GATE_LO=0.60 CORR_S3_GATE_HI=0.75
run_one tk32_75 "${G[@]}" CORR_LAMBDA_S3=32 CORR_S3_GATE_LO=0.75 CORR_S3_GATE_HI=0.85

source scripts/env.sh
dirs=()
for d in "$REF_ROOT"/{ref_copy,noreasm}/ outputs/exp12_s3_lambda/{s3l8,s3l32}/ "$OUT_ROOT"/*/; do
    [ -s "$d/results.jsonl" ] && dirs+=("$d")
done
python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
python3 -I tools/montage_runs.py --variant refine --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
    || echo "[exp13] montage skipped"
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
    txt = '  '.join(f"s{k + 1}:pre {avg(vs, 'p_src_pre'):.2f} agree {avg(vs, 'agree'):.2f} gate {avg(vs, 'gate'):.2f}"
                    for k, vs in sorted(per.items()))
    print(f'{name:16s} {len(c):3d} {sim:5.2f}  {txt}')
PYEOF
echo "[exp13] done: $OUT_ROOT"
