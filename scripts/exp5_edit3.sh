#!/usr/bin/env bash
# Experiment 5 (edit3): the baseline (docs/EDIT3_BASELINE.md) and one-factor tweaks of its soft retain, on the
# default 5-case set (retain_object=true, 2 dog + 2 cat + 1 other).
#
# Every run is done twice, once per source-row prompt in SRC_PROMPTS (default "null class"): <name>__null, <name>__class.
#   null   row S under Infinity's null prompt
#   class  row S under 'A photo of a <head noun of object_prompt>.' (e.g. 'A photo of a dog.')
#
#   B     baseline: variants base (blend + retain), noretain (blend only), t2i (plain Infinity, same seed)
#   T1    which source keys: SRC_KEYS=object (only the source object, not the whole source image)
#   T2    how much source: SRC_LOGIT=-1.39 (x1/4) / +1.39 (x4)
#   T3    where in the pyramid: RETAIN_SCALES=4-13 (scales 1-3 free: pose) / 1-6 (coarse only)
#   T4    which blocks: RETAIN_LAYERS=3-15 (the edit1 probe band)
#   T5    CFG: RETAIN_ROWS=e (U stays unretained: CFG amplifies the source signal by w)
#   T6    source row prompt = the target text (run once, not per SRC_PROMPTS)
#
# Usage (repo root, GPU server):
#   bash scripts/exp5_edit3.sh                  # everything, then scores + montage + summary tarball
#   PART=B,T2 bash scripts/exp5_edit3.sh        # subsets
#   SRC_PROMPTS=class PART=B bash scripts/exp5_edit3.sh
#   NAMES=dog2_standing LIMIT=-1 SAMPLE_MIX= OUT_ROOT=outputs/exp5_dog bash scripts/exp5_edit3.sh
# A run whose results.jsonl exists is skipped (SKIP_DONE=0 to redo). Download $OUT_ROOT.summary.tar.gz before the
# instance is released (/workspace is not a volume).
set -euo pipefail
cd "$(dirname "$0")/.."

PART="${PART:-B,T1,T2,T3,T4,T5,T6}"
OUT_ROOT="${OUT_ROOT:-outputs/exp5_edit3}"
SKIP_DONE="${SKIP_DONE:-1}"
SCORE="${SCORE:-1}"
SRC_PROMPTS="${SRC_PROMPTS:-null class}"
mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"
[ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"

run_one() {   # name VAR=value ...
    local name="$1"; shift
    local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then echo "[exp5] skip $name (done)"; return; fi
    echo "[exp5] ==== $name : ${*:-<baseline>}"
    printf '%s\t%s\n' "$name" "${*:-baseline}" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit3_baseline.sh
}
has() { [[ ",$PART," == *",$1,"* ]]; }
run_sp() {    # name VAR=value ...: once per source-row prompt
    local name="$1"; shift
    for sp in $SRC_PROMPTS; do run_one "${name}__${sp}" SRC_PROMPT="$sp" "$@"; done
}

has B  && run_sp B_base            VARIANTS=base,noretain,t2i
has T1 && run_sp T1_keys_object    VARIANTS=base SRC_KEYS=object
if has T2; then
    run_sp T2_logit_m139           VARIANTS=base SRC_LOGIT=-1.39
    run_sp T2_logit_p139           VARIANTS=base SRC_LOGIT=1.39
fi
if has T3; then
    run_sp T3_scales_4_13          VARIANTS=base RETAIN_SCALES=4-13
    run_sp T3_scales_1_6           VARIANTS=base RETAIN_SCALES=1-6
fi
has T4 && run_sp T4_layers_3_15    VARIANTS=base RETAIN_LAYERS=3-15
has T5 && run_sp T5_rows_e         VARIANTS=base RETAIN_ROWS=e
has T6 && run_one T6_src_target    VARIANTS=base SRC_PROMPT=target

if [ "$SCORE" = "1" ]; then
    source scripts/env.sh
    dirs=()
    for d in "$OUT_ROOT"/*/; do [ -s "$d/results.jsonl" ] && dirs+=("$d"); done
    if [ "${#dirs[@]}" -gt 0 ]; then
        python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
        python3 -I tools/montage_runs.py --variant base --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
            || echo "[exp5] montage skipped"
        # how much the retain queries read from the source, per scale (mean over records; '-' = retain off)
        python3 -I - "${dirs[@]}" <<'EOF' | tee "$OUT_ROOT/src_mass.txt"
import json, os, sys
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(d, 'results.jsonl'))]
    rows = [r for r in rows if r['variant'] == 'base' and r.get('src_mass')]
    if not rows:
        continue
    n = len(rows[0]['src_mass'])
    cols = []
    for s in range(n):
        v = [r['src_mass'][s] for r in rows if r['src_mass'][s] is not None]
        cols.append(f'{sum(v) / len(v):.2f}' if v else '  - ')
    print(f'{os.path.basename(os.path.normpath(d)):24s} ' + ' '.join(cols))
EOF
    fi
fi

list="$(mktemp)"
( cd "$(dirname "$OUT_ROOT")" && base="$(basename "$OUT_ROOT")" && \
  find "$base" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.txt' -o -name '*.tsv' -o -name '*.png' \) > "$list" && \
  find "$base" -mindepth 2 \( -name '*_edited.png' -o -name 'source.png' -o -name 'mask_input.png' \
       -o -name 'results.jsonl' -o -name 'args.json' \) >> "$list" && \
  tar czf "$base.summary.tar.gz" -T "$list" ) || echo "[exp5] summary tarball failed"
rm -f "$list"
echo "[exp5] done: $OUT_ROOT  (runs.tsv, scores.csv/txt, src_mass.txt, montage*.png); summary: $OUT_ROOT.summary.tar.gz"
