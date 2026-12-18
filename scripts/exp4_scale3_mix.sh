#!/usr/bin/env bash
# Experiment 4: free scale 3 + source statistics (docs/EDIT1_SCALE3_MIX.md). One factor at a time against the
# edit1 defaults (scripts/edit1_aredit.sh), on the default 5-case set (2 dog, 2 cat, 1 other; retain_object=true).
#
#   ref   ref_copy  (edit1 default: scale 3 copied + budget)  -> identity reference
#         ref_free  (SCALE3_KEEP_SOURCE=0)                     -> pose reference; every O run starts from this
#   O1    option 1: bit-fraction matching at scale 3 (SCALE3_MIX=stats)
#   O2    option 2: hidden-state AdaIN at scale 4, statistics rows U vs S (SCALE3_MIX=feat)
#   O12   both
#
# Usage (repo root, GPU server; set up once with scripts/setup.sh):
#   bash scripts/exp4_scale3_mix.sh                      # everything, then scores + montage + summary tarball
#   PART=ref,O1 bash scripts/exp4_scale3_mix.sh          # subsets
#   LIMIT=-1 SAMPLE_MIX= PART=ref,O1 OUT_ROOT=outputs/exp4_full bash scripts/exp4_scale3_mix.sh   # all 42 records
#   COPY_TO=/path/on/a/volume bash scripts/exp4_scale3_mix.sh   # also copy the summary tarball there
#
# A run whose results.jsonl exists is skipped (SKIP_DONE=0 to redo). /workspace is NOT a volume: download
# $OUT_ROOT.summary.tar.gz (or the whole $OUT_ROOT) before the instance is released.
set -euo pipefail
cd "$(dirname "$0")/.."

PART="${PART:-ref,O1,O2,O12}"
OUT_ROOT="${OUT_ROOT:-outputs/exp4_scale3_mix}"
SKIP_DONE="${SKIP_DONE:-1}"
SELFTEST="${SELFTEST:-1}"
SCORE="${SCORE:-1}"
COPY_TO="${COPY_TO:-}"
export TRAJECTORY="${TRAJECTORY:-0}"
export VARIANTS="${VARIANTS:-refine}"

mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"
[ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"

if [ "$SELFTEST" = "1" ]; then
    ( source scripts/env.sh && python3 tools/test_scale3_mix.py ) || { echo "[exp4] self-test failed" >&2; exit 1; }
fi

run_one() {   # name VAR=value ...
    local name="$1"; shift
    local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then
        echo "[exp4] skip $name (done)"; return
    fi
    echo "[exp4] ==== $name : ${*:-<edit1 defaults>}"
    printf '%s\t%s\n' "$name" "${*:-defaults}" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}

has() { [[ ",$PART," == *",$1,"* ]]; }
FREE=(SCALE3_KEEP_SOURCE=0)

if has ref; then
    run_one ref_copy
    run_one ref_free           "${FREE[@]}"
fi

if has O1; then
    run_one O1_stats           "${FREE[@]}" SCALE3_MIX=stats
    run_one O1_stats_a05       "${FREE[@]}" SCALE3_MIX=stats SCALE3_STATS_ALPHA=0.5
    run_one O1_stats_otsu      "${FREE[@]}" SCALE3_MIX=stats SCALE3_OBJ_MODE=otsu
fi

if has O2; then
    run_one O2_feat            "${FREE[@]}" SCALE3_MIX=feat
    run_one O2_feat_mean       "${FREE[@]}" SCALE3_MIX=feat SCALE3_FEAT_MODE=mean
    run_one O2_feat_rows_e     "${FREE[@]}" SCALE3_MIX=feat SCALE3_FEAT_ROWS=e
    run_one O2_feat_s4_5       "${FREE[@]}" SCALE3_MIX=feat SCALE3_FEAT_SCALES=4-5
    run_one O2_feat_all_layers "${FREE[@]}" SCALE3_MIX=feat SCALE3_FEAT_LAYERS=
fi

if has O12; then
    run_one O12_both           "${FREE[@]}" SCALE3_MIX=both
fi

if [ "$SCORE" = "1" ]; then
    source scripts/env.sh
    dirs=()
    for d in "$OUT_ROOT"/*/; do [ -s "$d/results.jsonl" ] && dirs+=("$d"); done
    if [ "${#dirs[@]}" -gt 0 ]; then
        python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
        python3 -I tools/montage_runs.py --variant refine --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
            || echo "[exp4] montage skipped"
        # what the two options did, per run: bits flipped at scale 3 (O1), relative hidden-state shift (O2)
        python3 -I - "${dirs[@]}" <<'EOF' | tee "$OUT_ROOT/scale3_log.txt"
import json, sys, os
print(f'{"run":22s} {"n":>3s} {"O3":>5s} {"M0":>5s} {"flip%":>6s} {"gap0":>6s} {"gap1":>6s} {"featshift":>9s}')
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(d, 'results.jsonl'))]
    s3 = [r['scale3'] for r in rows if r.get('scale3')]
    name = os.path.basename(os.path.normpath(d))
    if not s3:
        print(f'{name:22s} {len(rows):3d}   (scale3_mix off)'); continue
    m = lambda k: sum(x.get(k, 0) for x in s3) / len(s3)
    flip = sum(x.get('flips', 0) for x in s3) / max(sum(x.get('n_bits_obj', 0) for x in s3), 1)
    fs = [f['rel_shift'] for x in s3 for f in x.get('feat', [])]
    print(f'{name:22s} {len(s3):3d} {m("n_obj3"):5.1f} {m("n_src3"):5.1f} {100 * flip:6.1f} '
          f'{m("frac_gap_before"):6.3f} {m("frac_gap_after"):6.3f} '
          f'{(sum(fs) / len(fs) if fs else float("nan")):9.3f}')
EOF
    fi
fi

# small archive for a quick download: tables, montage, edited images and the scale 3 object masks
list="$(mktemp)"
( cd "$(dirname "$OUT_ROOT")" && base="$(basename "$OUT_ROOT")" && \
  find "$base" -maxdepth 1 -type f \( -name '*.csv' -o -name '*.txt' -o -name '*.tsv' -o -name '*.png' \) > "$list" && \
  find "$base" -mindepth 2 \( -name 'refine_edited.png' -o -name 'refine_scale3_obj.png' -o -name 'refine_mask_obj.png' \
       -o -name 'source.png' -o -name 'results.jsonl' -o -name 'args.json' \) >> "$list" && \
  tar czf "$base.summary.tar.gz" -T "$list" ) || echo "[exp4] summary tarball failed"
rm -f "$list"
echo "[exp4] summary: $OUT_ROOT.summary.tar.gz"
if [ -n "$COPY_TO" ]; then
    mkdir -p "$COPY_TO" && cp "$OUT_ROOT.summary.tar.gz" "$COPY_TO/" && echo "[exp4] copied to $COPY_TO"
fi

echo
echo "[exp4] done: $OUT_ROOT  (runs.tsv, scores.csv, scores.txt, scale3_log.txt, montage.png)"
