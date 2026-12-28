#!/usr/bin/env bash
# edit4 experiment (docs/EDIT4_MATCH.md, "Guide"): does correcting the object's bits at the coarse scales bring the
# identity back without losing the pose? Every run has the same pose pass, soft retain and background restoration;
# only the bits inside the object change.
#
#   A_current   best edit3 setting: 50% source at scale 3
#   B_source    guide = the source image, scales 3-6, bits recomputed against the current edit
#   C_box       guide = the source object moved to the new object's box, scales 3-6
#   B_strong    B with weights 0.8,0.8,0.7,0.6
#   C_strong    C with weights 0.8,0.8,0.7,0.6
# With a weight <= 0.5 the guide weakens the prompt's bits but never overrules them; the strong runs do overrule them.
#
# Usage (repo root, GPU server; set up once with scripts/setup.sh, this script installs nothing):
#   bash scripts/edit4_guide.sh                               # self-tests, all runs, scores, montage, tarball
#   PART=A,C INDICES=0 bash scripts/edit4_guide.sh            # A_current, C_box and C_strong on one case
#   PART=S bash scripts/edit4_guide.sh                        # only the matching probe with the source-to-itself check
#   GUIDE_SCALES=3-5 GUIDE_WEIGHTS=0.8 PART=C OUT_ROOT=outputs/x bash scripts/edit4_guide.sh   # own weights: no *_strong
#   OUT_ROOT=outputs/edit4_breed bash scripts/edit4_guide.sh --data_file data_breed.json   # extra runner options
#
# A finished run is skipped (SKIP_DONE=0 to redo it). Download $OUT_ROOT.summary.tar.gz before the server is released.
set -euo pipefail
cd "$(dirname "$0")/.."

PART="${PART:-A,B,C}"
OUT_ROOT="${OUT_ROOT:-outputs/edit4_guide}"
INDICES="${INDICES:-0,3,10,19,40,43}"
SKIP_DONE="${SKIP_DONE:-1}"
SCORE="${SCORE:-1}"
STRONG="0.8,0.8,0.7,0.6"
OWN_WEIGHTS="${GUIDE_WEIGHTS:-}"

( source scripts/env.sh && python3 tools/test_edit4_match.py && python3 tools/test_edit4_guide.py )

mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"
[ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"
n_cases="$(tr ',' '\n' <<< "$INDICES" | grep -c '[0-9]')"
incomplete=()

# docs/RESEARCH_LOG_2026-12-23.md, 7.3
export VARIANTS=restore_retain
export KEEP_SCALES="${KEEP_SCALES:-2}" SRC_MIX="${SRC_MIX:-0.5}" SRC_MIX_MODE="${SRC_MIX_MODE:-lerp}"
export SRC_KEYS="${SRC_KEYS:-object}" RETAIN_SCALES="${RETAIN_SCALES:-5-8}" SRC_POS="${SRC_POS:-box}"
export SRC_EXCLUDE="${SRC_EXCLUDE:-0.05}"

n_done() { if [ -f "$1/results.jsonl" ]; then wc -l < "$1/results.jsonl" | tr -d ' '; else echo 0; fi; }
has() { [[ ",$PART," == *",$1,"* ]]; }
run_one() {   # name VAR=value ... (extra runner options in EXTRA)
    local name="$1"; shift
    local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ "$(n_done "$out")" -ge "$n_cases" ]; then echo "[edit4] skip $name (done)"; return; fi
    [ "$SKIP_DONE" = "1" ] || rm -f "$out/results.jsonl"
    echo "[edit4] ==== $name : $*"
    printf '%s\t%s\n' "$name" "$*" >> "$RUNS_TSV"
    env "$@" ONLY_IDX="$INDICES" OVERWRITE="$((1 - SKIP_DONE))" OUT_DIR="$out" \
        bash scripts/edit3_restore.sh ${EXTRA[@]+"${EXTRA[@]}"}
    [ "$(n_done "$out")" -ge "$n_cases" ] || incomplete+=("$name")
}
EXTRA=("$@")

if has A; then run_one A_current GUIDE=none; fi
if has B; then run_one B_source GUIDE=source; fi
if has C; then run_one C_box GUIDE=box; fi
if [ -z "$OWN_WEIGHTS" ]; then
    if has B; then run_one B_strong GUIDE=source GUIDE_WEIGHTS="$STRONG"; fi
    if has C; then run_one C_strong GUIDE=box GUIDE_WEIGHTS="$STRONG"; fi
fi
if has S; then INDICES="$INDICES" OUT_DIR="$OUT_ROOT/match_probe" bash scripts/match_probe.sh ${EXTRA[@]+"${EXTRA[@]}"}; fi

dirs=()
for name in A_current B_source C_box B_strong C_strong; do
    if [ -s "$OUT_ROOT/$name/results.jsonl" ]; then dirs+=("$OUT_ROOT/$name"); fi
done
if [ "${#dirs[@]}" -gt 0 ]; then
    source scripts/env.sh
    python3 -I tools/montage_runs.py --variant restore_retain --per_image 0 --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
        || echo "[edit4] montage failed"
    if [ "$SCORE" = "1" ]; then
        python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt" \
            || echo "[edit4] scoring failed"
    fi
fi

list="$(mktemp)"
( cd "$(dirname "$OUT_ROOT")" && base="$(basename "$OUT_ROOT")" && \
  find "$base" -maxdepth 1 -type f > "$list" && \
  find "$base" -mindepth 2 \( -name '*_edited.png' -o -name '*_guide.png' -o -name '*_pass1.png' -o -name 'source.png' \
       -o -name 'match_*.png' -o -name '*.jsonl' -o -name 'args.json' \) >> "$list" && \
  tar czf "$base.summary.tar.gz" -T "$list" ) || echo "[edit4] summary tarball failed"
rm -f "$list"
echo "[edit4] done: $OUT_ROOT (montage.png, scores.txt); summary: $OUT_ROOT.summary.tar.gz"
if [ "${#incomplete[@]}" -gt 0 ]; then
    echo "[edit4] INCOMPLETE runs (see the tracebacks above): ${incomplete[*]}" >&2
    exit 1
fi
