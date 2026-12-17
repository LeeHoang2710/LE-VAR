#!/usr/bin/env bash
# Experiment 3: edit1 tweak sweep (docs/EDIT1_TWEAKS.md). One factor at a time against the edit1 defaults
# (scripts/edit1_aredit.sh), on the default 5-case set (2 dog, 2 cat, 1 other; retain_object=true foreground).
#
#   base  edit1 defaults (reference for every part)
#   E1    retain source positions with RoPE kept: box-mapped positions and/or near-key exclusion
#   E2    vacated region M_0 \ T: null prompt there and/or source-background K/V
#   E3    retain scale band (drop the copied scales 1-2)
#   E4    scale 3 change budget
#   E5    keep/edit rule of the bit test x threshold tau
#   E6    retain on row E only (CFG amplifies identity)
#   E7    mask cue: mix the prompt-contrast cue D back in
#
# Usage (repo root, GPU server; set up once with scripts/setup.sh):
#   bash scripts/exp3_tweaks.sh                       # all parts, then score
#   PART=base,E2,E3,E4,E7 bash scripts/exp3_tweaks.sh # existing-flag parts only
#   PART=E5 TAUS_UNCOND=0.05,0.1 bash scripts/exp3_tweaks.sh
#   LIMIT=-1 PART=base,E5 OUT_ROOT=outputs/exp3_full bash scripts/exp3_tweaks.sh   # all 42 retain/fg records
#
# Every run goes to $OUT_ROOT/<name>/; a run whose results.jsonl already exists is skipped (SKIP_DONE=0 to redo).
# At the end: tools/score_edits.py -> $OUT_ROOT/scores.csv (gain, dino_id, bg_out, ghost, ghost_rel, ...) and
# tools/check_refine_cue.py (is cue C flat?).
set -euo pipefail
cd "$(dirname "$0")/.."

PART="${PART:-base,E1,E2,E3,E4,E5,E6,E7}"
OUT_ROOT="${OUT_ROOT:-outputs/exp3_tweaks}"
SKIP_DONE="${SKIP_DONE:-1}"
SELFTEST="${SELFTEST:-1}"
SCORE="${SCORE:-1}"
TAUS_SRC="${TAUS_SRC:-0.1,0.3}"            # E5 'src' (0.2 = base)
TAUS_UNCOND="${TAUS_UNCOND:-0.05,0.1,0.2}" # E5 'uncond': p_U and p_E share the prefix, so drops are smaller
TAUS_CFG="${TAUS_CFG:-0.2,0.3,0.4}"        # E5 'cfg': CFG w=4 + temperature 0.5 sharpen p_cfg, so drops are larger
export TRAJECTORY="${TRAJECTORY:-0}"
export VARIANTS="${VARIANTS:-refine}"

mkdir -p "$OUT_ROOT"
RUNS_TSV="$OUT_ROOT/runs.tsv"
[ -f "$RUNS_TSV" ] || printf 'name\tsettings\n' > "$RUNS_TSV"

if [ "$SELFTEST" = "1" ]; then
    ( source scripts/env.sh && python3 tools/test_edit1_tweaks.py ) || { echo "[exp3] self-test failed" >&2; exit 1; }
fi

run_one() {   # name VAR=value ...
    local name="$1"; shift
    local out="$OUT_ROOT/$name"
    if [ "$SKIP_DONE" = "1" ] && [ -s "$out/results.jsonl" ]; then
        echo "[exp3] skip $name (done)"; return
    fi
    echo "[exp3] ==== $name : ${*:-<edit1 defaults>}"
    printf '%s\t%s\n' "$name" "${*:-defaults}" >> "$RUNS_TSV"
    env "$@" OUT_DIR="$out" bash scripts/edit1_aredit.sh
}

has() { [[ ",$PART," == *",$1,"* ]]; }

has base && run_one base

if has E1; then
    run_one E1_bbox          RETAIN_SRC_POS=bbox
    run_one E1_excl005       RETAIN_SRC_EXCLUDE=0.05
    run_one E1_excl010       RETAIN_SRC_EXCLUDE=0.1
    run_one E1_bbox_excl005  RETAIN_SRC_POS=bbox RETAIN_SRC_EXCLUDE=0.05
fi

if has E2; then
    # PROMPT_MASK_START=4 (zero-based = scale 5): keep the full target prompt while the pose forms (scale 4 loose)
    run_one E2_promptmask    PROMPT_MASK=1 PROMPT_MASK_START=4
    run_one E2_vacate_soft   VACATE_BG_KV=1 VACATE_MODE=soft
    run_one E2_both          PROMPT_MASK=1 PROMPT_MASK_START=4 VACATE_BG_KV=1 VACATE_MODE=soft
fi

if has E3; then
    run_one E3_band3_13      RETAIN_SCALE_BANDS=3-13
    run_one E3_band4_13      RETAIN_SCALE_BANDS=4-13
fi

if has E4; then
    run_one E4_budget000     SCALE3_CHANGE_BUDGET=0
    run_one E4_budget015     SCALE3_CHANGE_BUDGET=0.15
    run_one E4_budget040     SCALE3_CHANGE_BUDGET=0.4
fi

if has E5; then
    for t in ${TAUS_SRC//,/ };    do run_one "E5_src_t${t}"    AREDIT_RULE=src    AREDIT_BIT_THRESH="$t"; done
    for t in ${TAUS_UNCOND//,/ }; do run_one "E5_uncond_t${t}" AREDIT_RULE=uncond AREDIT_BIT_THRESH="$t"; done
    for t in ${TAUS_CFG//,/ };    do run_one "E5_cfg_t${t}"    AREDIT_RULE=cfg    AREDIT_BIT_THRESH="$t"; done
fi

if has E6; then
    run_one E6_rows_e        RETAIN_ROWS=e
fi

if has E7; then
    run_one E7_alpha05       REFINE_ALPHA=0.5
fi

if [ "$SCORE" = "1" ]; then
    source scripts/env.sh
    dirs=()
    for d in "$OUT_ROOT"/*/; do [ -s "$d/results.jsonl" ] && dirs+=("$d"); done
    if [ "${#dirs[@]}" -gt 0 ]; then
        python3 -I tools/score_edits.py --out "$OUT_ROOT/scores.csv" "${dirs[@]}" | tee "$OUT_ROOT/scores.txt"
        python3 -I tools/check_refine_cue.py "${dirs[@]}" | tee "$OUT_ROOT/refine_cue.txt"
        python3 -I tools/montage_runs.py --variant refine --out "$OUT_ROOT/montage.png" "${dirs[@]}" \
            || echo "[exp3] montage skipped"
    fi
fi

echo
echo "[exp3] done: $OUT_ROOT  (runs.tsv, scores.csv, scores.txt, refine_cue.txt, montage.png)"
