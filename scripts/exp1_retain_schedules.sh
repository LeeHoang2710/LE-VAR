#!/usr/bin/env bash
# Experiment 1: retain schedule sweeps on 5 different objects (dog, cat, bird, giraffe, teddy).
#
#   PART=1B  : layer-position schedules at retain scales 6-13 (1-based scale band "6-13")
#              schedules: none, all 0-31, 0-7, 8-15, 16-23, 24-31, clean 3-13, noisy 14-22,
#                         3-13 + 23-26, monotonic 14-31
#   PART=1C  : scale schedules (1-based) using BEST_LAYER_BANDS from 1B:
#              BEST_LAYER_BANDS=3-13 PART=1C bash scripts/exp1_retain_schedules.sh
#              scale bands: 5-6, 6-6, 6-8, 7-8, 9-10, 11-13, 6-13
#   PART=all : run 1B then 1C (requires BEST_LAYER_BANDS)
#
# Usage:
#   PART=1B bash scripts/exp1_retain_schedules.sh
#   BEST_LAYER_BANDS=3-13 PART=1C bash scripts/exp1_retain_schedules.sh
#
# After a part finishes, score all runs:
#   source scripts/env.sh
#   python3 tools/score_edits.py --out outputs/exp1_retain_schedules/1B/scores.csv \
#       outputs/exp1_retain_schedules/1B/*/
set -euo pipefail
cd "$(dirname "$0")/.."

PART="${PART:-1B}"
OUT_ROOT="${OUT_ROOT:-outputs/exp1_retain_schedules}"
OBJECTS="${OBJECTS:-dog2_standing,cat_3,bird,giraffe,teddy_1}"
BEST_LAYER_BANDS="${BEST_LAYER_BANDS:-}"

run_one() {   # name layer_bands scale_bands(1-based)
    local name="$1" lb="$2" sb="$3"
    local out="$OUT_ROOT/$PART/$name"
    echo "[exp1] $PART/$name  layers=${lb:-<all/default>} scales=${sb:-<start>}"
    printf '%s\t%s\t%s\n' "$name" "${lb:-}" "${sb:-}" >> "$OUT_ROOT/$PART/schedules.tsv"
    PER_IMAGE=1 \
    NAMES="$OBJECTS" \
    SAMPLE_MIX= \
    LIMIT=-1 \
    RETAIN_FILTER=true \
    OBJECT_FILTER=foreground \
    VARIANTS=refine \
    TRAJECTORY=0 \
    RETAIN_START_SCALE="${RETAIN_START_SCALE:-5}" \
    RETAIN_LAYER_BANDS="$lb" \
    RETAIN_SCALE_BANDS="$sb" \
    OUT_DIR="$out" \
    bash scripts/edit1_aredit.sh
}

run_1B() {
    mkdir -p "$OUT_ROOT/1B"
    : > "$OUT_ROOT/1B/schedules.tsv"
    # layer bands use block indices 0..31 (inclusive); retain scale band fixed 6-13 (1-based)
    run_one none                   "99-99"          "6-13"
    run_one all_0_31               "0-31"           "6-13"
    run_one early_0_7              "0-7"            "6-13"
    run_one early_mid_8_15         "8-15"           "6-13"
    run_one mid_late_16_23         "16-23"          "6-13"
    run_one late_24_31             "24-31"          "6-13"
    run_one clean_3_13             "3-13"           "6-13"
    run_one noisy_14_22            "14-22"          "6-13"
    run_one clean_iso_3_13_23_26   "3-13,23-26"     "6-13"
    run_one monotonic_14_31        "14-31"          "6-13"
}

run_1C() {
    if [ -z "$BEST_LAYER_BANDS" ]; then
        echo "Set BEST_LAYER_BANDS=<layer band from 1B>, e.g. BEST_LAYER_BANDS=3-13 PART=1C ..." >&2
        exit 1
    fi
    mkdir -p "$OUT_ROOT/1C"
    : > "$OUT_ROOT/1C/schedules.tsv"
    # scale bands are 1-based inclusive; layer band fixed to the best from 1B
    run_one s5_6    "$BEST_LAYER_BANDS" "5-6"
    run_one s6_6    "$BEST_LAYER_BANDS" "6-6"
    run_one s6_8    "$BEST_LAYER_BANDS" "6-8"
    run_one s7_8    "$BEST_LAYER_BANDS" "7-8"
    run_one s9_10   "$BEST_LAYER_BANDS" "9-10"
    run_one s11_13  "$BEST_LAYER_BANDS" "11-13"
    run_one s6_13   "$BEST_LAYER_BANDS" "6-13"
}

case "$PART" in
    1B) run_1B ;;
    1C) run_1C ;;
    all)
        run_1B
        run_1C
        ;;
    *) echo "PART must be 1B, 1C, or all" >&2; exit 1 ;;
esac

echo
echo "Done $PART. Runs in: $OUT_ROOT/$PART"
echo "Score with:"
echo "  source scripts/env.sh && python3 tools/score_edits.py --out $OUT_ROOT/$PART/scores.csv $OUT_ROOT/$PART/*/"
