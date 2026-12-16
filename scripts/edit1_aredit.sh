#!/usr/bin/env bash
# edit1 experiment: keep scales 0-2 from source, modify the target mask through one-based scale 6
# (zero-based s3-s5) and freeze it for the detail scales; keep AREdit bit reassembly on s4-s5.
#
# Scale indices in edit_cpam.sh / cpam_editor.py are ZERO-BASED:
#   s0=1x1, s1=2x2, s2=4x4, s3=6x6, s4=8x8, s5=12x12, s6=16x16, ...
#   keep scales = 3        -> KEEP_SCALES=3 copies source residuals for s0-s2 (one-based scales 1-3)
#   AREdit scales 3-6      -> AREDIT_START_SCALE=2 .. AREDIT_END_SCALE=5 (s2 4x4, s3 6x6, s4 8x8, s5 12x12)
#   mask window            -> REFINE_OBSERVE_START=3 / REFINE_APPLY_START=3 / REFINE_END_SCALE=6: the target
#                             mask T is updated only through one-based scale 6 (zero-based s5), then frozen so
#                             detail scales s6-s12 have a stable support. s3 is free inside the loose bound;
#                             s4-s5 are rebuilt with the refined mask.
#   identity bits          -> AREdit reassembly is gated to T on s4-s5 (after the loose coarse pose scale).
#
# Usage (from repo root on the GPU server):
#   # default: 5 retain_object=true foreground records: 2 dog, 2 cat, 1 other
#   VARIANTS=refine OUT_DIR=outputs/edit1_5cases bash scripts/edit1_aredit.sh
#   # a named image / all retain=true foreground records:
#   NAMES=dog2_standing VARIANTS=refine OUT_DIR=outputs/edit1_dog bash scripts/edit1_aredit.sh
#   LIMIT=-1 VARIANTS=refine OUT_DIR=outputs/edit1_all_retain bash scripts/edit1_aredit.sh
#   # all records (disable filters):
#   LIMIT=-1 RETAIN_FILTER= OBJECT_FILTER= bash scripts/edit1_aredit.sh
#   AREDIT_INIT_COVERAGE=0.5 AREDIT_REASSEMBLY=1 ... bash scripts/edit1_aredit.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export KEEP_SCALES="${KEEP_SCALES:-3}"
export VARIANTS="${VARIANTS:-refine}"

# Sample selection: retain_object=true and object=foreground, then 2 dog + 2 cat + 1 other.
# Use ${VAR-default} (not :-) so an explicitly empty filter disables it.
export RETAIN_FILTER="${RETAIN_FILTER-true}"
export OBJECT_FILTER="${OBJECT_FILTER-foreground}"
export SAMPLE_MIX="${SAMPLE_MIX-dog:2,cat:2,other:1}"
export LIMIT="${LIMIT-5}"

# AREdit adaptive bit mask window: zero-based s2..s5 = one-based scales 3..6 (4x4, 6x6, 8x8, 12x12)
export AREDIT_MASK="${AREDIT_MASK:-1}"
export AREDIT_START_SCALE="${AREDIT_START_SCALE:-2}"
export AREDIT_END_SCALE="${AREDIT_END_SCALE:-5}"
export AREDIT_BIT_THRESH="${AREDIT_BIT_THRESH:-0.05}"
# Coverage floor is removed: forcing 35% of the dilated bound over-expanded the target mask.
export AREDIT_INIT_COVERAGE="${AREDIT_INIT_COVERAGE:-0}"
# Source-anchored AREdit reassembly: keep the source bit inside T/M0 by default; flip only when
# target strongly prefers the opposite bit (p_tgt(source_bit) <= AREdit_FLIP_MAX_PROB).
export AREDIT_REASSEMBLY="${AREDIT_REASSEMBLY:-1}"
export AREDIT_FLIP_MAX_PROB="${AREDIT_FLIP_MAX_PROB:-0.25}"
# Close small holes/gaps in the coarse target mask T.
export REFINE_CLOSE_PX="${REFINE_CLOSE_PX:-8}"
# Free the last kept coarse scale (s2=4x4) INSIDE the loose canvas; s0-s1 stay source everywhere.
export LOOSE_FREE_LAST_KEEP="${LOOSE_FREE_LAST_KEEP:-1}"

# Observe from s3; mask is updated at s3-s5 only (one-based scales 4-6), then frozen from s6.
export REFINE_OBSERVE_START="${REFINE_OBSERVE_START:-3}"
export REFINE_APPLY_START="${REFINE_APPLY_START:-3}"
export REFINE_END_SCALE="${REFINE_END_SCALE:-6}"
export REFINE_PRIOR="${REFINE_PRIOR:-0}"
export REFINE_BOUND="${REFINE_BOUND:-0.2}"
export REFINE_BETA="${REFINE_BETA:-0.5}"
export REFINE_ALPHA="${REFINE_ALPHA:-1}"
export REFINE_CA_MODE="${REFINE_CA_MODE:-token}"
export REFINE_CA_TOKENS="${REFINE_CA_TOKENS:-content}"
export REFINE_CA_SELECT="${REFINE_CA_SELECT:-}"

# r20-style coarse freedom + soft retain schedule.
export LOOSE_REGION="${LOOSE_REGION:-bound}"
export RETAIN_MODE="${RETAIN_MODE:-soft}"
export RETAIN_START_SCALE="${RETAIN_START_SCALE:-6}"
export RETAIN_SRC_MIN_SCALE="${RETAIN_SRC_MIN_SCALE:-0}"
export RETAIN_START_LAYER_FRAC="${RETAIN_START_LAYER_FRAC:-0.45}"

exec bash scripts/edit_cpam.sh "$@"
