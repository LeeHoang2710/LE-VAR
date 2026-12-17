#!/usr/bin/env bash
# edit1 experiment: keep scales 1-2 from source, keep scale 3 source-dominant with only minor strong
# flips inside the loose canvas, free pose at scale 4 (6x6), then anchor identity at scales 5-6 and
# soft retain from scale 6; freeze mask from scale 7.
#
# Scale names below are 1-based (scale 1..13 = 1x1, 2x2, 4x4, 6x6, 8x8, 12x12, 16x16, ..., 64x64).
# Script/env values remain zero-based code indices (scale N = si N-1):
#   keep scales 1-2        -> KEEP_SCALES=3; LOOSE_FREE_LAST_KEEP=1 frees scale 3 (4x4) inside loose bound
#   AREdit scales 3-6      -> AREDIT_START_SCALE=2 .. AREDIT_END_SCALE=5 (4x4, 6x6, 8x8, 12x12)
#   scale 3 source-first   -> keep source bits inside loose canvas; allow only strong opposite target bits
#                             (p_tgt <= SCALE3_FLIP_MAX_PROB) on <= SCALE3_CHANGE_BUDGET of tokens
#   scale 4 free pose      -> target samples freely inside loose bound, then AREdit reassembly inside T
#                             (same rule as scales 5-6); loose closes/rebuilds at scale 5
#   mask refinement        -> scales 4-6, CA blocks 8-23 content tokens, bound 0.2; frozen from scale 7
#   soft source retain     -> scales 5-6 only, layers 3-15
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

# AREdit adaptive mask window: scales 3..6 (4x4, 6x6, 8x8, 12x12); scale 3 uses selective bit reuse
export AREDIT_MASK="${AREDIT_MASK:-1}"
export AREDIT_START_SCALE="${AREDIT_START_SCALE:-2}"
export AREDIT_END_SCALE="${AREDIT_END_SCALE:-5}"
export AREDIT_BIT_THRESH="${AREDIT_BIT_THRESH:-0.2}"
# Coverage floor is removed: forcing 35% of the dilated bound over-expanded the target mask.
export AREDIT_INIT_COVERAGE="${AREDIT_INIT_COVERAGE:-0}"
# AREdit reassembly preserves source bits where drop <= tau, gated to the current target mask T.
export AREDIT_REASSEMBLY="${AREDIT_REASSEMBLY:-1}"

# Free the last kept coarse scale (s2=4x4) inside the loose canvas; s0-s1 stay source everywhere.
export LOOSE_FREE_LAST_KEEP="${LOOSE_FREE_LAST_KEEP:-1}"
# Scale 3 (4x4): keep source bits by default, allow only minor strong opposite flips on a small
# fraction of tokens (pose nudge without losing identity).
export SCALE3_KEEP_SOURCE="${SCALE3_KEEP_SOURCE:-1}"
# Scale 3 (4x4): PDF source-dominant anchor (up to 25% of loose-bound tokens may strong-flip).
export SCALE3_CHANGE_BUDGET="${SCALE3_CHANGE_BUDGET:-0.25}"
export SCALE3_FLIP_MAX_PROB="${SCALE3_FLIP_MAX_PROB:-0.25}"
# Scale 4 (6x6): PDF free-pose sampling + standard AREdit reassembly inside T (same as scales 5-6).
export SCALE4_SOURCE_DOMINANT="${SCALE4_SOURCE_DOMINANT:-0}"
# Only used if SCALE4_SOURCE_DOMINANT=1 (source-default bit budget at scale 4).
export SCALE4_CHANGE_BUDGET="${SCALE4_CHANGE_BUDGET:-0.5}"
export SCALE4_FLIP_MAX_PROB="${SCALE4_FLIP_MAX_PROB:-0.5}"

# PDF mask refinement: observe/apply from scale 4 (zero-based s3) through scale 6, frozen from scale 7.
# Cue C = CA token map on blocks 8-23 content tokens (fractions 0.25-0.75), alpha=1, no AREdit cue mix.
export REFINE_OBSERVE_START="${REFINE_OBSERVE_START:-3}"
export REFINE_APPLY_START="${REFINE_APPLY_START:-3}"
export REFINE_END_SCALE="${REFINE_END_SCALE:-6}"
export REFINE_LAYER_START_FRAC="${REFINE_LAYER_START_FRAC:-0.25}"
export REFINE_LAYER_END_FRAC="${REFINE_LAYER_END_FRAC:-0.75}"
export REFINE_AREDIT_WEIGHT="${REFINE_AREDIT_WEIGHT:-0}"
export REFINE_PRIOR="${REFINE_PRIOR:-0}"
export REFINE_BOUND="${REFINE_BOUND:-0.2}"
export REFINE_BETA="${REFINE_BETA:-0.5}"
export REFINE_ALPHA="${REFINE_ALPHA:-1}"
export REFINE_CA_MODE="${REFINE_CA_MODE:-token}"
# PDF cue tokens = object_prompt content tokens. Action-only mode remains available as an override.
export REFINE_CA_TOKENS="${REFINE_CA_TOKENS:-content}"
export REFINE_CA_WORDS="${REFINE_CA_WORDS:-}"
export CA_MAP_PROBE_TOKENS="${CA_MAP_PROBE_TOKENS:-content}"
export CA_MAP_PROBE_WORDS="${CA_MAP_PROBE_WORDS:-}"
export REFINE_CA_SELECT="${REFINE_CA_SELECT:-}"

# r20-style coarse freedom + soft retain schedule.
export LOOSE_REGION="${LOOSE_REGION:-bound}"
export RETAIN_MODE="${RETAIN_MODE:-soft}"
# Soft source retain: ON for scales 5-6 only, using the clean layers 3-15 (not all 32 blocks).
# Override e.g. RETAIN_LAYER_BANDS=14-31 for the old PDF band, or 99-99 to disable.
export RETAIN_LAYER_BANDS="${RETAIN_LAYER_BANDS:-3-15}"
export RETAIN_SCALE_BANDS="${RETAIN_SCALE_BANDS:-5-6}"
# Old monotonic starts remain as fallback when the band variables are empty.
export RETAIN_START_SCALE="${RETAIN_START_SCALE:-5}"
export RETAIN_SRC_MIN_SCALE="${RETAIN_SRC_MIN_SCALE:-0}"
export RETAIN_START_LAYER_FRAC="${RETAIN_START_LAYER_FRAC:-0.45}"

exec bash scripts/edit_cpam.sh "$@"
