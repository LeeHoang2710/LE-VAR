#!/usr/bin/env bash
# Cross-attention localisation probe (tools/ca_probe.py): AUROC of row E's cross-attention maps against a CLIPSeg
# segmentation, per scale / block / head; writes summary.md, figures and ca_select.json (REFINE_CA_SELECT).
#
#   bash scripts/ca_probe.sh                           # plain generation, one record per foreground image (~45)
#   PROBE_MODE=edit NAMES=dog2_standing,dog_01 PER_IMAGE=0 VARIANTS=refine bash scripts/ca_probe.sh
#                                                      # inside edits (uses your edit env settings), scored in the bound
#   AGGREGATE_ONLY=1 OUT_DIR=outputs/ca_probe_gen bash scripts/ca_probe.sh    # re-aggregate, no model
#
# Model / edit settings come from scripts/edit_cpam.sh (same environment variables). Needs scripts/setup.sh once.
set -euo pipefail
cd "$(dirname "$0")/.."
PROBE_MODE="${PROBE_MODE:-gen}"
export OUT_DIR="${OUT_DIR:-outputs/ca_probe_${PROBE_MODE}}"
[ "${AGGREGATE_ONLY:-0}" = "1" ] && export REQUIRE_ENV=0
SCRIPT=tools/ca_probe.py bash scripts/edit_cpam.sh \
    --probe_mode "${PROBE_MODE}" \
    --probe_max_scale "${PROBE_MAX_SCALE:-8}" \
    --per_image "${PER_IMAGE:-1}" \
    --kinds "${KINDS:-foreground,object}" \
    --sel_lo "${SEL_LO:-4}" --sel_hi "${SEL_HI:-8}" \
    --top_pairs "${TOP_PAIRS:-16}" \
    --aggregate_only "${AGGREGATE_ONLY:-0}"
