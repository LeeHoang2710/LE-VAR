#!/usr/bin/env bash
# edit2: posture edits with identity kept through part correspondence (docs/EDIT1_SCALE3_MIX.md).
#
#   scales 1-2  copied from the source (as edit1)
#   scale 3     free for the target inside the loose canvas, so the pose can change; no AREdit reassembly
#   pass 1      this setting alone -> the new pose (OUT_DIR/pass1)
#   pass 2      the same, plus: each object token's bit logits get + CORR_LAMBDA * w * onehot(bit of the MATCHED
#               source token), DINOv2 matches from pass 1's edit to the source object, at scales 3 and 5-6.
#               Scale 4 (6x6, where the head's view forms) gets no bias, only the usual soft retain (OUT_DIR/pass2)
#
# For local edits (expression, eyes closed) use scripts/edit1_aredit.sh (scale 3 copied): it keeps more identity
# and these edits do not need the layout to move.
#
# Usage (repo root, GPU server):
#   OUT_DIR=outputs/edit2_5cases bash scripts/edit2_corr.sh
#   INDICES=0,19,17,40 OUT_DIR=outputs/edit2_pose bash scripts/edit2_corr.sh
#   CORR_LAMBDA=3 OUT_DIR=... bash scripts/edit2_corr.sh       # any edit1_aredit.sh / edit_cpam.sh variable passes through
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="${OUT_DIR:-outputs/edit2_corr}"
export SCALE3_KEEP_SOURCE="${SCALE3_KEEP_SOURCE:-0}"
export AREDIT_START_SCALE="${AREDIT_START_SCALE:-3}"
export AREDIT_REASSEMBLY="${AREDIT_REASSEMBLY:-0}"
export VARIANTS="${VARIANTS:-refine}"
export TRAJECTORY="${TRAJECTORY:-0}"
CORR_LAMBDA="${CORR_LAMBDA:-8}"
CORR_SCALES="${CORR_SCALES:-3,5-6}"

echo "[edit2] pass 1: $OUT_DIR/pass1"
env -u CORR_FROM CORR_LAMBDA=0 OUT_DIR="$OUT_DIR/pass1" bash scripts/edit1_aredit.sh

echo "[edit2] pass 2: $OUT_DIR/pass2 (lambda $CORR_LAMBDA, scales $CORR_SCALES)"
CORR_FROM="$OUT_DIR/pass1" CORR_LAMBDA="$CORR_LAMBDA" CORR_SCALES="$CORR_SCALES" OUT_DIR="$OUT_DIR/pass2" \
    bash scripts/edit1_aredit.sh

echo "[edit2] done: $OUT_DIR/pass2"
