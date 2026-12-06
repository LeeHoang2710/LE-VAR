#!/usr/bin/env bash
# Download Infinity weights, its VAE and the flan-t5-xl text encoder from Hugging Face.
#
# Usage:
#   bash scripts/download_weights.sh [2b|8b|all] [weights_dir]
#
#   2b  : infinity_2b_reg.pth + infinity_vae_d32 (reg) VAE           (~ 9 GB)
#   8b  : infinity_8b_weights/ (sharded) + infinity_vae_d56_f8_14_patchify.pth
#   all : both
# flan-t5-xl (~ 11 GB) is always downloaded to <weights_dir>/flan-t5-xl.
#
# Needs: pip install -U huggingface_hub   (optionally: export HF_TOKEN=... ; export HF_HUB_ENABLE_HF_TRANSFER=1)
set -euo pipefail

MODEL="${1:-2b}"
WEIGHTS_DIR="${2:-weights}"
INFINITY_REPO="FoundationVision/Infinity"
T5_REPO="google/flan-t5-xl"

mkdir -p "${WEIGHTS_DIR}"

python3 -c "import huggingface_hub" 2>/dev/null || {
    echo "huggingface_hub is not installed: pip install -U huggingface_hub" >&2
    exit 1
}

download() {   # download <repo_id> <local_dir> <pattern> [<pattern> ...]
    local repo="$1"; local dir="$2"; shift 2
    python3 - "$repo" "$dir" "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, local_dir, patterns = sys.argv[1], sys.argv[2], sys.argv[3:]
print(f'[download] {repo} -> {local_dir}  patterns={patterns}', flush=True)
path = snapshot_download(repo_id=repo, local_dir=local_dir, allow_patterns=patterns)
print(f'[download] done: {path}', flush=True)
PY
}

case "${MODEL}" in
    2b)  PATTERNS=("infinity_2b_reg.pth" "infinity_vae_d32*reg*.pth") ;;
    8b)  PATTERNS=("infinity_8b_weights/*" "infinity_vae_d56_f8_14_patchify.pth") ;;
    all) PATTERNS=("infinity_2b_reg.pth" "infinity_vae_d32*reg*.pth" "infinity_8b_weights/*" "infinity_vae_d56_f8_14_patchify.pth") ;;
    *)   echo "unknown model '${MODEL}' (use 2b, 8b or all)" >&2; exit 1 ;;
esac

# 1) Infinity transformer + VAE
download "${INFINITY_REPO}" "${WEIGHTS_DIR}" "${PATTERNS[@]}"

# 2) flan-t5-xl: config/tokenizer + safetensors; fall back to .bin if the repo has no safetensors
T5_DIR="${WEIGHTS_DIR}/flan-t5-xl"
download "${T5_REPO}" "${T5_DIR}" "*.json" "*.model" "*.txt" "*.safetensors"
if ! ls "${T5_DIR}"/*.safetensors >/dev/null 2>&1; then
    echo "[download] no safetensors found for ${T5_REPO}, downloading pytorch .bin shards"
    download "${T5_REPO}" "${T5_DIR}" "pytorch_model*.bin"
fi

echo
echo "[download] files in ${WEIGHTS_DIR}:"
ls -lh "${WEIGHTS_DIR}"
if [ "${MODEL}" != "2b" ]; then ls -lh "${WEIGHTS_DIR}/infinity_8b_weights" || true; fi
ls -lh "${T5_DIR}"
