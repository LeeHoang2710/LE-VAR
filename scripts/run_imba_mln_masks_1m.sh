#!/usr/bin/env bash
# Mask-only Infinity-2B attention-difference probe for ten retained foreground IMBA cases.
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

for path in weights/infinity_2b_reg.pth weights/infinity_vae_d32reg.pth \
            weights/flan-t5-xl/model.safetensors.index.json \
            datasets/final_dataset_IMBA/data.json; do
  [[ -s "$path" ]] || { echo "Missing $path; run scripts/setup_vastai.sh" >&2; exit 1; }
done

python scripts/probe_imba_infinity_attention.py "$@"
