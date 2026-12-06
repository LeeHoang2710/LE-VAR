#!/usr/bin/env bash
# Run LE-VAR with the Infinity-2B checkpoint at its 1M resolution schedule.
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

if [[ "${1:-}" == '--index' && $# -eq 2 && "$2" =~ ^[0-9]+$ ]]; then
  selection=(--index "$2")
  output="results/imba_1m_$(printf '%03d' "$((10#$2))").png"
elif [[ "${1:-}" == '--all' && $# -eq 1 ]]; then
  selection=(--all)
  output='results/imba_1m'
elif [[ "${1:-}" == '--all' && "${2:-}" == '--limit' && $# -eq 3 && "$3" =~ ^[1-9][0-9]*$ ]]; then
  selection=(--all --limit "$3")
  output='results/imba_1m'
else
  echo 'Usage: bash scripts/run_imba_1m.sh --index N | --all [--limit N]' >&2
  exit 2
fi

for path in weights/infinity_2b_reg.pth weights/infinity_vae_d32reg.pth \
            weights/flan-t5-xl/model.safetensors.index.json \
            datasets/final_dataset_IMBA/data.json; do
  [[ -s "$path" ]] || { echo "Missing $path; run scripts/setup_vastai.sh" >&2; exit 1; }
done

python scripts/edit_imba.py \
  --dataset datasets/final_dataset_IMBA \
  "${selection[@]}" \
  --pn 1M \
  --model-type infinity_2b \
  --model-path weights/infinity_2b_reg.pth \
  --vae-type 32 \
  --vae-path weights/infinity_vae_d32reg.pth \
  --t5-path weights/flan-t5-xl \
  --output "$output"
