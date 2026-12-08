#!/usr/bin/env bash
# Run LE-VAR with the Infinity-2B checkpoint at its 1M resolution schedule.
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

if [[ "${1:-}" == '--index' && "${2:-}" =~ ^[0-9]+$ ]]; then
  selection=(--index "$2")
  index="$(printf '%03d' "$((10#$2))")"
  shift 2
elif [[ "${1:-}" == '--all' ]]; then
  selection=(--all)
  shift
else
  echo 'Usage: bash scripts/run_imba_1m.sh (--index N | --all [--start N] [--limit N]) [--retain-filter true|false] [editing options] [--output PATH]' >&2
  exit 2
fi

editing_options=()
output_override=''
while [[ $# -gt 0 ]]; do
  case "$1" in
    --start)
      [[ ${selection[0]} == '--all' && $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || {
        echo '--start requires --all and a nonnegative index' >&2; exit 2;
      }
      selection+=(--start "$2")
      shift 2 ;;
    --limit)
      [[ ${selection[0]} == '--all' && $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || {
        echo '--limit requires --all and a positive count' >&2; exit 2;
      }
      selection+=(--limit "$2")
      shift 2 ;;
    --output)
      [[ $# -ge 2 ]] || { echo 'Missing value for --output' >&2; exit 2; }
      output_override="$2"
      shift 2 ;;
    --no-mask-refinement|--pixel-composite)
      editing_options+=("$1")
      shift ;;
    --retain-filter|--edit-canvas|--target-mask-scale|--target-mask-envelope|--mask-threshold|--mask-refine-start-scale|--target-mask-update|--mask-mode|--camp-lambda|--camp-evidence-start-scale|--camp-evidence-aggregation|--camp-prior-floor|--camp-probe-scale|--identity-scales|--retain-start-scale|--retain-start-layer|--retain-weight|--retain-mode|--match-threshold|--match-temperature|--composition|--composite-margin-pixels|--pixel-feather-pixels|--seed|--temperature)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      editing_options+=("$1" "$2")
      shift 2 ;;
    *) echo "Unknown editing option: $1" >&2; exit 2 ;;
  esac
done
if [[ ${selection[0]} == '--index' ]]; then
  output="results/imba_1m_r1_${index}.png"
else
  output="results/imba_1m_r1"
fi
if [[ -n "$output_override" ]]; then
  output="$output_override"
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
  "${editing_options[@]}" \
  --output "$output"
