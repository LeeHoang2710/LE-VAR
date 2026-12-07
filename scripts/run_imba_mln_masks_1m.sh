#!/usr/bin/env bash
# Mask-only Infinity-2B attention-difference probe for ten retained foreground IMBA cases.
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

if [[ "${VIRTUAL_ENV:-}" == "$repo_dir/.venv-mln-switti" ]]; then
  echo 'The Switti-only virtualenv is active; run `deactivate` to use the Infinity environment.' >&2
  exit 1
fi

for path in weights/infinity_2b_reg.pth weights/infinity_vae_d32reg.pth \
            weights/flan-t5-xl/model.safetensors.index.json \
            datasets/final_dataset_IMBA/data.json; do
  [[ -s "$path" ]] || { echo "Missing $path; run scripts/setup_vastai.sh" >&2; exit 1; }
done

python - <<'PY'
import importlib.util
missing = [name for name in ('pytz', 'torch', 'flash_attn', 'transformers', 'timm',
                             'cv2', 'PIL') if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('Missing Infinity environment packages: ' + ', '.join(missing) +
                     '. Activate the Infinity environment used for LE-VAR.')
PY

python scripts/probe_imba_infinity_attention.py "$@"
