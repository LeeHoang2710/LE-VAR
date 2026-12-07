#!/usr/bin/env bash
# Mask-only Infinity-2B attention-difference probe for IMBA or PIE-Bench cases.
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

if [[ "${VIRTUAL_ENV:-}" == "$repo_dir/.venv-mln-switti" ]]; then
  echo 'The Switti-only virtualenv is active; run `deactivate` to use the Infinity environment.' >&2
  exit 1
fi

pie_mode=false
for arg in "$@"; do
  [[ "$arg" == '--pie-manifest' ]] && pie_mode=true
done

required=(weights/infinity_2b_reg.pth weights/infinity_vae_d32reg.pth \
          weights/flan-t5-xl/model.safetensors.index.json)
if [[ "$pie_mode" == false ]]; then
  required+=(datasets/final_dataset_IMBA/data.json)
fi
for path in "${required[@]}"; do
  [[ -s "$path" ]] || { echo "Missing $path; run scripts/setup_vastai.sh" >&2; exit 1; }
done

python - <<'PY'
import importlib.util
missing = [name for name in ('pytz', 'torch', 'flash_attn', 'transformers', 'timm',
                             'cv2', 'PIL') if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('Missing Infinity environment packages: ' + ', '.join(missing) +
                     '. Activate the Infinity environment used for LE-VAR, or install '
                     'its dependencies as documented in docs/VASTAI_SETUP.md.')
PY

python scripts/probe_imba_infinity_attention.py "$@"
