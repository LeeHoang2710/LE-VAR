#!/usr/bin/env bash
# Bootstrap LE-VAR on a Vast.ai PyTorch 2.5.1 / CUDA 12.4 development instance.
set -Eeuo pipefail

repo_url='https://github.com/LeeHoang2710/LE-VAR.git'
workspace="${LEVAR_WORKSPACE:-/workspace}"
repo_dir="$workspace/LE-VAR"

if [[ "$(id -u)" -eq 0 ]]; then
  apt=(apt-get)
elif command -v sudo >/dev/null 2>&1; then
  apt=(sudo apt-get)
else
  echo 'Run as root or install sudo for system packages.' >&2
  exit 1
fi

"${apt[@]}" update
"${apt[@]}" install -y --no-install-recommends \
  git build-essential libgl1 libglib2.0-0 libsm6 libxext6

command -v nvidia-smi >/dev/null || { echo 'NVIDIA GPU is not available.' >&2; exit 1; }
command -v nvcc >/dev/null || { echo 'CUDA development toolkit (nvcc) is required.' >&2; exit 1; }
nvidia-smi
nvcc --version

python - <<'PY'
import torch
assert torch.__version__.split('+')[0] == '2.5.1', f'Expected PyTorch 2.5.1, got {torch.__version__}'
assert torch.cuda.is_available(), 'PyTorch cannot see the Vast.ai GPU'
assert torch.version.cuda and int(torch.version.cuda.split('.')[0]) >= 12, 'CUDA 12+ is required'
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name(0))
PY

mkdir -p "$workspace"
if [[ ! -d "$repo_dir/.git" ]]; then
  git clone --branch test-query --single-branch "$repo_url" "$repo_dir"
else
  [[ "$(git -C "$repo_dir" branch --show-current)" == 'test-query' ]] || {
    echo "$repo_dir exists but is not on test-query" >&2
    exit 1
  }
  git -C "$repo_dir" pull --ff-only origin test-query
fi
cd "$repo_dir"

python -m pip install --upgrade pip setuptools wheel
python -m pip install packaging psutil ninja
MAX_JOBS="${MAX_JOBS:-4}" python -m pip install flash-attn --no-build-isolation
python -m pip install \
  'numpy<2' 'torchvision==0.20.1' 'timm==0.9.6' \
  'transformers==4.44.2' 'huggingface_hub>=0.25,<1' \
  safetensors sentencepiece pillow einops pandas \
  opencv-python-headless pyyaml tqdm pytz imageio ftfy beautifulsoup4
python -m pip check

python scripts/download_weights.py
python - <<'PY'
import torch
import flash_attn
import timm
import transformers
from infinity.models.levar import edit_image
assert torch.cuda.is_available()
print('LE-VAR imports and CUDA are ready')
PY

echo "Setup complete in $repo_dir"
echo "Run: cd '$repo_dir' && bash scripts/run_imba_1m.sh --index 38"
