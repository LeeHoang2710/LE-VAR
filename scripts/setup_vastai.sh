#!/usr/bin/env bash
# Bootstrap LE-VAR on a Vast.ai Linux instance with an NVIDIA GPU.
set -Eeuo pipefail

repo_url='https://github.com/LeeHoang2710/LE-VAR.git'
workspace="${LEVAR_WORKSPACE:-/workspace}"
repo_dir="$workspace/LE-VAR"
branch="${LEVAR_BRANCH:-test-query}"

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
nvidia-smi

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124

python - <<'PY'
import torch
assert torch.__version__.split('+')[0] == '2.5.1', f'Expected PyTorch 2.5.1, got {torch.__version__}'
assert torch.cuda.is_available(), 'PyTorch cannot see the Vast.ai GPU'
assert torch.version.cuda and int(torch.version.cuda.split('.')[0]) >= 12, 'CUDA 12+ is required'
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name(0))
PY

mkdir -p "$workspace"
if [[ ! -d "$repo_dir/.git" ]]; then
  git clone --branch "$branch" --single-branch "$repo_url" "$repo_dir"
else
  [[ "$(git -C "$repo_dir" branch --show-current)" == "$branch" ]] || {
    echo "$repo_dir exists but is not on $branch" >&2
    exit 1
  }
  if git -C "$repo_dir" ls-remote --exit-code --heads origin "$branch" >/dev/null 2>&1; then
    git -C "$repo_dir" pull --ff-only origin "$branch"
  else
    echo "Remote branch $branch not found; using the local checkout without pulling."
  fi
fi
cd "$repo_dir"

python -m pip install packaging psutil ninja
python -m pip install \
  'numpy<2' 'timm==0.9.6' \
  'transformers==4.44.2' 'huggingface_hub>=0.25,<1' \
  safetensors sentencepiece pillow einops pandas \
  opencv-python-headless pyyaml tqdm pytz imageio ftfy beautifulsoup4

# The official release has wheels for CUDA 12, PyTorch 2.5, and CPython 3.9-3.13.
# Match both the active interpreter and PyTorch's C++ ABI; no local CUDA build.
python - <<'PY'
import subprocess
import sys
import torch

py = f'cp{sys.version_info.major}{sys.version_info.minor}'
if py not in {'cp39', 'cp310', 'cp311', 'cp312', 'cp313'}:
    raise RuntimeError(f'No FlashAttention 2.8.3.post2 wheel for {py}; use Python 3.10-3.12')
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
name = f'flash_attn-2.8.3.post2+cu12torch2.5cxx11abi{abi}-{py}-{py}-linux_x86_64.whl'
url = f'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/{name}'
print('Installing', url, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', url], check=True)
PY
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

echo "Setup complete in $repo_dir (branch: $branch)"
echo "Run: cd '$repo_dir' && bash scripts/run_imba_1m.sh --index 38 --mask-mode camp"
