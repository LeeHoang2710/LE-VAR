#!/usr/bin/env bash
# Focused MLN/Switti environment; avoids Infinity and HART weight downloads.
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
git submodule update --init third_party/mln

python3 -m venv .venv-mln-switti
source .venv-mln-switti/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r experiments/mln_figure5/requirements-switti.txt
echo "Environment ready. Activate with: source .venv-mln-switti/bin/activate"
echo "The first experiment run downloads the official Switti, VQ-VAE, and CLIP weights to the Hugging Face cache."
