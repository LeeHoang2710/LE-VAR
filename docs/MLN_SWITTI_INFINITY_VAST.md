# Compare MLN masks on Switti and Infinity-2B

Run these commands on a Vast.ai Linux x86-64 instance with an NVIDIA GPU,
Python 3.10–3.12, and sufficient disk space for both models and their text
encoders. Both experiments use the ten bundled PIE-Bench image and prompt pairs
in `experiments/mln_figure5/more_10.json` at 1024 px. They save candidate edit
masks and attention maps; they do not produce edited images.

The Switti run calls the authors' pinned, unchanged `MLN.edit_mask`. The
Infinity-2B run adapts the cross-attention difference experiment to Infinity's
T5 tokens and VAE bit codes. Use separate virtual environments because their
package versions differ.

## 1. Get the reproduction branch

If `/workspace/LE-VAR` already exists, run:

```bash
cd /workspace/LE-VAR
deactivate 2>/dev/null || true
git fetch origin mln-switti-reproduction:refs/remotes/origin/mln-switti-reproduction

if git show-ref --verify --quiet refs/heads/mln-switti-reproduction; then
  git switch mln-switti-reproduction
  git merge --ff-only origin/mln-switti-reproduction
else
  git switch --track origin/mln-switti-reproduction
fi

git submodule update --init third_party/mln
```

The explicit fetch creates the remote-tracking ref; a plain `git fetch origin
mln-switti-reproduction` only sets `FETCH_HEAD`. If the local branch has
diverged and `git merge --ff-only` fails, resolve that before continuing. Do
not merge the reproduction branch into `main` just to run this experiment.

For a fresh instance without the repository, replace the commands above with:

```bash
cd /workspace
git clone --branch mln-switti-reproduction \
  https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR
git submodule update --init third_party/mln
```

If the instance lacks image-loading system libraries, install them as root:

```bash
apt-get update
apt-get install -y --no-install-recommends \
  git build-essential python3-venv libgl1 libglib2.0-0 libsm6 libxext6
nvidia-smi
```

## 2. Official MLN on Switti

The focused setup creates `.venv-mln-switti` and installs PyTorch 2.5.1 with
CUDA 12.1 and the Switti dependencies. Its first model run downloads the
official Switti, VQ-VAE, and CLIP weights to the Hugging Face cache.

```bash
cd /workspace/LE-VAR
bash experiments/mln_figure5/setup_switti.sh
source .venv-mln-switti/bin/activate

python experiments/mln_figure5/run_batch.py --check
python experiments/mln_figure5/run_batch.py \
  --resolution 1024 \
  --output results/mln_switti_pie_10_1024

deactivate
```

Each case writes `figure5.png`, `mask_grid.png`, `attention_maps.npz`, and
`metadata.json` under `results/mln_switti_pie_10_1024/<PIE-Bench ID>/`.
The released Switti 1024 px preset uses the **63rd percentile** (`q=0.63`).

## 3. Infinity-2B environment and weights

After deactivating the Switti environment, create a separate environment for
Infinity. These versions match the repository's Vast.ai setup instructions.

```bash
cd /workspace/LE-VAR
python3 -m venv .venv-infinity
source .venv-infinity/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124

python -m pip install packaging psutil ninja
python -m pip install \
  'numpy<2' 'timm==0.9.6' 'transformers==4.44.2' \
  'huggingface_hub>=0.25,<1' safetensors sentencepiece pillow \
  einops pandas opencv-python-headless pyyaml tqdm pytz \
  imageio ftfy beautifulsoup4
```

Install the FlashAttention wheel matching this environment's Python version
and PyTorch C++ ABI:

```bash
python - <<'PY'
import subprocess
import sys
import torch

py = f'cp{sys.version_info.major}{sys.version_info.minor}'
if py not in {'cp310', 'cp311', 'cp312'}:
    raise RuntimeError(f'Use Python 3.10–3.12; found {py}')
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
name = f'flash_attn-2.8.3.post2+cu12torch2.5cxx11abi{abi}-{py}-{py}-linux_x86_64.whl'
url = f'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/{name}'
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', url], check=True)
PY

python scripts/download_weights.py
python -c 'import torch, flash_attn; print("CUDA ready:", torch.cuda.is_available())'
```

`download_weights.py` downloads Infinity-2B, its d32reg VAE, and
FLAN-T5-XL into `weights/`. The CUDA check must print `True`.

## 4. Infinity-2B cross-attention mask experiment

Keep `.venv-infinity` active. The first command lists the ten PIE-Bench cases
without running inference. The second generates the maps and masks.

```bash
cd /workspace/LE-VAR
python scripts/probe_imba_infinity_attention.py \
  --pie-manifest experiments/mln_figure5/more_10.json \
  --list

bash scripts/run_imba_mln_masks_1m.sh \
  --pie-manifest experiments/mln_figure5/more_10.json \
  --mask-method t5-word \
  --quantile 0.80 \
  --output results/mln_infinity_pie_10_1024
```

Each case writes `figure_switti_style.png`, `mask_grid.png`,
`attention_maps.npz`, and other diagnostics under
`results/mln_infinity_pie_10_1024/`. The **80th percentile** selects roughly
20% of the final grid whenever differences are nonzero. It is intentionally
different from Switti's released 1024 px threshold.

Only if an earlier Infinity run already has `attention_maps.npz` files, you
can recompute its T5-word masks without loading the model:

```bash
python scripts/reprocess_infinity_word_masks.py \
  --input results/mln_infinity_pie_10_1024
```

Do not use this reprocessing command to start a new experiment: it reads saved
maps and fails if none exist. For the ten IMBA cases instead of PIE-Bench,
omit `--pie-manifest` from the Infinity run and use a separate output folder.

## Interpretation

Both attention rows are measured on the **same original image**. The target
row shows where the target text attends in that source image; it does not show
a generated target object. The two methods also use different text encoders
and mask thresholds, so compare localization and background leakage alongside
mask area rather than treating the binary masks as directly equivalent.
