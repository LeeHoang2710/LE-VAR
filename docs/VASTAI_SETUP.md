# Run LE-VAR with Infinity-2B at 1M on Vast.ai

Run these commands **in order** in the Vast terminal. Use a Linux x86-64 instance with an NVIDIA GPU, Python 3.10–3.12, and at least 100 GB of disk. An 80 GB GPU is the safer choice for full 1M inference; the 40 GB CMP 170HX has not been measured with this editor. The commands use the [PyTorch 2.5.1 CUDA 12.4 wheel](https://pytorch.org/get-started/previous-versions/) and an [official FlashAttention 2.8.3.post2 prebuilt wheel](https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.3.post2). A CUDA 13.3 compiler on the instance is not used to build FlashAttention.

## Step 1 — Check the instance

```bash
python -V
mkdir -p /workspace
df -h /workspace
nvidia-smi
```

On a fresh root-owned image, install the system libraries used by image loading:

```bash
apt-get update
apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 libsm6 libxext6
```

## Step 2 — Install PyTorch and verify CUDA

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

The last command must print `True` for CUDA availability. If `python` points to a different environment than the one you intend to run, activate the intended environment first and use that same `python` in every step.

## Step 3 — Pull `test-query` and install the remaining packages

```bash
cd /workspace
git clone --branch test-query --single-branch https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR

python -m pip install packaging psutil ninja
python -m pip install \
  'numpy<2' 'timm==0.9.6' 'transformers==4.44.2' \
  'huggingface_hub>=0.25,<1' safetensors sentencepiece pillow \
  einops pandas opencv-python-headless pyyaml tqdm pytz \
  imageio ftfy beautifulsoup4
```

If `/workspace/LE-VAR` already exists, use `cd /workspace/LE-VAR && git pull --ff-only origin test-query` instead of cloning again.

## Step 4 — Install the matching FlashAttention wheel

This selects the wheel for the active Python and PyTorch C++ ABI. The [release assets](https://github.com/Dao-AILab/flash-attention/releases/expanded_assets/v2.8.3.post2) include the CUDA 12 / PyTorch 2.5 variants.

```bash
python - <<'PY'
import subprocess, sys, torch
py = f'cp{sys.version_info.major}{sys.version_info.minor}'
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
name = f'flash_attn-2.8.3.post2+cu12torch2.5cxx11abi{abi}-{py}-{py}-linux_x86_64.whl'
url = f'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/{name}'
print('Installing', url)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', url], check=True)
PY

python -c 'import torch, flash_attn; from infinity.models.levar import edit_image; print("Imports OK; CUDA:", torch.cuda.is_available())'
```

## Step 5 — Download the model weights

```bash
python scripts/download_weights.py
```

This downloads Infinity-2B, its d32reg VAE, and FLAN-T5-XL to `weights/`. The IMBA dataset is included in the repository at `datasets/final_dataset_IMBA/`.

## Step 6 — Run one 1M edit

```bash
bash scripts/run_imba_1m.sh --index 38
ls -lh results/imba_1m_r1_038.png
```

Case 38 asks to replace apples with oranges. The PNG contains the original image, target prompt, and edited image. The editor always keeps the encoded source $R_1$ at the global first scale. For foreground/object cases, an attention-derived estimate of the new object can move within `--target-mask-envelope` (default `0.25`). The original object area remains writable so newly exposed background can be synthesized. The target mask is an inference heuristic, not a ground-truth shape. Background cases use a fixed background region while protecting the annotated object.

## Step 7 — Compare masks and run more cases

```bash
bash scripts/run_imba_1m.sh --index 38 --no-mask-refinement --output results/imba_038_fixed.png
bash scripts/run_imba_1m.sh --index 38 --target-mask-envelope 0.40 --output results/imba_038_wide.png
bash scripts/run_imba_1m.sh --all --start 39 --limit 10
bash scripts/run_imba_1m.sh --all
```

Batch outputs go to `results/imba_1m_r1/`. The default keeps only source $R_1$, then applies correspondence-gated source-object attention for `retain_object=true` from scale index 4 and the latter half of layers. Continuous source-anchored residual codes protect the latent outside the write region; a final pixel composite copies the input exactly outside the allowed canvas. For a large jump, increase `--target-mask-envelope` or provide a white-on-black `--edit-canvas PATH` for one `--index`. It must cover the intended new pose and is cropped like the input. Newly exposed background is generated inside this canvas.

If you have drawn a larger canvas aligned to the source image, run:

```bash
bash scripts/run_imba_1m.sh --index 40 --edit-canvas /workspace/cat_edit_canvas.png --output results/cat_wide_canvas.png
```

The canvas is an **allowed edit area**, not a ground-truth target silhouette. It is combined with the default envelope and applies only to foreground or object edits.

Compare the identity gate and composition on the same cat case and seed:

```bash
bash scripts/run_imba_1m.sh --index 40 --target-mask-envelope 0.60 --retain-mode matched --composition residual --output results/cat_matched.png
bash scripts/run_imba_1m.sh --index 40 --target-mask-envelope 0.60 --retain-mode hard --composition discrete --output results/cat_hard_discrete.png
```

`--target-mask-update union` restores grow-only mask updates for comparison. `--identity-scales 2` freezes a second source scale if the changed pose can tolerate it. `--match-threshold`, `--match-temperature`, `--retain-weight`, `--composite-margin-pixels`, and `--pixel-feather-pixels` expose the new controls. Compare the cat's coat and face, whether the requested pose appears, the vacated area, and any boundary seam. These commands have not been validated on a full 1M GPU run in this workspace.

## One-command alternative

After checking the GPU and disk in Step 1, the setup script performs Steps 2–5 with the same package versions and prebuilt FlashAttention wheel:

```bash
cd /workspace
curl -fsSL https://raw.githubusercontent.com/LeeHoang2710/LE-VAR/test-query/scripts/setup_vastai.sh -o setup_vastai.sh
bash /workspace/setup_vastai.sh
cd /workspace/LE-VAR
bash scripts/run_imba_1m.sh --index 38
```

The script requires root or `sudo` to install system image libraries. Full Infinity-2B CUDA inference for this refactor remains unverified; run one case before the whole dataset. Save results outside the instance before deleting it.
