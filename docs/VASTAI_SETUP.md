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

Case 38 asks to replace apples with oranges. The PNG contains the original image, target prompt, and edited image. The editor always keeps the encoded source $R_1$ at the global first scale. The default mask mechanism is **CAMP** ([CAMP.md](CAMP.md)): a per-scale posterior of the user-mask prior and a target-prompt cross-attention probe on the source prefix. It uses only the source image, the user mask, and the target prompt. For `retain_object=true`, it also keeps the first two source scales and applies a fixed 0.6 source-object attention blend. The target mask is an inference heuristic, not a ground-truth shape. The earlier grow-only mask is available with `--mask-mode legacy`.

```bash
# Compare CAMP with the earlier grow-only mask
bash scripts/run_imba_1m.sh --index 38 --mask-mode legacy --output results/legacy_038.png

# Tune CAMP evidence strength / probe scale
bash scripts/run_imba_1m.sh --index 38 --camp-lambda 1.0
bash scripts/run_imba_1m.sh --index 38 --camp-probe-scale 2
```

## Step 7 — Compare masks and run more cases

For the separate MLN-style **cross-attention mask-only experiment** on ten
foreground `retain_object=true` IMBA records, see
[Infinity-2B cross-attention mask probe](INFINITY_MLN_MASK_PROBE.md). It saves
source and target attention maps, their difference, and a 65th-percentile mask;
it does not run the LE-VAR editor.

```bash
bash scripts/run_imba_1m.sh --index 38 --no-mask-refinement --output results/imba_038_fixed.png
bash scripts/run_imba_1m.sh --index 38 --target-mask-envelope 0.40 --output results/imba_038_wide.png
bash scripts/run_imba_1m.sh --all --start 39 --limit 10
bash scripts/run_imba_1m.sh --all
```

To inspect only IMBA records marked `retain_object=false`, filter before limiting. This loads Infinity once per command:

```bash
bash scripts/run_imba_1m.sh --all --retain-filter false --limit 10 --output results/retain_false_first10
bash scripts/run_imba_1m.sh --all --start 38 --retain-filter false --limit 10 --output results/retain_false_from38
```

The first command selects indices `5, 6, 7, 13, 14, 15, 16, 18, 21, 22`. The second selects `38, 39, 45, 46, 48, 49, 50, 51, 52, 53`. Each PNG contains the original image, target prompt, and edited image. `--retain-filter true` selects the other branch for comparison.

Batch outputs go to `results/imba_1m_r1/`. For a large jump, increase `--target-mask-envelope` or provide a white-on-black `--edit-canvas PATH` for one `--index`. It must cover the intended new pose and is cropped like the input. The canvas alone does not determine the target silhouette.

If you have drawn a larger canvas aligned to the source image, run:

```bash
bash scripts/run_imba_1m.sh --index 40 --edit-canvas /workspace/cat_edit_canvas.png --output results/cat_wide_canvas.png
```

The canvas is an **allowed edit area**, not a ground-truth target silhouette. It is combined with the default envelope and applies only to foreground or object edits.

Test one change at a time on the same index and seed. These are experiments, not recommended defaults:

```bash
bash scripts/run_imba_1m.sh --index 38 --output results/oranges_stable.png
bash scripts/run_imba_1m.sh --index 38 --composition residual --output results/oranges_residual_only.png
bash scripts/run_imba_1m.sh --index 38 --target-mask-update replace --output results/oranges_replace_only.png
bash scripts/run_imba_1m.sh --index 43 --output results/cat_stable.png
bash scripts/run_imba_1m.sh --index 43 --retain-mode matched --output results/cat_matched_only.png
bash scripts/run_imba_1m.sh --index 43 --target-mask-update replace --output results/cat_replace_only.png
bash scripts/run_imba_1m.sh --index 43 --composition residual --output results/cat_residual_only.png
bash scripts/run_imba_1m.sh --index 43 --pixel-composite --output results/cat_composite_only.png
```

`--identity-scales 1` leaves only $R_1$ frozen. `--match-threshold`, `--match-temperature`, `--retain-weight`, `--composite-margin-pixels`, and `--pixel-feather-pixels` expose further controls. Compare coat and face, the requested pose, the vacated area, and boundary seams. The combined experimental path produced visibly worse examples; these isolated ablations identify which change caused which failure.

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
