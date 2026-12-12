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

The first run should use a replacement case with an easily inspected source mask:

```bash
bash scripts/run_imba_1m.sh --index 38 --output results/oranges_adaptive.png
ls -lh results/oranges_adaptive.png
```

Case 38 replaces apples with oranges. The PNG contains the original image, target prompt, and edited image. The default now runs **read-only target and null probes before scales 5–13**, updates a target region with hysteresis, and clears old source positions only when bit disagreement is high. It uses the target prompt and given mask; IMBA's `object_prompt` field is not used at runtime. The default keeps discrete bit composition. For `retain_object=true`, source-appearance attention begins with spatial routing at scale 5 and uses matched mode with a 0.3 maximum weight.

See [the step-by-step methodology](LEVAR_METHOD.md) for the exact equations and four IMBA examples. The eight-case Infinity-2B block study ran successfully, but its retained-object pose edits were poor; the new scale ablation tests where they fail.

## Step 7 — Check both foreground branches

Run one addition, one replacement, one local retained edit, and one pose edit:

```bash
bash scripts/run_imba_1m.sh --index 13 --output results/hat_false.png
bash scripts/run_imba_1m.sh --index 38 --output results/oranges_false.png
bash scripts/run_imba_1m.sh --index 17 --output results/yawn_true.png
bash scripts/run_imba_1m.sh --index 1 --output results/jump_true.png
```

Check whether the hat stays off the face, old apple edges disappear, unchanged cat fur survives, and the dog both changes pose and retains its appearance. These cases test different mask meanings despite all having `object=foreground`.

For batch runs, `--object-filter foreground` and `--retain-filter` select records before applying `--limit`:

```bash
bash scripts/run_imba_1m.sh --all --object-filter foreground --retain-filter false --limit 10 --output results/false_10
bash scripts/run_imba_1m.sh --all --object-filter foreground --retain-filter true --limit 10 --output results/true_10
```

The first group begins with indices `5, 6, 13, 15, 16, 18, 21, 22, 23, 24`; the second begins with `0, 1, 2, 3, 4, 8, 9, 10, 11, 12`. Each batch loads Infinity once.

### Mask controls

```bash
bash scripts/run_imba_1m.sh --index 1 --target-mask-envelope 1.0 --output results/jump_wide.png
bash scripts/run_imba_1m.sh --index 38 --clear-threshold 0.9 --output results/oranges_less_clear.png
bash scripts/run_imba_1m.sh --index 13 --mask-threshold 0.75 --output results/hat_smaller.png
```

`--mask-threshold` is the target-mask **entry** threshold (default 0.65). `--mask-off-threshold` is the exit threshold (default 0.35). `--mask-momentum` controls how quickly evidence changes confidence (default 0.75). `--clear-threshold` requires strong bit disagreement before old masked content is regenerated (default 0.8). `--mask-refine-start-scale 4` means the first probe is at **scale 5** because the CLI uses zero-based scale indices. For retained edits, set `--retain-start-scale` no earlier than this value if you change it.

The initial target mask equals the given mask by default. The default envelope extends 0.75 times the given mask's equivalent square width. It bounds new target content but is not a predicted target silhouette. For a larger jump, increase `--target-mask-envelope` or supply `--edit-canvas PATH` for one index; the canvas must be a white-on-black allowed area aligned to the source image. Neither option replaces the given mask.

```bash
bash scripts/run_imba_1m.sh --index 1 --edit-canvas /workspace/dog_edit_canvas.png --output results/jump_canvas.png
```

Test optional appearance and compositing controls one at a time on the same index and seed:

```bash
bash scripts/run_imba_1m.sh --index 1 --retain-weight 0 --output results/jump_no_identity.png
bash scripts/run_imba_1m.sh --index 38 --pixel-composite --output results/oranges_composite.png
```

Pixel compositing remains experimental because prior trials showed boundary seams. `--identity-scales 1` keeps only the first source scale for retained edits; it may increase pose freedom and lower identity fidelity.

The separate [cross-attention mask-only probe](INFINITY_MLN_MASK_PROBE.md) is a different experiment and does not run this editor.

To compare which Infinity cross-attention blocks or heads produce better **LE-VAR edits**, use the [attention ablation runner](LEVAR_ATTENTION_ABLATION.md). It loads the 2B model once for multiple variants, saves scale-wise masks and edited images, and accepts optional target/clear/keep annotations. Start with `python scripts/compare_levar_attention.py --dry-run` before the CUDA run.

To test whether retained-object pose failures begin at scale 2, at the early
write boundary, or during source-object KV fusion, use the
[retained-object scale ablation](LEVAR_RETAINED_SCALE_ABLATION.md). It fixes the
mask signal to zero-based blocks 4–12 and saves source and edited decodes after each scale.

## One-command alternative

After checking the GPU and disk in Step 1, the setup script performs Steps 2–5 with the same package versions and prebuilt FlashAttention wheel:

```bash
cd /workspace
curl -fsSL https://raw.githubusercontent.com/LeeHoang2710/LE-VAR/test-query/scripts/setup_vastai.sh -o setup_vastai.sh
bash /workspace/setup_vastai.sh
cd /workspace/LE-VAR
bash scripts/run_imba_1m.sh --index 38
```

The script requires root or `sudo` to install system image libraries. Run one case before the whole dataset, and save results outside the instance before deleting it.
