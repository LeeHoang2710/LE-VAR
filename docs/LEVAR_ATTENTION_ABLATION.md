# LE-VAR attention block experiment

This experiment changes **only which cross-attention maps form Aₖ**. Infinity still executes every block and head normally. The null/target bit-disagreement Dₖ, self-attention smoothing, mask thresholds, source conditioning, and sampler stay fixed. The current baseline averages all 16 heads in blocks 28–31 (zero-based).

## Why run it?

Our use of blocks 28–31 is an untested choice. Imagine adding a hat: blocks 28–31 might put attention on the whole cat, while blocks 16–23 might concentrate on the space above its head. If the second map makes the *generated hat* more accurate without changing the face, those blocks are more useful **for constructing LE-VAR's edit mask**. This experiment does not remove any model block or establish which blocks generate the image; only the source of the mask signal changes.

## Set up the Vast instance

Use a Linux x86-64 Vast instance with an NVIDIA GPU, Python 3.10–3.12, and at least 100 GB of disk for checkpoints and outputs. An 80 GB GPU is the safer choice for 1M inference. Run the commands as root, or prefix the `apt-get` lines with `sudo`. In the Vast terminal, check the machine and install system libraries:

```bash
python -V
nvidia-smi
df -h /workspace
apt-get update
apt-get install -y --no-install-recommends git build-essential libgl1 libglib2.0-0 libsm6 libxext6
```

Pull the `test-query` code. Clone on a fresh instance; use the second form if the checkout already exists:

```bash
cd /workspace
git clone --branch test-query --single-branch https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR
```

```bash
cd /workspace/LE-VAR
git switch test-query
git pull --ff-only origin test-query
```

Use **one** of the two code blocks above. Verify that the remote branch includes the experiment code. `git pull` cannot fetch changes that exist only in a local, uncommitted checkout:

```bash
test -f scripts/compare_levar_attention.py
```

Install the matching CUDA packages:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install packaging psutil ninja
python -m pip install \
  'numpy<2' 'timm==0.9.6' 'transformers==4.44.2' \
  'huggingface_hub>=0.25,<1' safetensors sentencepiece pillow \
  einops pandas opencv-python-headless pyyaml tqdm pytz \
  imageio ftfy beautifulsoup4
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

Install the FlashAttention wheel matching that Python and PyTorch build:

```bash
python - <<'PY'
import subprocess, sys, torch
py = f'cp{sys.version_info.major}{sys.version_info.minor}'
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
name = f'flash_attn-2.8.3.post2+cu12torch2.5cxx11abi{abi}-{py}-{py}-linux_x86_64.whl'
url = f'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/{name}'
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', url], check=True)
PY
python -m pip check
```

Download Infinity-2B, the d32reg VAE, and FLAN-T5-XL. The IMBA images and masks are already in the repository:

```bash
python scripts/download_weights.py
python -c 'import torch, flash_attn; from infinity.models.levar import edit_image; assert torch.cuda.is_available(); print("Ready")'
```

The full setup and troubleshooting notes are in [Vast setup](VASTAI_SETUP.md).

## Run eight cases and five block choices

The eight verified foreground cases cover both `retain_object` settings:

| `retain_object=false` | `retain_object=true` |
| --- | --- |
| 13: add a hat | 1: jumping dog |
| 24: open a door | 9: bird spreads its wings |
| 38: replace apples with oranges | 17: yawning cat |
| 48: slice a banana | 40: sleeping cat |

From `/workspace/LE-VAR`:

```bash
python scripts/compare_levar_attention.py --dry-run
python scripts/compare_levar_attention.py \
  --indices 13 24 38 48 1 9 17 40 \
  --seeds 0 \
  --output results/levar_block_study_8cases
```

The default five variants are the current baseline (blocks 28–31) plus blocks 0–7, 8–15, 16–23, and 24–31. This makes 40 edits with one model load. Completed runs are skipped when the same command is resumed. Use a **new output directory** for a different plan.

After screening block ranges, test selected heads within the promising range. For example:

```bash
python scripts/compare_levar_attention.py \
  --variant baseline:28-31 \
  --variant all:16-23 \
  --variant heads_1_4_8_12:16-23:1,4,8,12 \
  --variant control_0_2_5_9:16-23:0,2,5,9 \
  --indices 13 38 17 1 --seeds 0 1 \
  --output results/levar_head_study
```

Ranges are inclusive. A single block is written `block_12:12`. Head lists are zero-based. Test several cases before choosing heads; a good-looking map for one image is not evidence of general usefulness. Do not select heads from the held-out evaluation cases.

## What the script saves

For example, one case/seed has this structure:

```text
results/levar_block_study_8cases/
  review_013_seed0.png           source and all candidate edits side by side
  runs.csv                       one row per candidate, case, and seed
  summary.csv                    average optional mask scores per candidate
  paired_deltas.csv              each candidate minus baseline on the same case
  baseline/013_seed0/
    edited.png                   final edited image
    comparison.png               source, prompt, and edit
    mask_scale_05.png            red target area, blue clear area
    probe_scale_05.npz           downsampled A₅ and D₅ arrays
    attention_blocks_scale_13.png  32-block target-attention grid
    attention_blocks_scale_13.npz  raw 32-block maps
    target_final.png             final target region
    clear_final.png              final clear region
    late_write_union.png         bit-code cells written at adaptive scales
    metrics.json                 scores and per-scale mask sizes
  middle_2/013_seed0/            the same files for blocks 16–23
```

Each run has `edited.png`, `comparison.png`, masks for every adaptive scale, final target/clear masks, and `probe_scale_XX.npz` with small Aₖ and Dₖ maps. At the final scale, `attention_blocks_scale_13.png` arranges all 32 blocks in a shared grayscale range within that grid, like the paper's figure. It uses the same selected target-prompt tokens across the 32 panels; if no token has positive spatial contrast, the grid averages all content tokens while the edit mask stays unchanged. The corresponding `.npz` stores raw values. Different variants can select different tokens and have different edited prefixes, so compare grids with that in mind. `runs.csv` lists every case/seed/variant. `summary.csv` macro-averages available mask scores; `review_template.csv` is for image-quality ratings and is not overwritten on resume.
`paired_deltas.csv` compares each candidate with `baseline` on the **same case and seed**. Positive target/clear F1 deltas and negative keep-write deltas are favorable. Check the per-case deltas as well as their averages; one easy case should not decide the winner.
The root also contains `review_XXX_seedY.png` contact sheets comparing the source and every variant on the same case and seed.

In each `mask_scale_XX.png`, red is the target region and blue is the clear region. You can draw annotations **after** the GPU run and score saved outputs on a CPU machine with NumPy and Pillow installed, without rerunning Infinity:

```bash
python scripts/compare_levar_attention.py --score-only \
  --output results/levar_block_study_8cases --annotation-dir annotations/levar_blocks
```

The saved Aₖ maps are **raw probe maps before per-envelope min–max normalization**. Displaying each with a separate contrast range can be misleading. Final masks and edited images are the decisive outputs.

## How to decide which blocks are better

IMBA supplies a **source** mask, not a ground-truth target edit mask. Source-mask IoU alone will penalize a correct new paw outside the original cat or dog. To calculate mask scores, optionally draw white-on-black annotations at source-image coordinates and place them in a directory:

| Filename | Mark white where... | Reported score |
| --- | --- | --- |
| `013_target.png` | new target content should be generated | final Tₖ F1; higher is better |
| `013_clear.png` | old source content should be removed | final Cₖ F1; higher is better |
| `013_keep.png` | content must be preserved, including protected cells within the envelope | fraction written during adaptive scales; lower is better |

Repeat the same naming for each case index. Omit an annotation when its desired region cannot be specified honestly; that score will remain blank. The script aligns annotations with the same cover resize and center crop as the source image. Run with `--annotation-dir PATH`.
The keep-write fraction counts selected bit-code cells projected to image coordinates, not exact RGB differences after VAE decoding.

Inspect edited images **paired by the same case and seed**. Rate prompt success, old-content remnants, retained identity where applicable, preservation, and artifacts in `review_template.csv`. A candidate is preferable only if its mask scores improve on held-out cases **and** its edited images improve without more preservation failures. Do not rank variants by mask area or source-mask overlap.

For example, suppose blocks 16–23 raise target F1 from 0.55 to 0.70, lower keep-write fraction from 0.10 to 0.06, and produce a visibly cleaner hat in the paired review image. That is evidence to test this range on more cases. If its F1 rises but the hat or cat looks worse, it is not a better editing choice. Without optional annotations, the F1 fields are blank; use paired image review and the scale-wise mask images, not an automatic numeric ranking.

These eight cases are an initial screen, not a final benchmark. Re-run the baseline and at most two promising candidates on additional foreground cases and multiple seeds before choosing a default. For a large move, increase `--target-mask-envelope` equally for all variants, or provide an allowed canvas named `001.png` via `--edit-canvas-dir`; the envelope must contain the plausible new location.

This study changes the *mask signal*, not the model's attention computation. It can establish which block/head maps are useful for LE-VAR's routing. It cannot by itself prove that those heads are causally responsible for image content. Dₖ is a final-logit comparison, not a per-head map; study its contribution separately after selecting Aₖ.
