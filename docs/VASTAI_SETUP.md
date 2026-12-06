# Run LE-VAR on Vast.ai

This guide sets up the **`test-query`** branch and runs the IMBA dataset already committed under `datasets/final_dataset_IMBA`. It uses the Infinity-2B checkpoint, its matching 32-bit VAE, and Google's FLAN-T5-XL text encoder. Commands below run **inside the Vast instance** after you connect by SSH or its terminal.

> Status: the setup commands and file paths have been checked against the repository and model sources. LE-VAR image inference has not yet been executed on a CUDA host, so use the single-record smoke run before scheduling the full benchmark.

## 1. Create an instance

In [Vast.ai](https://cloud.vast.ai/create), choose a **Docker instance** with SSH access and a custom image:

```text
pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
```

This is a [published PyTorch image](https://hub.docker.com/r/pytorch/pytorch/tags?page=4) with the same PyTorch version pinned by this repository and a CUDA 12.4 development toolkit. Current [FlashAttention-2 installation guidance](https://github.com/Dao-AILab/flash-attention#installation-and-features) requires a CUDA 12+ toolkit and supports Ampere, Ada, and Hopper GPUs. Choose an **A100 80 GB or H100 80 GB** for the first 1M-scale run. This is a conservative starting recommendation for the 2B model plus T5 and LE-VAR's two visual KV histories, not a measured minimum. Use `--pn 0.25M` for the first smoke run.

Allocate **at least 100 GB of instance disk**. The Infinity transformer is about 8.82 GB, the VAE about 1.56 GB, and the two selected FLAN-T5-XL safetensors shards about 11.4 GB. Installation, image layers, download metadata, and outputs need additional space. Vast says the disk size selected when creating an instance [cannot be changed later](https://github.com/vast-ai/docs/blob/main/guides/get-started/quickstart.mdx).

Add your SSH public key to Vast if you want SSH access, then use the **exact SSH command shown in your instance page**. Vast's [quickstart](https://github.com/vast-ai/docs/blob/main/guides/get-started/quickstart.mdx) describes keys, templates, and connection. Do not run `docker build` or `docker run` after entering this Docker instance; the selected image is already your environment, and Vast [does not support Docker-in-Docker](https://github.com/vast-ai/docs/blob/main/guides/reference/faq/instances.mdx) there.

## 2. Check CUDA and pull the code

```bash
apt-get update
apt-get install -y git
mkdir -p /workspace
df -h /workspace
nvidia-smi
nvcc --version
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'

cd /workspace
git clone --branch test-query --single-branch https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR
git branch --show-current
test -f datasets/final_dataset_IMBA/data.json
mkdir -p weights results
```

The branch command should print `test-query`. If the repository is already present, run `git checkout test-query && git pull --ff-only origin test-query` from inside it. If GitHub asks for authentication, use your configured SSH key or GitHub credential helper; do not put a personal token in the clone URL or in a notebook.

## 3. Install inference dependencies

The main `requirements.txt` includes training utilities and an old `httpx` pin. For this editor, install the smaller inference set below into the PyTorch image. FlashAttention needs the CUDA **development** image and build tools.

```bash
apt-get install -y build-essential libgl1 libglib2.0-0 libsm6 libxext6
python -m pip install --upgrade pip setuptools wheel
python -m pip install packaging psutil ninja

MAX_JOBS=4 python -m pip install flash-attn --no-build-isolation

python -m pip install \
  'numpy<2' 'torchvision==0.20.1' 'timm==0.9.6' \
  'transformers==4.44.2' 'huggingface_hub>=0.25,<1' \
  safetensors sentencepiece pillow einops pandas \
  opencv-python-headless pyyaml tqdm pytz imageio ftfy beautifulsoup4

python -m pip check
python -c 'import torch, flash_attn, timm, transformers; from infinity.models.levar import edit_image; print("CUDA:", torch.cuda.is_available()); print("imports OK")'
```

If `apt-get` reports that you are not root, run its commands in sections 2 and 3 with `sudo`. The repository imports `flash_attn` even when LE-VAR's edited self-attention uses PyTorch's scaled dot-product attention, so the package must import successfully. Limiting `MAX_JOBS` follows [FlashAttention's build guidance](https://github.com/Dao-AILab/flash-attention#installation-and-features) for machines with limited system RAM.

## 4. Download only the required weights

The files are from [FoundationVision/Infinity](https://huggingface.co/FoundationVision/Infinity/tree/main) and [google/flan-t5-xl](https://huggingface.co/google/flan-t5-xl/tree/main). Run this from `/workspace/LE-VAR`. The T5 allow-list avoids downloading the repository's TensorFlow, Flax, and duplicate PyTorch weight formats.

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download

for filename in ('infinity_2b_reg.pth', 'infinity_vae_d32reg.pth'):
    path = hf_hub_download(
        repo_id='FoundationVision/Infinity',
        filename=filename,
        local_dir='weights',
    )
    print(path)

path = snapshot_download(
    repo_id='google/flan-t5-xl',
    local_dir='weights/flan-t5-xl',
    allow_patterns=[
        'config.json',
        'tokenizer.json',
        'tokenizer_config.json',
        'special_tokens_map.json',
        'spiece.model',
        'model.safetensors.index.json',
        'model-00001-of-00002.safetensors',
        'model-00002-of-00002.safetensors',
    ],
)
print(path)
PY

ls -lh weights/infinity_2b_reg.pth weights/infinity_vae_d32reg.pth
ls -lh weights/flan-t5-xl/model-*.safetensors
```

Hugging Face's [`hf_hub_download` and `snapshot_download`](https://huggingface.co/docs/huggingface_hub/guides/download) save the requested files locally and reuse completed downloads. The model files are large; a tiny `.pth` file usually means an incomplete download or a Git LFS pointer. The script expects `weights/flan-t5-xl` to contain both safetensors shards and their index.

## 5. Run one IMBA case first

Record **38** asks for “A basket of oranges” from the apples image. Start at the smaller 0.25M scale:

```bash
cd /workspace/LE-VAR
python scripts/edit_imba.py \
  --dataset datasets/final_dataset_IMBA \
  --index 38 \
  --pn 0.25M \
  --model-path weights/infinity_2b_reg.pth \
  --vae-path weights/infinity_vae_d32reg.pth \
  --t5-path weights/flan-t5-xl \
  --output results/imba_038.png

ls -lh results/imba_038.png
nvidia-smi
```

The runner crops the input image and mask together, handles background-mask inversion and alternate masks, resizes the edit mask at each Infinity scale, and writes one PNG. Successful execution means the output file exists and can be opened; assess its visual quality separately. For the full-resolution version, rerun with `--pn 1M` and another output filename.

## 6. Run more records

```bash
# First five records, keeping the model loaded once:
python scripts/edit_imba.py \
  --dataset datasets/final_dataset_IMBA \
  --all --limit 5 --pn 0.25M \
  --model-path weights/infinity_2b_reg.pth \
  --vae-path weights/infinity_vae_d32reg.pth \
  --t5-path weights/flan-t5-xl \
  --output results/first_five

# Remove --limit 5 to process all 104 IMBA records.
```

Use `git pull --ff-only origin test-query` inside `/workspace/LE-VAR` when new code is pushed. Save outputs off the instance before destroying it. Vast's [storage guide](https://github.com/vast-ai/docs/blob/main/guides/instances/storage/types.mdx) distinguishes stopped instances, whose container data remains while storage charges continue, from destroyed instances, whose container storage is deleted.

## Common setup problems

| Symptom | Check |
| --- | --- |
| `flash_attn` build fails | Confirm `nvcc --version` reports CUDA 12+, that the image tag ends in `devel`, and that `torch` is 2.5.1 before retrying `MAX_JOBS=4 python -m pip install flash-attn --no-build-isolation`. |
| `CUDA: False` | Confirm Vast attached the GPU to this instance and `nvidia-smi` works. |
| Missing T5 or checkpoint files | Check the exact paths under `weights/`; rerun the selective download block. |
| CUDA out of memory | Retry the smoke test with `--pn 0.06M` or select more VRAM. LE-VAR holds both source and edited KV histories. |
| Missing IMBA file | Check the branch is `test-query` and `datasets/final_dataset_IMBA/data.json` exists. |

The [methodology](LEVAR_METHOD.md) explains the attention routing and bit-code update. The underlying [Infinity README](../README.md) documents the upstream architecture and model zoo.
