# Official CPAM-SDXL on IMBA, then Infinity VAE scales

**For direct CPAM reproduction, use [CPAM_DIRECT_REPRODUCTION.md](CPAM_DIRECT_REPRODUCTION.md).**
The commands below use LE-VAR's paired-output wrapper for the later Infinity
VAE analysis. That wrapper is not the repository's exact dataset command.

The SD1.5 archive is not a validated reproduction of CPAM's published
examples: case 007 has a fragmented background and case 017 does not yawn.
Run two **SDXL smoke cases first** and inspect CPAM's own debug grids before
starting all 104 cases. SDXL uses a different model and 1024×1024 output;
switching the existing SD1.5 result directory or only changing a model path
would be incorrect. The 40 GB GPU has not yet been validated for this code.

## 1. Install on Vast

```bash
cd /workspace
if [ -e LE-VAR/.git ]; then
  git -C LE-VAR fetch origin camp-mask
  git -C LE-VAR switch camp-mask
  git -C LE-VAR pull --ff-only origin camp-mask
else
  git clone --branch camp-mask --single-branch \
    https://github.com/LeeHoang2710/LE-VAR.git LE-VAR
fi
if [ ! -e CPAM/.git ]; then
  git clone https://github.com/vdkhoi20/CPAM.git CPAM
fi
git -C CPAM checkout fac0cc3

python3 -m venv /workspace/venv-cpam-sdxl
source /workspace/venv-cpam-sdxl/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r /workspace/CPAM/requirements.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'

cd /workspace/LE-VAR
mkdir -p results/official_cpam_sdxl_imba
python -m pip freeze > results/official_cpam_sdxl_imba/python_packages.txt
git -C /workspace/CPAM rev-parse HEAD \
  > results/official_cpam_sdxl_imba/cpam_commit.txt
```

The released CPAM requirements are unpinned, so keep `python_packages.txt`
with the outputs. CPAM downloads the official SDXL base checkpoint on first
use. Our runner passes `dtype=float16`, which selects the checkpoint's `fp16`
variant. It runs **one image at a time**; `--chunk-size 8` groups progress and
resume only, and does not require memory for eight images simultaneously.

## 2. Smoke cases, then all 104

```bash
cd /workspace/LE-VAR
source /workspace/venv-cpam-sdxl/bin/activate
python scripts/run_official_cpam_sd15.py --version sdxl \
  --cpam-root /workspace/CPAM --start 7 --limit 1 \
  --debug-grid --resume
python scripts/run_official_cpam_sd15.py --version sdxl \
  --cpam-root /workspace/CPAM --start 17 --limit 1 \
  --debug-grid --resume
```

Check the **raw** targets and debug grids under
`results/official_cpam_sdxl_imba/cases/007_red_car/` and
`.../017_cat_3/`. In the SDXL grid, the first tile is the expanded edit
(the saved raw target), the second is the fixed-mask edit, and the fifth is
the refined mask. Compare the Manhattan background and yawning cat with the
[published CPAM examples](https://github.com/vdkhoi20/CPAM/blob/main/public/qualitative_visualization.jpg).
If either smoke result remains badly distorted, stop and inspect the grid
and `python_packages.txt` before running the full benchmark.

```bash
python scripts/run_official_cpam_sd15.py --version sdxl \
  --cpam-root /workspace/CPAM --chunk-size 8 --debug-grid --resume \
  2>&1 | tee results/official_cpam_sdxl_imba/run.log
find results/official_cpam_sdxl_imba/cases -name cpam_complete.json | wc -l
```

The count must be 104. Each case has a 1024×1024 source, raw target,
debug grid, and metadata. For `retain_object=true`, the official SDXL runner
uses `step_query=3, layer_query=54`; otherwise both are 100. It uses 50
steps, guidance scale 7.5, and mask scale 0.1.

## 3. Re-encode source/target with Infinity's VAE

Use a separate environment so CPAM is released from GPU memory. The
Infinity 2B transformer, T5, and FlashAttention are unnecessary for VAE
re-encoding. `infinity.models` now loads transformer dependencies only when
the transformer itself is requested.

```bash
deactivate
cd /workspace/LE-VAR
python3 -m venv /workspace/venv-infinity-vae
source /workspace/venv-infinity-vae/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'numpy<2' pillow einops safetensors imageio tqdm \
  'huggingface_hub>=0.25,<1'
python -m pip check
mkdir -p weights
python - <<'PY'
from pathlib import Path
from huggingface_hub import hf_hub_download
path = Path(hf_hub_download(
    repo_id='FoundationVision/Infinity',
    filename='infinity_vae_d32reg.pth', local_dir='weights',
))
assert path.stat().st_size > 1_000_000_000, 'Incomplete VAE checkpoint'
print(path, path.stat().st_size)
PY

python scripts/reencode_official_cpam_pairs.py --version sdxl \
  --limit 1 --resume
python scripts/reencode_official_cpam_pairs.py --version sdxl \
  --chunk-size 8 --resume \
  2>&1 | tee results/official_cpam_sdxl_imba/reencode.log
find results/official_cpam_sdxl_imba/reencoded \
  -name reencode_complete.json | wc -l
```

Check the first re-encoded sheet before the full run. Each sheet displays
source and target on two rows across 13 cumulative Infinity VAE scales,
plus the target prompt and given mask. SDXL images are already 1024×1024,
so no upsampling occurs. The final count must be 104.

```bash
cd /workspace/LE-VAR
zip -qr official_cpam_sdxl_imba.zip results/official_cpam_sdxl_imba
```
