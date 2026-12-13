# Official CPAM-SD1.5 on IMBA, then Infinity VAE scales

This experiment uses the **official CPAM diffusion editor** at the pinned
repository commit `fac0cc3`. It is separate from this branch's CAMP mask
implementation in Infinity. First produce one raw edited image for each of
the 104 IMBA records. Then encode each CPAM source/edited pair with the
Infinity 32-bit VAE and decode cumulative residuals $R_1+\cdots+R_k$ for
all 13 scales.

The official CPAM dataset loop accepts `--limit` but processes records one at
a time. Its attention controller assumes one image's prompt and mask, so the
scripts here use **chunks of eight sequential cases, GPU image batch size 1**.
There are 13 chunks for 104 cases. A true tensor batch of eight is not
supported by the released CPAM code and has not been validated on 40 GB. The
released SD1.5 loader runs in float32, so its `--dtype` flag does not lower
SD1.5 memory use. Check the one-case smoke result before starting the long run.

## 1. Get code and install CPAM

On Vast, keep CPAM and Infinity in separate Python environments so each model
is released from GPU memory before the next stage:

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

python -m venv --system-site-packages /workspace/venv-cpam
source /workspace/venv-cpam/bin/activate
python -m pip install -r /workspace/CPAM/requirements.txt
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

Use the existing CUDA-enabled base environment when creating the CPAM venv.
The CUDA check must print `True`. CPAM downloads its default SD1.5 Diffusers
checkpoint on the first real run unless already cached.

## 2. Smoke test and run all 104 CPAM cases

Run from the LE-VAR root while the CPAM environment is active:

```bash
cd /workspace/LE-VAR
mkdir -p results
python scripts/run_official_cpam_sd15.py --cpam-root /workspace/CPAM \
  --chunk-size 8 --limit 1 --dry-run
python scripts/run_official_cpam_sd15.py --cpam-root /workspace/CPAM \
  --chunk-size 8 --limit 1 --resume
```

Check `results/official_cpam_sd15_imba/cases/000_dog2_standing/target_sd15.png`.
Then process the whole dataset with the same output directory:

```bash
python scripts/run_official_cpam_sd15.py --cpam-root /workspace/CPAM \
  --chunk-size 8 --resume 2>&1 | tee results/cpam_sd15_run.log
```

This loads SD1.5 once per process and runs cases sequentially. If Vast stops,
repeat the same command; completed cases are skipped. Each case stores a
512×512 `source_sd15.png`, a raw `target_sd15.png`, and
`cpam_complete.json`. The wrapper follows the official IMBA settings:
`step_query=3, layer_query=7` when `retain_object=true`, otherwise both 100.
It uses CPAM's default 50 steps, guidance scale 7.5, and mask scale 0.1.

## 3. Re-encode the pairs with Infinity's VAE

Leave the CPAM environment. Create a separate environment for the Infinity
VAE. Use Python 3.10–3.12 on a Linux x86-64 CUDA instance. These are the full
commands for this stage, including the **VAE checkpoint only**. The
Infinity-2B transformer, T5, and FlashAttention are not needed.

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
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
from infinity.models.bsq_vae.vae import vae_model
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
print('Infinity VAE imports OK; scales:',
      len(dynamic_resolution_h_w[1.0]['1M']['scales']))
PY

mkdir -p weights
python - <<'PY'
from pathlib import Path
from huggingface_hub import hf_hub_download
path = Path(hf_hub_download(
    repo_id='FoundationVision/Infinity',
    filename='infinity_vae_d32reg.pth',
    local_dir='weights',
))
assert path.stat().st_size > 1_000_000_000, 'Incomplete VAE checkpoint'
print('Infinity VAE ready:', path, path.stat().st_size, 'bytes')
PY

python scripts/reencode_official_cpam_pairs.py \
  --chunk-size 8 --limit 1 --resume
```

Check `results/official_cpam_sd15_imba/reencoded/000_dog2_standing/reencoded_scales.png`.
Then re-encode all pairs:

```bash
python scripts/reencode_official_cpam_pairs.py \
  --chunk-size 8 --resume 2>&1 | tee results/cpam_reencode_run.log
```

CPAM-SD1.5 outputs 512×512 images. For the requested **13-scale Infinity 1M
schedule**, both source and edited images are resized identically to 1024×1024
before VAE encoding. This adds no new image detail. Each sheet has source and
target rows across scales 1–13, the target prompt above them, and the given
mask at the left. The same folder also contains individual stage PNGs,
`given_mask.png`, and full-size final VAE reconstructions. These are
**re-encodings of the completed images**, not CPAM diffusion steps or Infinity
generation steps.

Verify both stages finished:

```bash
find results/official_cpam_sd15_imba/cases -name cpam_complete.json | wc -l
find results/official_cpam_sd15_imba/reencoded -name reencode_complete.json | wc -l
```

Both counts should be `104`. Archive the results with:

```bash
cd /workspace/LE-VAR
zip -qr official_cpam_sd15_imba.zip results/official_cpam_sd15_imba
```
