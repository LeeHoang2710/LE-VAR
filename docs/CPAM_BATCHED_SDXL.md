# CPAM-SDXL with one model and a real image batch

> **Released-code benchmark, not a verified reproduction of the paper images.**
> At the pinned CPAM commit, the SDXL attention controller returns the ordinary
> cross-attention output before localized extraction, and the mask-refinement
> token selector receives the full target prompt rather than IMBA's
> `object_prompt`. The paper describes localized extraction and places SDXL's
> preservation schedule around middle layers 30–35, while the released dataset
> runner selects layer 54 for retained objects. Batching keeps the released
> behavior; it does not repair these paper/code differences. Validate output
> quality on a few cases before paying for the full dataset run.

The released CPAM controller assumes one image with three branches: reference,
unconditional, and conditional. `scripts/run_official_cpam_batch.py` batches
inversion and SDXL UNet passes while giving each image its **own unchanged
CPAM attention controller**. Each attention module processes one image's three
branches at a time to reduce peak attention memory. It uses one Python process
and loads one SDXL model. `--batch-size 2` means two images in each inversion
pass and six branches in each editing UNet pass. It is not eight processes and
is not the `--chunk-size 8` progress grouping of the older wrapper.

The controller settings, masks, prompts, inversion, expanded edit, and fixed
edit follow the released [CPAM pipeline](https://github.com/vdkhoi20/CPAM/blob/fac0cc3f553bccea0470fa7f8a77cdb04d76fa5c/cpam_script/pipeline.py).
The outputs are **not bit-identical** to the repository's sequential
`run_cpam.py`: batching changes random VAE samples and floating-point execution.
By default this runner does not set a seed, matching the upstream dataset mode.
Use `--seed N` only if you need repeatable batches during resume.

## Run on Vast

Install CPAM and its SDXL environment from
[OFFICIAL_CPAM_SDXL_INFINITY_SCALES.md](OFFICIAL_CPAM_SDXL_INFINITY_SCALES.md#1-install-on-vast),
then update the LE-VAR `camp-mask` branch. The official CPAM checkout should be
at commit `fac0cc3`.

```bash
cd /workspace/LE-VAR
git switch camp-mask
git pull --ff-only origin camp-mask
source /workspace/venv-cpam-sdxl/bin/activate
python scripts/run_official_cpam_batch.py \
  --cpam-root /workspace/CPAM --batch-size 2 \
  --start 7 --limit 2 --debug-grid --dry-run
python scripts/run_official_cpam_batch.py \
  --cpam-root /workspace/CPAM --batch-size 2 \
  --start 7 --limit 2 --debug-grid
```

Inspect both `target_sdxl.png` files and their `cpam_debug_grid.png` files in
`results/official_cpam_sdxl_imba_batch/cases/`. Case 007 edits the car's
background; case 008 edits a bird. The grid shows the expanded edit, fixed-mask
edit, source mask, initial target mask, and refined mask. Run the full dataset
only after this small batch succeeds:

For a stricter implementation check, run **case 007 at batch size 1** through
both runners with `--seed 0` and compare their `target_sdxl.png` files. Both
set the actual random seed to 7 for that case. Small numerical differences
from slicing are possible, but the images and masks should be visually the
same. Keep these comparison outputs in separate directories:

```bash
python scripts/run_official_cpam_batch.py --cpam-root /workspace/CPAM \
  --batch-size 1 --start 7 --limit 1 --seed 0 \
  --output results/cpam_batch1_parity
python scripts/run_official_cpam_sd15.py --version sdxl \
  --cpam-root /workspace/CPAM --start 7 --limit 1 --seed 0 \
  --output results/cpam_single_parity
python - <<'PY'
from PIL import Image, ImageChops
from pathlib import Path
a = Image.open('results/cpam_batch1_parity/cases/007_red_car/target_sdxl.png').convert('RGB')
b = Image.open('results/cpam_single_parity/cases/007_red_car/target_sdxl.png').convert('RGB')
diff = ImageChops.difference(a, b)
print('same size:', a.size == b.size, 'pixel-difference bbox:', diff.getbbox())
PY
```

If those images differ substantially, stop and inspect the batching code
before running all 104 cases.

Then run the full dataset:

```bash
python scripts/run_official_cpam_batch.py \
  --cpam-root /workspace/CPAM --batch-size 2 \
  --debug-grid --resume \
  2>&1 | tee results/cpam_sdxl_batch.log
find results/official_cpam_sdxl_imba_batch/cases \
  -name cpam_complete.json | wc -l
```

The expected count is 104. A 40 GB GPU may still be unable to fit two SDXL
images; the runner reports CUDA out-of-memory and stops rather than silently
running them one at a time. If batch 2 fits, try 4 in a **new output directory**.
Do not change batch size within an existing resumed run.

To re-encode the finished image pairs with Infinity's VAE, activate the VAE
environment from the scale guide and point the existing script at the batch
output:

```bash
deactivate
source /workspace/venv-infinity-vae/bin/activate
python scripts/reencode_official_cpam_pairs.py --version sdxl \
  --cpam-output results/official_cpam_sdxl_imba_batch \
  --chunk-size 8 --resume
```

The scale sheets are VAE re-encodings of completed images, not intermediate
CPAM denoising steps.
