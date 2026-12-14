# Run the released CPAM-SDXL benchmark directly

This reproduces the **released runner**, not necessarily the paper's SDXL
method or figures. At commit `fac0cc3`, the SDXL cross-attention controller
skips localized extraction, mask refinement selects all target-prompt tokens
instead of IMBA's `object_prompt`, and retained-object cases use layer 54 even
though the paper describes SDXL middle layers around 30–35. Check a few raw
outputs and debug grids before running all 104 cases.

Use CPAM's own `run_cpam.py` and its bundled IMBA dataset. Do not use
LE-VAR's `scripts/run_official_cpam_sd15.py` when the goal is to reproduce
the released CPAM runner: that script adds per-case seeding, saves a different
output format, and groups cases for resume.

On Vast, install the released code in a CUDA-enabled environment:

```bash
cd /workspace
if [ ! -d CPAM/.git ]; then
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
python -c 'import torch; assert torch.cuda.is_available()'
cd /workspace/CPAM
python run_cpam.py \
  --version sdxl \
  --dataset datasets/final_dataset_IMBA \
  --output results/imba_sdxl
```

The repository's `--dtype auto` default selects float16 for SDXL. The runner
processes all 104 records sequentially with its own per-record settings and
saves CPAM debug grids. It does not set a per-case random seed.

Check the count after completion:

```bash
find /workspace/CPAM/results/imba_sdxl -maxdepth 1 \
  -type f -name '*_result.png' | wc -l
```

The expected count is 104. The released repository does not pin Python
package versions or a model revision, so this reproduces its **released
runner**, not necessarily the exact images in the paper. Save
`python -m pip freeze` and `git rev-parse HEAD` with the results if you need
to compare environments.
