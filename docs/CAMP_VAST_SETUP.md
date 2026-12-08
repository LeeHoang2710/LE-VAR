# CAMP on Vast.ai: code, packages, weights, and runs

This guide is for the `camp-mask` branch of LE-VAR. It covers:

1. getting the code from the correct branch,
2. installing PyTorch, FlashAttention, and Python packages,
3. downloading Infinity-2B, its VAE, and FLAN-T5-XL,
4. running CAMP and the legacy baseline,
5. troubleshooting.

CAMP uses only the source image, the user edit mask, and the target prompt. It
does **not** need a source caption or any extra data field.

## 0. Branch, base commit, and patch

| Item | Value |
|---|---|
| Branch | `camp-mask` |
| Base | `origin/test-query` at `637c919` |
| Worktree used to generate the patch | `/home/ubuntu/LE-VAR-camp` |
| Patch | `/home/ubuntu/LE-VAR-camp/camp-mask.patch` |

The branch was created from `origin/test-query`. At the time this guide was
written it had **not been pushed**. Choose one of the options below.

### Option A — the branch is on GitHub

```bash
git ls-remote --exit-code --heads \
  https://github.com/LeeHoang2710/LE-VAR.git camp-mask
```

If that succeeds:

```bash
cd /workspace
git clone --branch camp-mask --single-branch \
  https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR
```

If the repository already exists:

```bash
cd /workspace/LE-VAR
git fetch origin camp-mask
git switch camp-mask
git pull --ff-only origin camp-mask
```

### Option B — apply the patch (current state)

Copy `camp-mask.patch` to the Vast instance, then:

```bash
cd /workspace
git clone --branch test-query --single-branch \
  https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR
git switch -c camp-mask
git apply --check /workspace/camp-mask.patch
git apply /workspace/camp-mask.patch
```

Verify:

```bash
git status --short
test -f infinity/models/camp_mask.py
test -f docs/CAMP.md
python3 -m py_compile infinity/models/camp_mask.py infinity/models/levar.py
```

The patch adds or changes:

```text
README.md
docs/CAMP.md
docs/CAMP_VAST_SETUP.md
docs/LEVAR_METHOD.md
docs/VASTAI_SETUP.md
infinity/models/basic.py
infinity/models/camp_mask.py
infinity/models/levar.py
scripts/edit_imba.py
scripts/run_imba_1m.sh
scripts/setup_vastai.sh
tools/test_camp_mask.py
```

If `git apply --check` fails, the checkout is not at `637c919`. Refresh it with
`git fetch origin test-query && git switch -c camp-mask FETCH_HEAD` before
applying, or use Option A.

### Option C — push the branch from the worktree

Only if you want the branch on GitHub. The worktree has uncommitted changes, so
commit them first:

```bash
cd /home/ubuntu/LE-VAR-camp
git add README.md docs/CAMP.md docs/CAMP_VAST_SETUP.md \
        docs/LEVAR_METHOD.md docs/VASTAI_SETUP.md \
        infinity/models/basic.py infinity/models/camp_mask.py \
        infinity/models/levar.py scripts/edit_imba.py \
        scripts/run_imba_1m.sh scripts/setup_vastai.sh \
        tools/test_camp_mask.py
git commit -m "Implement CAMP mask posterior"
git push -u origin camp-mask
```

Then use Option A.

## 1. Instance requirements

Use a Linux x86-64 instance with:

- an NVIDIA GPU; 80 GB is the safer choice for full 1M inference,
- Python 3.10–3.12,
- CUDA 12 driver,
- at least 100 GB of disk (weights plus outputs).

Check:

```bash
python -V
nvidia-smi
df -h /workspace
```

On a fresh root-owned image, install the system libraries:

```bash
apt-get update
apt-get install -y --no-install-recommends \
  git build-essential libgl1 libglib2.0-0 libsm6 libxext6
```

If you use a Python virtual environment, activate it first and use the same
`python` for every step below.

## 2. Automated setup

After Option A or B, from the repository root:

```bash
cd /workspace/LE-VAR
LEVAR_BRANCH=camp-mask bash scripts/setup_vastai.sh
```

The script:

1. installs the system libraries,
2. installs PyTorch 2.5.1 + torchvision 0.20.1 (CUDA 12.4),
3. checks CUDA,
4. clones or checks out `camp-mask`,
5. installs the Python packages,
6. installs the matching prebuilt FlashAttention wheel,
7. runs `python scripts/download_weights.py`,
8. verifies imports and CUDA.

If the remote `camp-mask` branch does not exist, the script skips `git pull`
and uses the local checkout. This is the expected path after Option B.

## 3. Manual setup

Use this if the automated script fails or you prefer explicit control.

### 3.1 PyTorch

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

The last command must print `True` for CUDA availability.

### 3.2 Python packages

```bash
python -m pip install packaging psutil ninja
python -m pip install \
  'numpy<2' 'timm==0.9.6' \
  'transformers==4.44.2' 'huggingface_hub>=0.25,<1' \
  safetensors sentencepiece pillow einops pandas \
  opencv-python-headless pyyaml tqdm pytz imageio ftfy beautifulsoup4
```

### 3.3 FlashAttention

Install the prebuilt wheel that matches the active Python and PyTorch ABI:

```bash
python - <<'PY'
import subprocess
import sys
import torch

py = f'cp{sys.version_info.major}{sys.version_info.minor}'
if py not in {'cp39', 'cp310', 'cp311', 'cp312', 'cp313'}:
    raise RuntimeError(f'No FlashAttention 2.8.3.post2 wheel for {py}; use Python 3.10-3.12')
abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()
name = f'flash_attn-2.8.3.post2+cu12torch2.5cxx11abi{abi}-{py}-{py}-linux_x86_64.whl'
url = f'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/{name}'
print('Installing', url, flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', url], check=True)
PY
python -m pip check
```

### 3.4 Import check

```bash
python -c 'import torch, flash_attn, timm, transformers; from infinity.models.levar import edit_image; from infinity.models.camp_mask import camp_posterior; print("Imports OK; CUDA:", torch.cuda.is_available())'
```

## 4. Weights

```bash
cd /workspace/LE-VAR
python scripts/download_weights.py
```

This downloads:

```text
weights/infinity_2b_reg.pth
weights/infinity_vae_d32reg.pth
weights/flan-t5-xl/
  config.json
  tokenizer.json
  tokenizer_config.json
  special_tokens_map.json
  spiece.model
  model.safetensors.index.json
  model-00001-of-00002.safetensors
  model-00002-of-00002.safetensors
```

Verify:

```bash
ls -lh weights/
test -s weights/infinity_2b_reg.pth
test -s weights/infinity_vae_d32reg.pth
test -s weights/flan-t5-xl/model.safetensors.index.json
```

The weights are public; no Hugging Face token is normally required.

## 5. Dataset

The IMBA subset is included:

```text
datasets/final_dataset_IMBA/
  data.json
  images/
  masks/
  CPAM-LICENSE
```

Verify:

```bash
test -s datasets/final_dataset_IMBA/data.json
python3 - <<'PY'
import json
records = json.load(open('datasets/final_dataset_IMBA/data.json'))
print('records:', len(records))
print('first:', records[0]['img_name'], '|', records[0]['target_text'])
PY
```

## 6. CAMP unit tests

These are CPU-only and do not load Infinity:

```bash
cd /workspace/LE-VAR
python tools/test_camp_mask.py
```

Expected: 13 tests, `OK`. They cover:

- area coverage vs max-pool over-coverage,
- posterior with no evidence equals the prior,
- attention can lift a canvas cell above 0.5,
- the canvas blocks evidence,
- the prior floor allows growth only inside the canvas,
- the lambda schedule reaches full strength after the probe,
- evidence normalisation and shapes.

## 7. Run CAMP

### 7.1 One case

```bash
cd /workspace/LE-VAR
bash scripts/run_imba_1m.sh --index 40
```

Output:

```text
results/imba_1m_r1_040.png
```

Each PNG contains the original image, the target prompt, and the edited image.

### 7.2 Compare with the legacy grow-only mask

```bash
bash scripts/run_imba_1m.sh --index 40 \
  --mask-mode legacy --output results/legacy_040.png
```

### 7.3 Batch

```bash
bash scripts/run_imba_1m.sh --all --start 40 --limit 5
bash scripts/run_imba_1m.sh --all --retain-filter true --limit 10
bash scripts/run_imba_1m.sh --all --retain-filter false --limit 10
```

Batch output goes to `results/imba_1m_r1/` unless `--output` is given.

### 7.4 CAMP controls

| Flag | Default | Meaning |
|---|---|---|
| `--mask-mode` | `camp` | `camp` or `legacy` |
| `--camp-lambda` | `2.0` | maximum evidence weight |
| `--camp-evidence-start-scale` | `2` | first scale of the lambda ramp |
| `--camp-probe-scale` | `3` | scale index of the target-prompt probe (6x6) |
| `--camp-prior-floor` | `0.2` | weak prior inside the canvas but outside the user mask |
| `--camp-evidence-aggregation` | `mean` | `mean` or `last` when multiple probe maps exist |
| `--identity-scales` | `2` | source scales copied for `retain_object` |
| `--retain-start-scale` | `2` | first scale of source-object attention |
| `--retain-weight` | `0.6` | source-object attention blend |
| `--composition` | `discrete` | discrete bit merge or residual blend |
| `--pixel-composite` | off | rejected in camp mode |

Useful runs:

```bash
# Higher evidence weight: attention can move the mask more
bash scripts/run_imba_1m.sh --index 40 --camp-lambda 3.0

# Lower evidence weight: the user mask dominates
bash scripts/run_imba_1m.sh --index 40 --camp-lambda 1.0

# Hard user-mask prior: attention can refine but cannot grow the mask
bash scripts/run_imba_1m.sh --index 40 --camp-prior-floor 0.0

# Probe earlier: evidence is available from the next scale
bash scripts/run_imba_1m.sh --index 40 --camp-probe-scale 2

# Probe later: the prior drives more of the coarse layout
bash scripts/run_imba_1m.sh --index 40 --camp-probe-scale 4
```

### 7.5 Recommended sanity set

| Index | Image | Why |
|---|---|---|
| 40 | `new_cat_3.jpeg` | pose edits with `retain_object=true` |
| 73 | `egg_tree.jpeg` | tiny mask; tests coarse over-coverage |
| 51 | `cake_1.jpeg` | large mask (65%) |
| 75 | `pizza1.png` | large mask (54%) |
| 52 | `tree_1.jpeg` | large mask, layout-heavy |
| 38 | `apples.jpeg` | object replacement, background preservation |
| 39 | `apples.jpeg` | mask/basket replacement |

Run CAMP and legacy on the same index and seed before changing several knobs.

## 8. What changed

| File | Change |
|---|---|
| `infinity/models/camp_mask.py` | new: area coverage, evidence normalisation, lambda schedule, posterior |
| `infinity/models/levar.py` | CAMP scale loop, prior floor, write mask, probe pass, 1x1 special case |
| `infinity/models/basic.py` | `probe` mode: collect cross-attention without LE-VAR routing |
| `scripts/edit_imba.py` | CAMP CLI flags |
| `scripts/run_imba_1m.sh` | CAMP flags in the wrapper |
| `scripts/setup_vastai.sh` | `LEVAR_BRANCH`, skip pull if the remote branch is absent |
| `docs/CAMP.md` | method, correctness notes, limitations |
| `docs/LEVAR_METHOD.md` | CAMP is the default; legacy is the fallback |
| `docs/VASTAI_SETUP.md` | CAMP default and comparison commands |
| `tools/test_camp_mask.py` | 13 CPU tests |

## 9. Method in one paragraph

At each VAR scale, the target mask is a Bernoulli posterior:

```text
prior_eff = max(user-mask area coverage, prior_floor inside the canvas)
M_t       = sigmoid(logit(prior_eff) + lambda_s * evidence)
```

`evidence` comes from a target-prompt cross-attention probe on the source
prefix at `--camp-probe-scale`. The probe uses the target text everywhere, does
not use edited bits, and restores the source KV cache afterwards. `lambda_s` is
zero before `--camp-evidence-start-scale`, reaches `--camp-lambda` at
`probe_scale + 1`, and stays constant. The write mask is
`max(prior, M_t) > 0.5`, so the old object region remains writable and can
become null-text background. Background edits use the prior only.

## 10. Troubleshooting

### `ModuleNotFoundError: No module named 'timm'`

Install the inference packages:

```bash
python -m pip install 'timm==0.9.6' 'transformers==4.44.2' 'numpy<2'
```

If an IDE reports missing imports but the terminal works, the IDE is using a
different interpreter. Select the Vast Python or venv in the IDE.

### FlashAttention wheel not found

The wheel name depends on the Python version and PyTorch C++ ABI. Use Python
3.10–3.12 and PyTorch 2.5.1; the script computes the correct name. Do not build
FlashAttention with a CUDA 13 compiler.

### CUDA out of memory

Full 1M inference is heavy. Use one record at a time, close other GPU
processes, and prefer an 80 GB GPU. The 40 GB CMP 170HX has not been measured.

### `camp_probe_scale must be a valid scale index`

The 1M schedule has 13 scales (`0..12`). Use `--camp-probe-scale 2`, `3`, or
`4`.

### `pixel_composite is only supported with mask_mode=legacy`

CAMP uses a per-scale posterior, not a single final write region. Use
`--mask-mode legacy` if you need the pixel-composite ablation.

### `git apply --check` fails

The checkout is not at `origin/test-query` `637c919`. Refresh:

```bash
git fetch origin test-query
git switch -c camp-mask FETCH_HEAD
git apply /workspace/camp-mask.patch
```

### `git pull` fails in `setup_vastai.sh`

The script skips the pull when the remote `camp-mask` branch does not exist. If
it still fails, run the manual package and weight steps in sections 3 and 4.

### Weights are missing or incomplete

Rerun:

```bash
python scripts/download_weights.py
```

The script checks file sizes and raises if a checkpoint is incomplete.

### `cv2` / image loading errors

```bash
python -m pip install opencv-python-headless pillow
```

### `torch.cuda.amp.autocast` deprecation warnings

Harmless for this code path; they come from the upstream Infinity code.

## 11. Suggested evaluation

For each index, run CAMP and legacy on the same seed, then report:

- **content**: DINOv2 / CLIP-I cosine on the edited object crop;
- **colour**: HSV histogram distance on the object crop;
- **background**: RMSE / SSIM / LPIPS outside the edit canvas
  (user mask + envelope), not outside the grown target mask;
- **edit**: CLIP-Edited on the target object crop;
- **boundary**: LPIPS or gradient discontinuity at the canvas boundary.

Ablate, one change at a time:

1. `--mask-mode camp` vs `legacy`;
2. `--camp-prior-floor 0.0` vs `0.2`;
3. `--camp-lambda 1.0` vs `2.0` vs `3.0`;
4. `--camp-probe-scale 2` vs `3` vs `4`;
5. `--camp-evidence-start-scale 2` vs the probe scale;
6. `--identity-scales 2` vs `3`;
7. `--retain-weight 0.6` vs `0.8`.

The method can move and shrink the target mask, but the user mask/canvas still
bounds large pose changes. CAMP decides **where** the target is, not **what it
looks like**; identity still needs the source-object retain or a source-logit
anchor.
