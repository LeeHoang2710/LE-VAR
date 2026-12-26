# Complete Setup Guide — AREdit on IMBA (cpam branch)

This document contains every step needed to run **AREdit on IMBA** with the newly
manually labeled source prompts, from a fresh GPU server to final CPAM-style
metrics.

## 0. What you are running

- Method: **AREdit** (training-free text-guided editing for VAR / Infinity)
- Dataset: **IMBA** — 104 records, 46 images, 62 mask files
- Source prompts: **new manually labeled prompts** in `data/IMBA/source_prompts.json`
- Backbone: **Infinity-2B** (default); Infinity-8B optional
- Output per case: edited image, source image, VAE recon, mask, side-by-side comparison, meta JSON
- Evaluation: CPAM Table-II metrics — CLIP, LPIPS, DreamSim (DS), background RMSE

Repository branch:

```text
origin/cpam
```

---

## 1. Server requirements

- Linux GPU server with NVIDIA CUDA GPU (recommended ≥ 24 GB VRAM for 2B)
- Internet access for package and weight download
- Python ≥ 3.10
- `git`
- ~10 GB free disk space for weights + outputs

---

## 2. Clone / update the repository

```bash
cd /workspace
git clone -b cpam https://github.com/LeeHoang2710/LE-VAR.git /workspace/LE-VAR
cd /workspace/LE-VAR
```

If the repository already exists:

```bash
cd /workspace/LE-VAR
git fetch origin cpam
git checkout cpam
git pull origin cpam
```

The `cpam` branch contains:

```text
data/IMBA/final_dataset_IMBA/      # IMBA data.json, images/, masks/
data/IMBA/source_prompts.json      # new manually labeled source prompts (104 records)
infinity/models/aredit_editor.py   # AREdit implementation
tools/run_imba_aredit.py           # IMBA runner
tools/eval_imba_cpam.py            # CPAM Table-II evaluator
tools/test_imba_aredit.py          # CPU mock test
scripts/imba_aredit.sh             # run wrapper
scripts/eval_imba_aredit.sh        # evaluation wrapper
docs/IMBA_AREDIT.md                # method notes
```

Verify they exist:

```bash
ls data/IMBA/final_dataset_IMBA/data.json
ls data/IMBA/source_prompts.json
```

---

## 3. Python virtual environment

Use `/venv/main` if it already exists on the server; otherwise create a
project venv at `/workspace/levar-venv`.

```bash
cd /workspace/LE-VAR

if [ -f /venv/main/bin/activate ]; then
  VENV=/venv/main
else
  VENV=/workspace/levar-venv
  python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
```

Upgrade pip and install PyTorch CUDA build (skip if CUDA PyTorch is already installed):

```bash
python3 -m pip install -U pip
python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || \
python3 -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
```

Install runtime packages:

```bash
python3 -m pip install \
  "transformers==4.49.0" "timm==0.9.6" huggingface_hub sentencepiece \
  protobuf safetensors einops imageio opencv-python-headless pandas pillow \
  pyyaml pytz tqdm numpy
```

Install evaluation metric packages:

```bash
python3 -m pip install lpips dreamsim
```

`flash_attn` is optional; the code falls back to PyTorch SDPA if unavailable.

Verify:

```bash
python3 -c "import torch, transformers, timm; print(torch.__version__, torch.cuda.is_available())"
python3 -c "import lpips, dreamsim; print('metrics packages ok')"
```

---

## 4. Download Infinity-2B weights and FLAN-T5-XL

The scripts expect weights under:

```text
/workspace/LE-VAR/weights/
```

Default files for Infinity-2B:

```bash
cd /workspace/LE-VAR
mkdir -p weights

curl -L --fail -o weights/infinity_2b_reg.pth \
  https://huggingface.co/FoundationVision/Infinity/resolve/main/infinity_2b_reg.pth

curl -L --fail -o weights/infinity_vae_d32reg.pth \
  https://huggingface.co/FoundationVision/Infinity/resolve/main/infinity_vae_d32reg.pth

# Option A: huggingface CLI (new versions)
hf download google/flan-t5-xl --local-dir weights/flan-t5-xl

# Option B: old CLI
# huggingface-cli download google/flan-t5-xl --local-dir weights/flan-t5-xl
```

Check:

```bash
ls -lh weights/infinity_2b_reg.pth weights/infinity_vae_d32reg.pth
ls weights/flan-t5-xl
```

If weights are stored elsewhere, set:

```bash
export WEIGHTS_DIR=/path/to/weights
export MODEL_PATH=/path/to/infinity_2b_reg.pth
export VAE_PATH=/path/to/infinity_vae_d32reg.pth
```

### Optional: Infinity-8B

```bash
MODEL=8b \
WEIGHTS_DIR=/path/to/weights \
bash scripts/imba_aredit.sh
```

For 8B, the script expects:

```text
<WEIGHTS_DIR>/infinity_8b_weights/
<WEIGHTS_DIR>/infinity_vae_d56_f8_14_patchify.pth
<WEIGHTS_DIR>/flan-t5-xl/
```

---

## 5. Verify dataset and new source prompts

Run these checks:

```bash
cd /workspace/LE-VAR
python3 - <<'PY'
import json
recs = json.load(open('data/IMBA/final_dataset_IMBA/data.json'))
src = json.load(open('data/IMBA/source_prompts.json'))
print('IMBA records:', len(recs))
print('source prompt records:', len(src))
assert len(recs) == 104
assert len(src) == 104
assert all(str(r.get('source_prompt', '')).strip() for r in src)
print('retain true:', sum(bool(r['retain_object']) for r in recs))
print('retain false:', sum(not bool(r['retain_object']) for r in recs))
print('ok')
PY
```

Expected:

```text
IMBA records: 104
source prompt records: 104
retain true: 42
retain false: 62
ok
```

Important: the runner reads **only**
`data/IMBA/source_prompts.json`. If you later edit source prompts in the local
HTML viewer, copy the updated file into this path on the server:

```bash
# from local machine
scp /home/ubuntu/Hoang/imba_bench_viewer/source_prompts.json \
  user@server:/workspace/LE-VAR/data/IMBA/source_prompts.json
```

Or point the runner directly to another path:

```bash
SOURCE_PROMPT_FILE=/path/to/source_prompts.json \
  bash scripts/imba_aredit.sh
```

Mask rules handled automatically by the runner:

- `foreground` / `object` records: white mask = edit region
- `background` records: runner inverts the given mask so the complement is edited
- `retain_object` is used for filtering/reporting only; AREdit itself is one unified rule

---

## 6. Sanity test without GPU weights

CPU mock test:

```bash
cd /workspace/LE-VAR
source "${VENV:-/venv/main}/bin/activate" 2>/dev/null || true
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python3 tools/test_imba_aredit.py
```

Expected:

```text
IMBA AREdit CPU mock tests passed
```

---

## 7. Smoke test 4 cases on GPU

Start with 4 retained-object foreground cases:

```bash
cd /workspace/LE-VAR
source "${VENV:-/venv/main}/bin/activate" 2>/dev/null || true
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

RETAIN_FILTER=true OBJECT_FILTER=foreground LIMIT=4 \
  OUT_DIR=outputs/imba_aredit_smoke OVERWRITE=1 \
  bash scripts/imba_aredit.sh
```

Check outputs:

```bash
ls outputs/imba_aredit_smoke
ls outputs/imba_aredit_smoke/000_dog2_standing
```

Look at:

```text
outputs/imba_aredit_smoke/compare_sheet.png
```

or individual:

```text
outputs/imba_aredit_smoke/<idx>_<image>/compare.png
```

---

## 8. Run all 104 IMBA cases

```bash
cd /workspace/LE-VAR
source "${VENV:-/venv/main}/bin/activate" 2>/dev/null || true
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

OUT_DIR=outputs/imba_aredit_all OVERWRITE=1 \
  bash scripts/imba_aredit.sh
```

Run only one split:

```bash
# retain_object=true (42 cases, pose/attribute identity)
RETAIN_FILTER=true OUT_DIR=outputs/imba_aredit_retain \
  OVERWRITE=1 bash scripts/imba_aredit.sh

# retain_object=false (62 cases, add/delete/replace/background)
RETAIN_FILTER=false OUT_DIR=outputs/imba_aredit_free \
  OVERWRITE=1 bash scripts/imba_aredit.sh
```

Run by IMBA index or image stem:

```bash
IDS=0,1,8,17,35,40 LIMIT=-1 \
  OUT_DIR=outputs/imba_aredit_ids OVERWRITE=1 \
  bash scripts/imba_aredit.sh
```

---

## 9. Important AREdit settings

Environment variables understood by `scripts/imba_aredit.sh`:

| Variable | Default | Meaning |
|---|---:|---|
| `MODEL` | `2b` | `2b` or `8b` |
| `WEIGHTS_DIR` | `weights` | weights directory |
| `DATA_ROOT` | `data/IMBA/final_dataset_IMBA` | IMBA dataset root |
| `SOURCE_PROMPT_FILE` | `data/IMBA/source_prompts.json` | new source prompts |
| `OUT_DIR` | `outputs/imba_aredit` | output directory |
| `START` | `0` | skip first N selected records |
| `LIMIT` | `-1` | max number of records (`-1` = all) |
| `IDS` | empty | comma list of IMBA indices or image stems |
| `RETAIN_FILTER` | `all` | `all`, `true`, `false` |
| `OBJECT_FILTER` | `all` | `all`, `foreground`, `background`, `object` |
| `OVERWRITE` | `0` | `1` = overwrite existing outputs |
| `RETAIN_GAMMA` | `3` | source scales copied when `retain_object=true` (keep scales 1–3) |
| `FREE_GAMMA` | `0` | source scales copied when `retain_object=false` (edit from scale 1) |
| `TAU_DROP` | `0.2` | AREdit probability-drop threshold |
| `MASK_MODE` | `given` | `given` raw given mask as user mask, `bound` dilated, `none` no spatial mask |
| `MASK_BOUND` | `0.3` | dilation factor for `bound` |
| `ATTENTION_CONTROL` | `0` | `1` = reuse source attention for shared prompt tokens |
| `ATTENTION_MAX_RES` | `16` | apply attention control up to this token-grid resolution |
| `CFG` | `4` (2B) | Infinity CFG scale |
| `TAU` | `0.5` (2B) | sampling temperature |
| `TOP_K` | `900` | top-k sampling |
| `TOP_P` | `0.97` | top-p sampling |
| `SEED` | `0` | random seed |
| `SHEET_COLS` | `2` | contact-sheet columns |
| `SHEET_CELL_WIDTH` | `900` | contact-sheet cell width |
| `SHEET_MAX_CASES` | `40` | max cases per contact-sheet image |
| `SAVE_ADAPTIVE_MASKS` | `1` | save per-scale adaptive/final mask visualizations and npz |

### Recommended variants

```bash
# default: retain=true keeps scales 1-3; retain=false edits from scale 1
RETAIN_GAMMA=3 FREE_GAMMA=0 TAU_DROP=0.2 MASK_MODE=given ATTENTION_CONTROL=0

# large-area edit with attention control
TAU_DROP=0.1 ATTENTION_CONTROL=1 ATTENTION_MAX_RES=16 MASK_MODE=given

# dilated user mask option
TAU_DROP=0.2 MASK_MODE=bound MASK_BOUND=0.3 ATTENTION_CONTROL=0
```

Example with attention control:

```bash
TAU_DROP=0.1 ATTENTION_CONTROL=1 MASK_MODE=given \
  OUT_DIR=outputs/imba_aredit_ac OVERWRITE=1 \
  bash scripts/imba_aredit.sh
```

---

## 10. Output structure

```text
<OUT_DIR>/
  compare_sheet.png            # or compare_sheet_001.png, _002.png, ...
  <idx>_<image_stem>/
    edited.png                 # AREdit edited image
    source.png                 # resized/cropped source image at edit resolution
    recon.png                  # VAE reconstruction of source (floor)
    mask.png                   # edit mask actually used (white = edit)
    compare.png                # source | source+mask | edited
    adaptive_mask_scales.png   # raw adaptive mask vs final mask per scale
    adaptive_mask_final.png    # final-scale adaptive/final overlays
    adaptive_masks.npz         # full per-scale per-bit masks
    meta.json                  # prompts, config, per-scale AREdit stats
```

### Adaptive fine-grained mask display

AREdit always computes the adaptive probability-drop mask per token and per bit:

```text
adaptive_mask = (P_src[source_bit] - P_tgt[source_bit]) > TAU_DROP
final_mask    = adaptive_mask AND user_spatial_mask   # MASK_MODE=bound/given
final_mask    = adaptive_mask                         # MASK_MODE=none
```

Saved per case:

- `adaptive_mask_scales.png`: rows = scales; columns = raw adaptive mask,
  user mask (given mask at this grid), final mask = adaptive AND user mask,
  mean probability drop. Each row shows `scale`, grid, `adaptive_frac`,
  `edit_frac`, `drop_mean`.
- `adaptive_mask_final.png`: final-scale `source | user mask overlay | raw adaptive overlay | final overlay`.
- `adaptive_masks.npz`: full per-scale per-bit masks
  `scale_XX_adaptive_bits`, `scale_XX_final_bits`,
  `scale_XX_adaptive_map`, `scale_XX_user_mask_map`,
  `scale_XX_final_map`, `scale_XX_drop_map`.
- `meta.json` per-scale scalars `adaptive_frac`, `edit_frac`, `drop_mean`, `user_frac`, `spatial_frac`.

Per-case scale schedule:
- `retain_object=true`: `RETAIN_GAMMA=3` — source scales 1–3 copied exactly; edit starts at scale 4.
- `retain_object=false`: `FREE_GAMMA=0` — no source copy; edit starts at scale 1.
For copied scales, `reused=True` and the adaptive/final mask maps are zero.
Set `SAVE_ADAPTIVE_MASKS=0` to disable saving these mask visualizations.

`meta.json` contains:

- IMBA index, image name, object type, `retain_object`
- new source prompt and target prompt
- mask mode, mask edit area
- `gamma` used for this case, `tau_drop`, CFG, tau, top-k, top-p, seed
- per-scale AREdit `reused`, `adaptive_frac`, `edit_frac`, `drop_mean`, `user_frac`

---

## 11. CPAM Table-II metrics evaluation

### Install metric packages

```bash
source "${VENV:-/venv/main}/bin/activate" 2>/dev/null || true
python3 -m pip install lpips dreamsim
```

### Evaluate outputs

```bash
cd /workspace/LE-VAR
OUT_DIR=outputs/imba_aredit_all bash scripts/eval_imba_aredit.sh
```

Or directly:

```bash
python3 tools/eval_imba_cpam.py outputs/imba_aredit_all \
  --data data/IMBA/final_dataset_IMBA/data.json \
  --out outputs/imba_aredit_all/cpam_metrics.csv
```

Output CSV:

```text
outputs/imba_aredit_all/cpam_metrics.csv
```

The script prints per-run and per-group means for:

```text
all
retain      # retain_object=true (42)
replace     # retain_object=false foreground/object (55 + 1)
background  # retain_object=false background (6)
```

Metrics:

- **CLIP ↑**: CLIPScore(edited image, target prompt) ×100
- **LPIPS ↓**: AlexNet LPIPS on preserved background
- **DS ↓**: DreamSim on preserved background
- **RMSE ↓**: RMSE (0–255) on preserved background pixels

Reference values from CPAM Table II (IMBA, all 104):

```text
CPAM-SDXL : 29.77 / 0.118 / 0.044 / 18.90
CPAM-SD1.5: 29.26 / 0.180 / 0.072 / 23.42
PnP       : 29.03 / 0.238 / 0.075 / 24.36
```

If `dreamsim` or `lpips` are not installed, compute CLIP/RMSE only:

```bash
SKIP_LPIPS=1 SKIP_DREAMSIM=1 \
  OUT_DIR=outputs/imba_aredit_all bash scripts/eval_imba_aredit.sh
```

Skip recon floor row:

```bash
NO_RECON=1 OUT_DIR=outputs/imba_aredit_all bash scripts/eval_imba_aredit.sh
```

Evaluate multiple runs at once:

```bash
python3 tools/eval_imba_cpam.py \
  outputs/imba_aredit_all outputs/imba_aredit_ac \
  --data data/IMBA/final_dataset_IMBA/data.json \
  --out outputs/aredit_metrics_all.csv
```

---

## 12. Troubleshooting

### `CUDA not available`

Reinstall CUDA PyTorch:

```bash
python3 -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
```

### `Infinity model not found` / `VAE not found` / `text encoder not found`

Set paths explicitly:

```bash
WEIGHTS_DIR=/path/to/weights \
MODEL_PATH=/path/to/infinity_2b_reg.pth \
VAE_PATH=/path/to/infinity_vae_d32reg.pth \
bash scripts/imba_aredit.sh
```

### `missing new source_prompt for IMBA index ...`

The runner requires a non-empty source prompt for every record in
`data/IMBA/source_prompts.json`. Check the index exists and is non-empty.

### `lpips` / `dreamsim` unavailable

```bash
python3 -m pip install lpips dreamsim
```

or run partial evaluation with `SKIP_LPIPS=1 SKIP_DREAMSIM=1`.

### Outputs not regenerated

By default existing `edited.png`/`compare.png` are skipped:

```bash
OVERWRITE=1 bash scripts/imba_aredit.sh
```

### Out of memory

- reduce run subset with `LIMIT=10` first
- close other GPU jobs
- use a larger GPU
- if needed, run directly with a smaller `--pn` than the script default `1M`

---

## 13. Quick one-script checklist

```bash
cd /workspace/LE-VAR
source "${VENV:-/venv/main}/bin/activate" 2>/dev/null || true
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# 1. data check
python3 -c "import json; print(len(json.load(open('data/IMBA/final_dataset_IMBA/data.json'))), len(json.load(open('data/IMBA/source_prompts.json'))))"

# 2. mock test
python3 tools/test_imba_aredit.py

# 3. smoke run
RETAIN_FILTER=true OBJECT_FILTER=foreground LIMIT=4 \
  OUT_DIR=outputs/imba_aredit_smoke OVERWRITE=1 \
  bash scripts/imba_aredit.sh

# 4. full run
OUT_DIR=outputs/imba_aredit_all OVERWRITE=1 \
  bash scripts/imba_aredit.sh

# 5. evaluate
OUT_DIR=outputs/imba_aredit_all bash scripts/eval_imba_aredit.sh
```
