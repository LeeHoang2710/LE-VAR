# MLN-style Cross-Attention Mask Analysis on Infinity (PIE-Bench)

Branch: **`cpam`**  
Dataset: original PIE-Bench, all **700 cases** in `data/PIE_Bench/`  
Backbone: Infinity-2B (VAR)

The analysis follows the official MLN implementation
(https://github.com/AmirMaEl/MLN, `methods/mln.py`: `edit_mask` /
`word_attention`) adapted to Infinity:

- raw per-prompt-token cross-attention maps from the final scale;
- transformer blocks **3–15 inclusive** (0-based blocks of the 32-block
  Infinity-2B);
- prompt tokens filtered by special tokens + stopwords;
- source/target word maps compared position-by-position after zero-padding;
- normalization `D = (D / max(D)).mean(words); D = D / max(D)`;
- threshold at **q = 0.90**, computed **only inside the given PIE-Bench edit
  mask**;
- output mask is always a subset of the given mask.

## Two scale options

### 1. `SCALE_MODE=last_scale` (default, official MLN code)

- Source image is encoded to exact source bit residuals per scale.
- Scales before the last are teacher-forced on the fixed source prefix for both
  prompts (building the Infinity KV cache); only the final scale (scale 13,
  64×64 for 1M pixels) is used for attention comparison.
- Target-prompt and source-prompt forward passes use the **same fixed source
  prefix**; only prompt conditioning differs.
- Final-scale cross-attention maps are averaged over blocks 3–15 and heads,
  then compared per prompt token.
- This matches the official MLN `edit_mask` / `word_attention` construction.

### 2. `SCALE_MODE=from_scale7`

Paper-style regeneration ablation:

- Scales **1–6** are fixed from the source image (same tokens in both passes).
- Scales **7–12** are generated autoregressively in two separate passes:
  source-prompt pass and target-prompt pass, each using its own prompt and its
  own generated prefix.
- Scale 13 attention is compared between the two regenerated prefixes.
- Sampling uses fixed seed per scale (same RNG seed for both prompt rows),
  temperature `REGEN_TAU` (default 0.5), top-k `REGEN_TOP_K` (900), top-p
  `REGEN_TOP_P` (0.97). No CFG in the diagnostic passes.

## Output

For each case, only two images are written:

```text
<OUT_DIR>/
  <case_id>/
    attention_diff.png    # normalized difference heatmap inside the given mask;
                          # black outside the given mask
    src_with_mask.png     # source image + red output-mask fill + yellow contour
```

No JSON, NPZ, logs, or other files are written per case.

## 1. Pull code

On the GPU server:

```bash
cd /workspace/LE-VAR

git fetch origin cpam
git checkout cpam
git pull origin cpam
```

Fresh clone alternative:

```bash
git clone -b cpam https://github.com/LeeHoang2710/LE-VAR.git /workspace/LE-VAR
cd /workspace/LE-VAR
```

The PIE-Bench images, prompts, RLE mapping and decoded masks are already in
`data/PIE_Bench/`.

## 2. Setup Python packages + weights (server only)

**Do not install packages into `/home/ubuntu/...` Python or virtualenvs.**
Use `/venv/main` if it exists, otherwise create `/workspace/levar-venv`.

```bash
cd /workspace/LE-VAR

# choose server venv
if [ -f /venv/main/bin/activate ]; then
  VENV=/venv/main
else
  VENV=/workspace/levar-venv
  python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"

python3 -m pip install -U pip

# CUDA torch (skip if torch with CUDA is already installed)
python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || \
python3 -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124

# minimal packages for this analysis (flash_attn is optional; basic.py has SDPA fallback)
python3 -m pip install \
  "transformers==4.49.0" \
  "timm==0.9.6" \
  huggingface_hub \
  sentencepiece \
  protobuf \
  safetensors \
  einops \
  imageio \
  opencv-python-headless \
  pandas \
  pillow \
  pyyaml \
  pytz \
  tqdm \
  numpy
```

Download the three model components into `weights/`:

```bash
cd /workspace/LE-VAR
mkdir -p weights

curl -L --fail -o weights/infinity_2b_reg.pth \
  https://huggingface.co/FoundationVision/Infinity/resolve/main/infinity_2b_reg.pth

curl -L --fail -o weights/infinity_vae_d32reg.pth \
  https://huggingface.co/FoundationVision/Infinity/resolve/main/infinity_vae_d32reg.pth

# flan-t5-xl (choose one)
hf download google/flan-t5-xl --local-dir weights/flan-t5-xl
# or: huggingface-cli download google/flan-t5-xl --local-dir weights/flan-t5-xl
```

Sanity check imports, CUDA, and weights:

```bash
cd /workspace/LE-VAR
source "${VENV:-/venv/main}/bin/activate"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

python3 - <<'PY'
import os, torch, timm, transformers
import numpy, PIL, cv2, pandas, einops, sentencepiece
assert torch.cuda.is_available(), "CUDA GPU not visible"
need = [
    "weights/infinity_2b_reg.pth",
    "weights/flan-t5-xl",
]
for p in need:
    assert os.path.exists(p), f"missing {p}"
assert any(f.startswith("infinity_vae_d32") and f.endswith(".pth")
           for f in os.listdir("weights")), "missing infinity VAE weights"
print("setup OK:", torch.__version__, transformers.__version__, timm.__version__)
PY
```

## 3. Run commands

Set `CASES` to `5`, `20`, or `all` (700). Set `SCALE_MODE` to `last_scale` or
`from_scale7`. Use a different `OUT_DIR` for each run.

### 5 cases

```bash
cd /workspace/LE-VAR

CASES=5 SCALE_MODE=last_scale \
OUT_DIR=outputs/pie_mln_last_5 \
bash scripts/pie_mln_mask.sh

CASES=5 SCALE_MODE=from_scale7 \
OUT_DIR=outputs/pie_mln_from7_5 \
bash scripts/pie_mln_mask.sh
```

### 20 cases

```bash
CASES=20 SCALE_MODE=last_scale \
OUT_DIR=outputs/pie_mln_last_20 \
bash scripts/pie_mln_mask.sh

CASES=20 SCALE_MODE=from_scale7 \
OUT_DIR=outputs/pie_mln_from7_20 \
bash scripts/pie_mln_mask.sh
```

### All 700 cases

```bash
CASES=all SCALE_MODE=last_scale \
OUT_DIR=outputs/pie_mln_last_all \
bash scripts/pie_mln_mask.sh

CASES=all SCALE_MODE=from_scale7 \
OUT_DIR=outputs/pie_mln_from7_all \
bash scripts/pie_mln_mask.sh
```

### Optional overrides

```bash
# process a slice (start, count)
START=100 CASES=20 SCALE_MODE=last_scale OUT_DIR=outputs/pie_mln_slice bash scripts/pie_mln_mask.sh

# specific PIE case ids (comma-separated)
IDS=514000000002,000000000003 SCALE_MODE=last_scale \
OUT_DIR=outputs/pie_mln_ids bash scripts/pie_mln_mask.sh

# change q / layers / regen cutoff
MLN_Q=0.90 LAYER_START=3 LAYER_END=15 REGEN_START=7 \
CASES=5 SCALE_MODE=last_scale OUT_DIR=outputs/pie_mln_test bash scripts/pie_mln_mask.sh

# overwrite already-finished cases
OVERWRITE=1 CASES=5 SCALE_MODE=last_scale OUT_DIR=outputs/pie_mln_last_5 bash scripts/pie_mln_mask.sh
```

Environment defaults used by `scripts/pie_mln_mask.sh`:

```text
PIE_ROOT=data/PIE_Bench
CASES=all                    # 5 | 20 | all
SCALE_MODE=last_scale        # last_scale | from_scale7
REGEN_START=7                # 1-based first generated scale for from_scale7
LAYER_START=3                # 0-based inclusive
LAYER_END=15                 # 0-based inclusive -> blocks 3..15
MLN_Q=0.90                   # quantile threshold inside given PIE mask
REGEN_TAU=0.5 REGEN_TOP_K=900 REGEN_TOP_P=0.97 REGEN_SEED=0
```

## What is different from official MLN code

The mask math and scale modes follow the official MLN code, adapted for Infinity:

- Infinity uses T5 tokenization instead of CLIP, so stopword filtering is
  applied to T5 SentencePiece tokens and source/target prompts are filtered
  independently (official code uses the source word list for both).
- Infinity-2B has 32 blocks; this experiment uses blocks 3–15 inclusive, as
  requested (MLN's Switti experiment used blocks 3–27 of 30).
- `q=0.90` is used as requested (official MLN presets use q=0.80 at 512 px and
  q=0.63 at 1024 px).
- Thresholding is restricted to the given PIE-Bench mask as requested (official
  MLN discovers masks without a given mask).
- `from_scale7` is the paper's regeneration-cutoff ablation addition; official
  `methods/mln.py: edit_mask` only implements the last-scale fixed-prefix path.

## Files

- `infinity/models/mln_mask.py` — standalone Infinity MLN mask engine (`last_scale`, `from_scale7`)
- `infinity/models/pie_mask_utils.py` — MLN word filtering/diff math + ROI normalization/heatmap/overlay
- `tools/run_pie_mln_mask.py` — PIE-Bench runner
- `scripts/pie_mln_mask.sh` — server run script
- `tools/test_pie_mln_mask.py` — CPU-only tests (utils + mock Infinity forward for both modes)
