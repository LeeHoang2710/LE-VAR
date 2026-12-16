# edit1 experiment: keep 3 scales, AREdit bit mask on scales 4–6, freeze the target mask after scale 6

Branch `edit1` forks `origin/edit` and adds an experiment on top of the coarse-to-fine editor
(`infinity/models/cpam_editor.py`). For the complete step-by-step description of the current
pipeline, see [`EDIT1_METHOD_DETAIL.md`](EDIT1_METHOD_DETAIL.md).

## Settings

Scale indices in this code are **zero-based**:

```
s0=1x1, s1=2x2, s2=4x4, s3=6x6, s4=8x8, s5=12x12, s6=16x16, s7=20x20, s8=24x24, ... s12=64x64
```

One-based scales used in the discussion: scale 4 = `s3` (6×6), scale 5 = `s4` (8×8),
scale 6 = `s5` (12×12).

The run script is [`scripts/edit1_aredit.sh`](../scripts/edit1_aredit.sh). It sets:

| Setting | Value | Meaning |
|---|---|---|
| `KEEP_SCALES` | 3 | copy source residuals for `s0-s2` (1×1, 2×2, 4×4) |
| `AREDIT_MASK` | 1 | enable AREdit per-bit source-vs-target probability-drop mask |
| `AREDIT_START_SCALE` | 2 | first AREdit bit-mask scale: `s2` = 4×4 (one-based scale 3) |
| `AREDIT_END_SCALE` | 5 | last AREdit bit-mask scale: `s5` = 12×12 (one-based scale 6), inclusive |
| `AREDIT_BIT_THRESH` | 0.05 | `tau` in `p_src(source_bit) - p_tgt(source_bit) > tau` |
| `AREDIT_INIT_COVERAGE` | 0 | disabled (coverage-floor forcing was removed; it over-expanded the spatial mask) |
| `AREDIT_REASSEMBLY` | 1 | source-anchored bit reassembly from `s2-s5`: gate `M0` at `s2`, `T` at `s3-s5` |
| `AREDIT_FLIP_MAX_PROB` | 0.25 | flip a source bit only if target probability of it is ≤ 0.25 (strong opposite) |
| `LOOSE_FREE_LAST_KEEP` | 1 | free the last kept coarse scale (`s2`, 4×4) **inside** the loose canvas; source outside |
| `REFINE_CLOSE_PX` | 8 | morphological closing radius (px) on `T` to fill holes/gaps |
| `REFINE_OBSERVE_START` | 3 | observe CA/D maps from `s3` (no refinement on copied source scales) |
| `REFINE_APPLY_START` | 3 | update the spatial target mask `T` from `s3` |
| `REFINE_END_SCALE` | 6 | stop modifying `T` after zero-based `s5` (one-based scale 6); later scales are frozen |
| `REFINE_BOUND` | 0.2 | dilation of `M0` used as the spatial growth bound (`2 * 0.2 * sqrt(area)`) |
| `LOOSE_REGION` | bound | coarse freedom inside the dilated M0 bound until `s3` mask is formed |
| `RETAIN_MODE` / `RETAIN_START_SCALE` / `RETAIN_SRC_MIN_SCALE` | soft / 6 / 0 | soft source-object retain starts from `s6` (16×16), after the mask is frozen |

## What changes in code

### 1. AREdit drop mask (`aredit_bit_drop`)

Rows E, U, and S are available (`n_rows = 3` whenever `aredit_mask` is on, because
`EditConfig.needs_source_row` includes it; row S is the exact source stream, teacher-forced with the source
bits under the null prompt).

At each scale in `[aredit_start_scale, aredit_end_scale]`, before CFG and temperature:

```
p_tgt = softmax(logits_E) at the source bit label
p_src = softmax(logits_S) at the source bit label
drop  = p_src - p_tgt
editable_bit = drop > AREDIT_BIT_THRESH
```

`aredit_token_score` is the fraction of editable bits per token, reshaped to the scale grid.
The implementation is the helper `aredit_bit_drop` in `cpam_editor.py`; the raw target logits are kept
before CFG/temperature (`raw_logits_e`) so the mask uses raw model probabilities like AREdit.

### 2. Spatial target mask (CA/D, r20-style) — modified through scale 6, then frozen

The spatial edit region is **not** derived from the AREdit bit mask. Instead:

- `E_cue = alpha * CA_token_map + (1-alpha) * prompt_contrast_D` (with `REFINE_ALPHA=1`,
  `REFINE_CA_MODE=token`, `REFINE_CA_TOKENS=content`, blocks 8–23, all heads), accumulated in `R`
  with `REFINE_BETA=0.5`, thresholded by Otsu inside the dilated `M0` bound (`REFINE_BOUND=0.2`).
- `T = masks.obj = (R > thr) & bound` is **recomputed** at `s3-s5` only (`REFINE_END_SCALE=6`:
  one-based scales 4–6). From `s6` (16×16) to the final scale the mask is **frozen**, so fine detail
  is generated under a stable support and is not overwritten by mask fluctuations/rebuilds.
- `s3` (6×6) is the first target scale and is blended inside the **loose bound** (the new-pose canvas),
  so the coarse new pose can form freely; the AREdit bit reassembly is skipped at `s3`.
- At `s4-s5` (8×8, 12×12) `T` is recomputed, the loose phase ends, the running sum is rebuilt with
  `M = M0 U T`:
  ```
  summed_e = M * summed_e + (1 - M) * summed_s
  ```
  and the target residual is blended with `M`. Outside `M0 U T` the image is exact source.
- The last kept coarse scale `s2` (4×4) can be resampled **inside the loose canvas**
  (`LOOSE_FREE_LAST_KEEP=1`): source is kept outside the canvas, target residual is free inside it,
  which gives the coarse pose room to change while `KEEP_SCALES=3` still holds for the source prefix.
- Retain/prompt queries use **T only** (`MaskPyramid.prepare`: `q_fg = T`), not the old silhouette or
  the historical union. The vacated old-pose region is `M0 \ T`.

### 3. AREdit drop mask (`aredit_bit_drop`) and bit reassembly

Rows E, U, and S are available (`n_rows = 3` when `aredit_mask` is on). At each scale in
`[aredit_start_scale, aredit_end_scale]` (zero-based `s3-s5` = one-based scales 4–6, 6×6/8×8/12×12),
before CFG and temperature:

```
p_tgt = softmax(logits_E) at the source bit label
p_src = softmax(logits_S) at the source bit label
drop  = p_src - p_tgt
editable_bit = drop > AREDIT_BIT_THRESH      # tau=0.05
```

`AREDIT_REASSEMBLY=1` uses a **source-anchored** rule from `s2` through `s5`. The gate is `M0` at `s2`
(before spatial refinement exists) and the current target mask `T` at `s3-s5`:

```
flip_source = (drop > tau) & (p_tgt(source_bit) <= AREDIT_FLIP_MAX_PROB)  # 0.25
keep_source = (~flip_source) & token_in(gate)
idx = where(keep_source, source_bits, sampled_target_bits)
```

- Inside `T`: bits the target prompt does not disfavour AND still assigns ≥0.5 probability keep the
  source value (identity/coat/face); bits the prompt disfavours flip to the target sample (pose/action).
  `tau=0.05` lets more pose bits flip while the min-probability check avoids hybrid/unrealistic codes.
- Outside `T`: no source-bit reuse, so vacated old-pose cells cannot preserve old-pose bits.
- `AREDIT_INIT_COVERAGE` is disabled (coverage-floor forcing removed; it over-expanded the mask).

After `s5` (scale 6) the AREdit bit mask window ends and the spatial mask `T` is frozen. Soft
source-object retain starts at `s6` (16×16) in blocks ≥14, so it cannot pull the pose back during the
mask-forming scales.

## Setup from scratch (GPU server)

All commands below are run on the GPU instance. Requires CUDA, Python 3.10+, and the
CPAM/IMBA dataset (which is git-ignored, so it must be copied separately).

### 1. Clone the code and checkout `edit1`

```bash
git clone -b edit1 https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR
# or, from an existing clone:
# git fetch origin edit1 && git switch -c edit1 --track origin/edit1
```

### 2. CPAM/IMBA dataset

The edit1 branch **includes** the IMBA benchmark under
`data/CPAM/datasets/final_dataset_IMBA/` (`data.json`, `images/`, `masks/`), together with
`data/CPAM/README.md` and the upstream `data/CPAM/CPAM-LICENSE`, so cloning the branch is enough.
The editor's default `DATA_ROOT` is `data/CPAM/datasets/final_dataset_IMBA`.

If files are missing (for example an older checkout or a fresh `git clone` made before the data
commit), copy them in from a machine that has them:

```bash
rsync -avz -e "ssh -p <PORT>" \
  /path/to/final_dataset_IMBA/ \
  root@<HOST>:/workspace/LE-VAR/data/CPAM/datasets/final_dataset_IMBA/
```

Or on the same machine:

```bash
mkdir -p data/CPAM/datasets
cp -a /path/to/final_dataset_IMBA data/CPAM/datasets/
```

If the dataset lives elsewhere, set `DATA_ROOT=/abs/path/to/final_dataset_IMBA` when running.

### 3. Install Python packages and download weights

One-shot setup (packages + Infinity-2B weights + VAE + flan-t5-xl + CLIP/DINOv2/CLIPSeg + checks):

```bash
# optional on the vast.ai image: it already activates /venv/main; otherwise create/activate a venv
# python3 -m venv /venv/main && source /venv/main/bin/activate
bash scripts/setup.sh
```

What `scripts/setup.sh` runs (shown here explicitly if you want step-by-step):

```bash
# packages
python3 -m pip install -U pip
# only if the environment has no CUDA-enabled torch:
python3 -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python3 -m pip install "transformers==4.49.0" huggingface_hub hf_transfer sentencepiece protobuf \
  timm==0.9.6 einops opencv-python-headless easydict typed-argument-parser omegaconf \
  pyyaml pandas pillow pytz matplotlib imageio safetensors tqdm seaborn colorama ftfy
# flash-attn is optional: setup.sh installs a matching prebuilt wheel if available,
# otherwise the editor uses the PyTorch SDPA fallback.

# weights (Infinity-2B transformer + VAE d32 + flan-t5-xl into weights/)
export HF_HUB_ENABLE_HF_TRANSFER=1
bash scripts/download_weights.sh 2b weights

# evaluation models (CLIP-L/14, DINOv2-base, CLIPSeg) into the HF cache
python3 - <<'PY2'
from huggingface_hub import snapshot_download
for repo in ('openai/clip-vit-large-patch14', 'facebook/dinov2-base', 'CIDAS/clipseg-rd64-refined'):
    snapshot_download(repo_id=repo, allow_patterns=['*.json', '*.txt', '*.safetensors', '*.model'])
PY2

# checks: imports, GPU, weights, dataset
bash scripts/setup.sh
```

If setup was run before the dataset was copied, re-run only the check:

```bash
STEPS=check bash scripts/setup.sh
```

`scripts/env.sh` activates `$VENV` (default `/venv/main`) when present; set `VENV=none`
to keep the currently active Python. `HF_HOME` defaults to `/workspace/.hf_home` on servers
with `/workspace`.

### 4. Run the edit1 AREdit-mask experiment

Default experiment: `KEEP_SCALES=3`, AREdit cue on zero-based `s3-s5` (one-based scales 4–6,
6×6/8×8/12×12), spatial target mask `T` from CA/D refinement (no coverage floor; `REFINE_BOUND=0.2`),
ARedit bit reassembly source-anchored from `s2-s5`, mask refinement continues through the final scale
(`REFINE_END_SCALE=6`), mask frozen from `s6`, soft retain from `s6`, blocks ≥ 14.

**Default sample selection:** `scripts/edit1_aredit.sh` now runs **5 sample cases with
`retain_object=true` and `object=foreground` using a 2 dog + 2 cat + 1 other mix**. It filters first
(`--retain_filter true --object_filter foreground`) and then applies
`--sample_mix dog:2,cat:2,other:1`: each category prefers distinct source-image stems before
repeating an image. In the current `data.json` this selects:

| # | Category | Index | Image | Prompt |
|---|---|---|---|---|
| 1 | dog | 0 | `dog2_standing.png` | A photo of a sitting dog. |
| 2 | dog | 19 | `dog_01.jpeg` | A photo of a sitting dog. |
| 3 | cat | 17 | `cat_3.jpeg` | A photo of a cat yawning. |
| 4 | cat | 40 | `new_cat_3.jpeg` | A photo of a sleeping cat. |
| 5 | other | 8 | `bird.png` | A bird looking backwards. |

`select_records()` applies filters before `start/limit`: `--names` → `--retain_filter` →
`--object_filter` → `--sample_mix` → `--start` → `--limit`. Use `SAMPLE_MIX` / `LIMIT` / `NAMES` /
`START` env vars (or the matching CLI flags) to change the selection.

```bash
# default: 5 retain_object=true foreground cases: 2 dog, 2 cat, 1 other
VARIANTS=refine OUT_DIR=outputs/edit1_5cases \
  bash scripts/edit1_aredit.sh

# another mix
SAMPLE_MIX=dog:3,cat:1,other:1 bash scripts/edit1_aredit.sh

# disable the mix and take the first 5 retain=true foreground records
SAMPLE_MIX= LIMIT=5 bash scripts/edit1_aredit.sh

# one image (all retain_object=true foreground prompts for that stem)
NAMES=dog2_standing VARIANTS=refine OUT_DIR=outputs/edit1_dog \
  bash scripts/edit1_aredit.sh

# all 42 retain_object=true foreground records
LIMIT=-1 VARIANTS=refine OUT_DIR=outputs/edit1_all_retain_fg \
  bash scripts/edit1_aredit.sh

# all 104 records (disable both filters)
LIMIT=-1 RETAIN_FILTER= OBJECT_FILTER= VARIANTS=refine OUT_DIR=outputs/edit1_all \
  bash scripts/edit1_aredit.sh

# start at the 2nd selected record and take 3
START=1 LIMIT=3 VARIANTS=refine OUT_DIR=outputs/edit1_slice \
  bash scripts/edit1_aredit.sh

# ablations / overrides
AREDIT_REASSEMBLY=0 bash scripts/edit1_aredit.sh      # disable AREdit bit reassembly (ablation)
REFINE_BOUND=0.3 bash scripts/edit1_aredit.sh         # allow more spatial mask growth
AREDIT_END_SCALE=12 bash scripts/edit1_aredit.sh   # keep the AREdit cue through the final scale
REFINE_END_SCALE=5 bash scripts/edit1_aredit.sh    # stop mask modification even earlier
```

Direct runner form (useful for custom slices):

```bash
python3 tools/run_cpam_edit.py ... \
  --retain_filter true --object_filter foreground \
  --sample_mix dog:2,cat:2,other:1 --limit 5 \
  --variants refine --out_dir outputs/edit1_5cases
```

Category is inferred from `object_prompt` + `target_text` by word match (`dog(s)` → dog,
`cat(s)` → cat, everything else → other); duplicates of a category prefer distinct image stems
first, then fall back to additional prompts from the same image.

The experiment script is just an env wrapper around `scripts/edit_cpam.sh`. Any of its variables
can also be passed directly:

```bash
KEEP_SCALES=3 AREDIT_MASK=1 AREDIT_START_SCALE=2 AREDIT_END_SCALE=5 AREDIT_REASSEMBLY=1 AREDIT_FLIP_MAX_PROB=0.25 \
REFINE_OBSERVE_START=3 REFINE_APPLY_START=3 REFINE_END_SCALE=6 REFINE_BOUND=0.2 \
LOOSE_REGION=bound VARIANTS=refine OUT_DIR=outputs/edit1_aredit \
bash scripts/edit_cpam.sh
```

Outputs per record under `<OUT_DIR>/<idx>_<img_name>/`:

- `source.png`, `recon.png`, `mask_input.png`
- `refine_edited.png` — edited result
- `refine_mask_pred.png` — final edit mask `M` (`M0` ∪ grown target mask)
- `refine_mask_obj.png` — target/new-object map `masks.obj`
- `refine_grid.png`, `refine_maps.png`, `refine_maps.npz` — visual/array diagnostics (E cue, R, threshold, M)
- `<OUT_DIR>/results.jsonl`, `<OUT_DIR>/args.json`

### 5. Score and inspect

```bash
# CLIP-T gain, DINOv2 identity, background error -> CSV
python3 -I tools/score_edits.py --out outputs/edit1_aredit/scores.csv outputs/edit1_aredit

# side-by-side montage (source | edited per run)
python3 -I tools/montage_runs.py --variant refine \
  --out outputs/edit1_aredit/montage.png outputs/edit1_aredit
```

`LIMIT=5` runs are enough to sanity-check that `scale 4` (`s3`, 6×6) produces a substantial target
mask before running the full dataset. On an A100 40 GB one run uses roughly 35 GB; run one at a time.
