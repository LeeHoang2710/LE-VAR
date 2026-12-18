# AREdit reproduction branch (`aredit-repro`)

Visual walkthrough (11 slides, PDF): [`AREDIT_REPRO_FLOW.pdf`](AREDIT_REPRO_FLOW.pdf)

This branch adapts the AREdit approach — *Training-Free Text-Guided Image Editing with Visual
Autoregressive Model* (Wang et al., ICCV 2025) — to our CPAM inputs:

```
source image  +  source mask  +  target prompt
```

Unlike the `edit1` branch, there is no CPAM CA mask refinement, AREDIT spatial mask heuristics,
soft source retain, or scale-3/4 source-dominant rules. The pipeline follows AREdit directly.

## What is implemented

1. **Source cache pass** (`build_source_cache` in `infinity/models/aredit_editor.py`)
   - Teacher-forces the source image bits through the Infinity transformer under a **reference prompt**:
     by default Infinity's built-in **null prompt** (IMBA-only mode — no source text needed).
   - Caches for every scale:
     - source bit labels `R_k` (from the VAE encoder),
     - per-position, per-bit source probability `P_k[R_k]`,
     - optional cross-attention maps `W_k` (when attention control is enabled).

2. **First `gamma` scales reuse source bits exactly** (`GAMMA`, default `3` = scales 1–3).
   This is AREdit's low-frequency fidelity knob (`gamma=3` default; attention-control mode `gamma=0`).

3. **Probability-drop bit mask** for `k > gamma`
   ```
   drop = P_src_k[R_k] - P_tgt_k[R_k]
   M_k  = drop > tau_drop
   ```
   `tau_drop` default `0.2`. `P_tgt_k` is the raw target-prompt distribution (before CFG/temperature),
   matching AREdit.

4. **Bit re-assembly**
   ```
   R_k^tgt = M_k * R'_k + (1 - M_k) * R_k
   ```
   `R'_k` is sampled from the target prompt distribution using Infinity sampling
   (`CFG`, temperature `tau`, top-k/top-p).

5. **Our mask input** is multiplied into the AREdit spatial gate:
   - `AREDIT_MASK_MODE=bound` (default): dilated source mask, kernel `AREDIT_MASK_BOUND * sqrt(area)`
     (leaves room for pose change; background outside the bound keeps source bits exactly).
   - `AREDIT_MASK_MODE=given`: raw source mask only (strict user-mask multiplication; pose cannot grow
     outside the source silhouette).
   - `AREDIT_MASK_MODE=none`: no spatial gating.

6. **Attention control** (`ATTENTION_CONTROL=1`) — AREdit's Prompt-to-Prompt-style refinement:
   - caches source cross-attention maps at early scales (`max(h,w) <= ATTENTION_MAX_RES`, default 16),
   - aligns shared tokens between source and target prompts (`difflib.SequenceMatcher` on token ids),
   - replaces target attention columns for aligned tokens with the cached source maps.
   - Paper attention-control mode uses `GAMMA=0 AREDIT_TAU=0.1`.

## IMBA-only inputs (no source prompt)

The default method uses **only IMBA inputs**:

```text
source image  +  source mask  +  target prompt
```

ARedit's probability-drop mask needs a reference distribution from the source image, but no external
source prompt is available in IMBA. By default (`SOURCE_PROMPT_MODE=null`) the source cache pass runs
the source image bits under Infinity's built-in **null prompt** (the same unconditional text embedding
used for CFG); the edit pass runs under the target prompt:

```text
P_src  = P(source bit | source image bits teacher-forced, null prompt)
P_tgt  = P(source bit | edited prefix, target prompt)
drop   = P_src - P_tgt
```

This uses no source caption/prompt field and no extra model.

Optional ablations (off by default, still no extra input required for `neutral`):

- `SOURCE_PROMPT_MODE=neutral`: derive a neutral source-like prompt from the IMBA `object_prompt`
  by stripping target action words (`a sitting dog` -> `A photo of a dog.`).
- `SOURCE_PROMPT_MODE=target`: reuse target prompt in the cache pass (note: at the first edited scale
  the target pass then matches the cache pass exactly, so drop is near zero and edits are suppressed).
- `SOURCE_PROMPT="..."`: explicit source caption; also enables attention-control token alignment.

With the default `null` reference, **attention control has no source-prompt tokens to align**, so
`ATTENTION_CONTROL=1` is inactive. To test AREdit attention control, provide a source prompt or use
`SOURCE_PROMPT_MODE=neutral`.

## Labeled source prompts for the 42 IMBA cases

`docs/source_prompts_imba42.json` contains short human-written source-image prompts (same simple style
as `target_text`) read from the 18 unique source images covering all 42 `retain_object=true` /
`foreground` records (a JSON record list plus a `by_image` map). The runner loads it per record with `--source_prompt_file` /
`SOURCE_PROMPT_FILE`, overriding the null/neutral source prompt mode:

```bash
SOURCE_PROMPT_FILE=docs/source_prompts_imba42.json \
GAMMA=3 AREDIT_TAU=0.2 ATTENTION_CONTROL=0 \
LIMIT=-1 SAMPLE_MIX= OUT_DIR=outputs/aredit_repro_orig_srcprompt_all42 \
bash scripts/aredit_repro.sh
```

Original AREdit attention-control variant (paper settings gamma=0, tau=0.1, with source-prompt
token alignment):

```bash
SOURCE_PROMPT_FILE=docs/source_prompts_imba42.json \
ATTENTION_CONTROL=1 GAMMA=0 AREDIT_TAU=0.1 \
LIMIT=-1 SAMPLE_MIX= OUT_DIR=outputs/aredit_repro_orig_ac_all42 \
bash scripts/aredit_repro.sh
```

For literal user-mask multiplication add `AREDIT_MASK_MODE=given`; default `bound` leaves room for
pose change. Notes on paper faithful details: the paper reports gamma=3, tau=0.2 and does not specify
CFG/temperature/sampling; this runner uses Infinity defaults (`CFG=4`, `tau=0.5`, top-k 900,
top-p 0.97); pass `CFG=1` for pure target-prompt sampling without CFG.

Retain-object-false cases: `docs/source_prompts_imba_retain_false.json` labels all 29 unique source
images for the 62 `retain_object=false` records (55 foreground, 6 background, 1 object). Run all 62:

```bash
SOURCE_PROMPT_FILE=docs/source_prompts_imba_retain_false.json \
RETAIN_FILTER=false OBJECT_FILTER= SAMPLE_MIX= LIMIT=-1 \
GAMMA=3 AREDIT_TAU=0.2 ATTENTION_CONTROL=0 \
OUT_DIR=outputs/aredit_repro_retainfalse_all62 \
bash scripts/aredit_repro.sh
```

Foreground-only 55 cases: add `OBJECT_FILTER=foreground`.

## Code

- `infinity/models/aredit_editor.py` — AREdit cache pass, edit pass, drop mask, re-assembly,
  attention control.
- `tools/run_aredit.py` — CPAM dataset runner (same data/mask/image loading and trajectory helper as
  `tools/run_cpam_edit.py`), outputs per-record folders with `source.png`, `recon.png`,
  `edited.png`, `mask_allowed.png`, `aredit_maps.png/.npz`, `aredit_trajectory.png`,
  `grid.png`.
- `scripts/aredit_repro.sh` — default 5-case runner.
- `tools/test_aredit_repro.py` — helper unit checks (no GPU/weights needed).

## Pull code and set up everything

### 1. Push from the local repo (once)

```bash
cd /home/ubuntu/Hoang/Research/LE-VAR-edit1
git push -u origin aredit-repro
```

### 2. Pull/checkout on the GPU server

Fresh clone:

```bash
git clone -b aredit-repro https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR
```

Existing clone:

```bash
cd /workspace/LE-VAR
git fetch origin aredit-repro
git switch -c aredit-repro --track origin/aredit-repro
# if the branch already exists locally:
# git switch aredit-repro && git pull --ff-only origin aredit-repro
```

### 3. Dataset (git-ignored)

If `data/CPAM/datasets/final_dataset_IMBA/` is missing on the server, copy it from your machine:

```bash
# from your local machine (replace PORT/HOST)
rsync -avz -e "ssh -p <PORT>" \
  /home/ubuntu/Hoang/Research/LE-VAR-edit1/data/CPAM/datasets/final_dataset_IMBA/ \
  root@<HOST>:/workspace/LE-VAR/data/CPAM/datasets/final_dataset_IMBA/
```

or from another copy on the same machine:

```bash
mkdir -p data/CPAM/datasets
cp -a /path/to/final_dataset_IMBA data/CPAM/datasets/
```

### 4. Packages, weights, and checks

Run once on the server (installs Python packages, Infinity-2B + VAE + flan-t5-xl weights, evaluation models, and
checks GPU/imports/weights/dataset):

```bash
cd /workspace/LE-VAR
bash scripts/setup.sh
```

What it runs:

```bash
# pip packages (torch 2.5.1 cu124 only if CUDA torch is missing), flash-attn optional
VENV=/venv/main              # scripts/env.sh activates this if present; VENV=none keeps current Python
# Infinite-2B weights + VAE + flan-t5-xl -> weights/
# CLIP-L/14, DINOv2-base, CLIPSeg -> HF cache
bash scripts/setup.sh
```

Subset or model override:

```bash
STEPS=check bash scripts/setup.sh          # only verify environment after setup
STEPS=weights bash scripts/setup.sh        # download weights only
MODEL=8b bash scripts/setup.sh             # 8B weights instead of 2B
MODEL=all bash scripts/setup.sh
```

If the dataset was copied after `setup.sh` ran, just re-check:

```bash
STEPS=check bash scripts/setup.sh
```

Quick manual verification before running AREdit:

```bash
source scripts/env.sh
require_env 2b
python3 -c "import json; print(len(json.load(open('data/CPAM/datasets/final_dataset_IMBA/data.json'))), 'records')"
python3 tools/test_aredit_repro.py
```

Expected dataset size: `104` records (42 `retain_object=true` foreground records used by the default experiments).

## Run

```bash
# Default 5 cases (2 dog, 2 cat, 1 other retain_object=true foreground), AREdit gamma=3 tau=0.2
VARIANTS= OUT_DIR=outputs/aredit_repro bash scripts/aredit_repro.sh

# All 42 retain_object=true foreground records
LIMIT=-1 SAMPLE_MIX= VARIANTS= OUT_DIR=outputs/aredit_repro_all42 bash scripts/aredit_repro.sh
```

Useful overrides:

```bash
# strict user-mask multiplication (AREdit literal), gamma=3, tau=0.2
AREDIT_MASK_MODE=given bash scripts/aredit_repro.sh

# Optional ablation: neutral source-like prompt derived from object_prompt
SOURCE_PROMPT_MODE=neutral bash scripts/aredit_repro.sh

# Optional AREdit attention-control mode (needs prompt alignment; use neutral or explicit prompt)
SOURCE_PROMPT_MODE=neutral ATTENTION_CONTROL=1 GAMMA=0 AREDIT_TAU=0.1 bash scripts/aredit_repro.sh

# Optional explicit source caption
SOURCE_PROMPT="A photo of a standing brown dog." bash scripts/aredit_repro.sh

# no guidance (pure target-prompt sampling) / background-preserving dilated bound smaller
CFG=1 AREDIT_MASK_BOUND=0.2 bash scripts/aredit_repro.sh
```

Key env variables: `GAMMA`, `AREDIT_TAU`, `CFG`, `TAU`, `TOP_K`, `TOP_P`,
`AREDIT_MASK_MODE` (`bound|given|none`), `AREDIT_MASK_BOUND`,
`ATTENTION_CONTROL`, `ATTENTION_MAX_RES`, `SOURCE_PROMPT`, `SOURCE_PROMPT_MODE`,
`LIMIT`, `SAMPLE_MIX`, `RETAIN_FILTER`, `OBJECT_FILTER`, `OUT_DIR`, `OVERWRITE`.
