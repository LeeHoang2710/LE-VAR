# AREdit reproduction branch (`aredit-repro`)

This branch adapts the AREdit approach — *Training-Free Text-Guided Image Editing with Visual
Autoregressive Model* (Wang et al., ICCV 2025) — to our CPAM inputs:

```
source image  +  source mask  +  target prompt
```

Unlike the `edit1` branch, there is no CPAM CA mask refinement, AREDIT spatial mask heuristics,
soft source retain, or scale-3/4 source-dominant rules. The pipeline follows AREdit directly.

## What is implemented

1. **Source cache pass** (`build_source_cache` in `infinity/models/aredit_editor.py`)
   - Teacher-forces the source image bits through the Infinity transformer under a **source prompt**.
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

## Source prompt since our dataset has none

Our IMBA inputs contain only `target_text` and `object_prompt`; AREdit expects a source prompt for
the cache pass. By default (`SOURCE_PROMPT_MODE=neutral`) a neutral source prompt is derived from
`object_prompt` by removing target action/state words:

```
'a sitting dog'  -> 'A photo of a dog.'
'a teddy bear'   -> 'A photo of a teddy bear.'
```

You can supply an explicit source caption with `SOURCE_PROMPT="A standing German Shepherd..."`, or
use `SOURCE_PROMPT_MODE=target` to reuse the target prompt as the cache prompt (no prompt-edit
difference; only source-prefix vs edited-prefix drop).

## Code

- `infinity/models/aredit_editor.py` — AREdit cache pass, edit pass, drop mask, re-assembly,
  attention control.
- `tools/run_aredit.py` — CPAM dataset runner (same data/mask/image loading and trajectory helper as
  `tools/run_cpam_edit.py`), outputs per-record folders with `source.png`, `recon.png`,
  `edited.png`, `mask_allowed.png`, `aredit_maps.png/.npz`, `aredit_trajectory.png`,
  `grid.png`.
- `scripts/aredit_repro.sh` — default 5-case runner.
- `tools/test_aredit_repro.py` — helper unit checks (no GPU/weights needed).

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

# AREdit attention-control mode (paper uses gamma=0, tau=0.1)
ATTENTION_CONTROL=1 GAMMA=0 AREDIT_TAU=0.1 bash scripts/aredit_repro.sh

# custom source prompt
SOURCE_PROMPT="A photo of a standing brown dog." bash scripts/aredit_repro.sh

# no guidance (pure target-prompt sampling) / background-preserving dilated bound smaller
CFG=1 AREDIT_MASK_BOUND=0.2 bash scripts/aredit_repro.sh
```

Key env variables: `GAMMA`, `AREDIT_TAU`, `CFG`, `TAU`, `TOP_K`, `TOP_P`,
`AREDIT_MASK_MODE` (`bound|given|none`), `AREDIT_MASK_BOUND`,
`ATTENTION_CONTROL`, `ATTENTION_MAX_RES`, `SOURCE_PROMPT`, `SOURCE_PROMPT_MODE`,
`LIMIT`, `SAMPLE_MIX`, `RETAIN_FILTER`, `OBJECT_FILTER`, `OUT_DIR`, `OVERWRITE`.
