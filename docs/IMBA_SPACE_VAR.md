# SPACE-VAR contrast-gate methodology on IMBA

This implements the PIE-Bench best-result **SPACE-VAR contrast-gate** method
on the IMBA dataset using the new manually labeled source prompts.

## Method

- Training-free / inversion-free on Infinity-2B (or 8B).
- Unified rule for all 104 IMBA records; `retain_object` is only a
  filter/report label (no editing-rule branch).
- Inputs: source image, new source prompt, target prompt, given mask.
- Scales 1-7 edit; scales 8-13 refine.
- Four rows at edit scales:
  - E target prompt on edited prefix
  - U null prompt on edited prefix (CFG negative)
  - C source prompt on edited prefix (prompt contrast)
  - S source prompt on teacher-forced source prefix (source K/V for CGMA)
- Per-bit contrast gate:
  `e = |Q_t - Q_s|`, `gate = min(1, e / CONTRAST_GATE)`.
- Source anchor:
  `A = 0.80` if source bit is 1 else `0.20`.
- Mask gate:
  `M_eff = 1` for scales 1-2; area-pooled given mask for scales 3-7.
- Edit weight:
  `w = clip(M_eff * EDIT_STRENGTH * gate, 0, 1)`
- Edit probability:
  `Q_edit = A + w * (Q_cfg - A)`
- Soft edit state `2*Q_edit - 1` -> BSQ code (optional hard threshold).
- Simple CGMA attention outside mask:
  `Gamma = CGMA_LAMBDA * (1 - M_eff)`; inside mask `Gamma=0`.
- Residual gate at all scales:
  `c_out = c_src + G * (up(c_edit) - up(c_src))`
  where G is the edit mask at the final VAE grid.
- Refinement scales 8-13: target-prompt CFG sampling
  (`CFG=4`, `TAU=0.5`, `TOP_K=900`, `TOP_P=0.97`) + residual gate.
- Fixed-mask behavior (`USE_DYNAMIC_MASK=0`) matches the PIE-Bench best-result
  SPACE-VAR methodology.

IMBA mask handling:

- `foreground` / `object`: white mask = edit region.
- `background`: mask is inverted so the complement is edited.
- `retain_object=true/false` is used only for filtering and metrics groups.

## Run

```bash
cd /workspace/LE-VAR
git fetch origin cpam && git checkout cpam && git pull origin cpam

# 4 retained dog cases (smoke test)
RETAIN_FILTER=true OBJECT_FILTER=foreground LIMIT=4 \
  OUT_DIR=outputs/imba_space_var_smoke OVERWRITE=1 \
  bash scripts/imba_space_var.sh
```

All 104 IMBA cases:

```bash
OUT_DIR=outputs/imba_space_var_all OVERWRITE=1 \
  bash scripts/imba_space_var.sh
```

Or one command run + evaluate + Markdown report:

```bash
bash scripts/run_eval_imba_space_var_all.sh
```

## Metrics

The existing CPAM evaluator works on SPACE-VAR outputs because the runner saves
the same files (`edited.png`, `source.png`, `recon.png`, `mask.png`, `meta.json`):

```bash
OUT_DIR=outputs/imba_space_var_all \
METHOD_NAME="SPACE-VAR (Infinity-2B)" \
  bash scripts/eval_imba_aredit.sh
```

Outputs:

```text
outputs/imba_space_var_all/cpam_metrics.csv
outputs/imba_space_var_all/CPAM_COMPARISON.md
```

## Important defaults for this run

```text
GATE_MODE=contrast
SOURCE_RHO=0.80
EDIT_STRENGTH=1.0
CONTRAST_GATE=0.05
USE_CGMA=1
CGMA_LAMBDA=0.25
USE_DYNAMIC_MASK=0
SHEET_COLS=3
SHEET_MAX_CASES=9
```

Other options: `LIMIT`, `START`, `IDS`, `RETAIN_FILTER`, `OBJECT_FILTER`,
`OVERWRITE`, `MODEL=8b`, `WEIGHTS_DIR`, `DATA_ROOT`, `SOURCE_PROMPT_FILE`.
