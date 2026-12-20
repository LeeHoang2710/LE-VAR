# PIE-Bench Cross-Attention-Driven Masking on Infinity

Experiment implemented on branch `cpam`:

- dataset: original PIE-Bench, **all 700 cases** (`data/PIE_Bench/`)
- backbone: Infinity-2B (VAR), same two-row teacher-forced CA-diff pass as the
  `aredit-repro` branch
- scale: 13 (1-based, 64×64) + coarse scales 4, 5, 6 for continuous multi-scale fusion
- layers: **3–15 inclusive** (0-based blocks; internally `[3, 16)`)
- threshold: **q = 0.90** (top ~10%)
- smoothing: Gaussian sigma 1.5 on the token grid
- **only pixels inside the given PIE-Bench edit mask are considered**:
  per-scale normalization, signal/multi-scale fusion, q90 thresholding and the
  output mask are all restricted to the given mask; the output mask is always a
  subset of the given labeled mask.

## Pipeline

For each PIE case:

1. Source prompt = `original_prompt` with `[...]` markers removed.
   Target prompt = `editing_prompt` with `[...]` markers removed.
2. Encode the source image with Infinity VAE → exact source bit residuals.
3. Run one two-row teacher-forced pass: target prompt and source prompt on the
   same source prefix; capture cross-attention at scale 13 (and coarse 4,5,6).
4. For each captured scale:
   - raw CA difference map (per-token spatial normalization, content-token
     alignment, Gaussian smoothing) is upsampled to 512×512;
   - min-max normalization is computed **only inside the given PIE mask**;
   - CA and bit-drop maps are fused per scale if `CA_DIFF_SIGNAL=fused`;
   - coarse maps and fine map are fused continuously:
     `S = coarse_weight * mean(coarse_norm) + (1 - coarse_weight) * fine_norm`
     and re-normalized inside the given mask.
5. Threshold inside the given mask:
   `M_out = given_mask & (S > Quantile(S[given_mask], 0.90))`.
6. Save exactly two images per case.

## Output

```text
<OUT_DIR>/
  <case_id>/
    attention_diff.png    # difference heatmap, only inside the given mask (black outside)
    src_with_mask.png     # source image with red output-mask fill + yellow contour
```

No other per-case files are written.

## Run

On the server (same Infinity-2B + VAE + flan-t5-xl weights as inference):

```bash
cd /workspace/LE-VAR

# quick 5-case run
LIMIT=5 OUT_DIR=outputs/pie_ca_diff_mask_5 bash scripts/pie_ca_diff_mask.sh

# all 700 cases
OUT_DIR=outputs/pie_ca_diff_mask70 bash scripts/pie_ca_diff_mask.sh
```

Defaults (overridable through environment variables):

```text
PIE_ROOT=data/PIE_Bench
OUT_DIR=outputs/pie_ca_diff_mask
LIMIT=-1
CA_DIFF_SCALE=13
CA_DIFF_LAYER_START=3
CA_DIFF_LAYER_END=15        # inclusive
CA_DIFF_QUANTILE=0.90
CA_DIFF_SMOOTH=1.5
CA_DIFF_SIGNAL=ca           # ca | drop | fused
CA_DIFF_FUSE_W=0.5          # only for fused
CA_DIFF_MULTISCALE=1
CA_DIFF_COARSE_SCALES=4,5,6
CA_DIFF_COARSE_W=0.6
CA_DIFF_TOKEN_MODE=all      # all | shared | unmatched
```

Example with fused CA+bit-drop signal (previous `aredit-repro` default):

```bash
CA_DIFF_SIGNAL=fused CA_DIFF_FUSE_W=0.5 \
OUT_DIR=outputs/pie_ca_diff_mask_fused bash scripts/pie_ca_diff_mask.sh
```

Example single-scale (paper Eq. 8 style, no multi-scale fusion):

```bash
CA_DIFF_MULTISCALE=0 \
OUT_DIR=outputs/pie_ca_diff_mask_s13 bash scripts/pie_ca_diff_mask.sh
```

## Files

- `tools/run_pie_ca_diff_mask.py` — PIE-Bench runner
- `infinity/models/ca_roi_mask.py` — ROI normalization/threshold/heatmap/overlay helpers
- `infinity/models/aredit_editor.py`, `infinity/models/cpam_editor.py` — CA-diff engine
  copied from `aredit-repro` (working Infinity block/attention implementation)
- `infinity/models/basic.py` — SDPA fallback when `flash_attn` is unavailable
- `scripts/pie_ca_diff_mask.sh` — shell entry point
- `tools/test_pie_ca_diff_mask.py` — CPU tests for the ROI helpers
