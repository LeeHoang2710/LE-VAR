# AREdit on IMBA with manually labeled source prompts (cpam branch)

This is the training-free AREdit baseline (Wang et al., ICCV 2025) applied to IMBA
with the **new manually labeled source prompts** in
`data/IMBA/source_prompts.json`. The source prompt is required; no null/neutral/
class-noun or old source-prompt file is used.

## Pipeline

For every IMBA record (`source image`, `target_text`, `mask`, `retain_object`):

1. **Source cache pass** under the new source prompt:
   - teacher-force source bits at all scales;
   - cache per-bit probability of the source bit `P_src[R_src]`;
   - optionally cache source cross-attention maps `W_k` for attention control.
2. **Per-case scale schedule**:
   - `retain_object=true`: `gamma=3` — source bits copied exactly for scales 1–3;
     edit starts at scale 4.
   - `retain_object=false`: `gamma=1` — copy scale 1 only; edit starts at scale 2.
3. **Editable scales** (`k > gamma`):
   - run target prompt with CFG and sample target bits `R'_k`;
   - compute AREdit adaptive fine-grained mask:
     `M_k = (P_src[R_src] - P_tgt[R_src]) > tau_drop`;
   - multiply by spatial user mask (the given IMBA mask by default);
   - reassemble `R_k = M_k * R'_k + (1 - M_k) * R_src`;
   - coarse-grid tokens that overlap the given mask are opened with a `> 0` coverage
     threshold.
4. Optional **attention control**: for prompt tokens shared between source and
   target prompts, reuse cached source cross-attention at early scales
   (`max(h,w) <= 16`).

Masks: for IMBA `object=background`, the given mask is inverted (edit complement).
`retain_object` is only used for filtering/reporting in AREdit; the method has
no explicit retain branch.

## Run

```bash
cd /workspace/LE-VAR
git fetch origin cpam && git checkout cpam && git pull origin cpam

# 5 retained-object foreground cases
RETAIN_FILTER=true OBJECT_FILTER=foreground LIMIT=5 \
  OUT_DIR=outputs/imba_aredit_ret5 bash scripts/imba_aredit.sh

# all 104 IMBA records
OUT_DIR=outputs/imba_aredit_all OVERWRITE=1 bash scripts/imba_aredit.sh
```

Useful env:

```text
TAU_DROP=0.2             # probability-drop threshold tau
MASK_MODE=given          # given (default user mask) | bound | none
MASK_BOUND=0.3           # dilation scale for bound
ATTENTION_CONTROL=0      # 1 to enable prompt-aligned attention control
SAVE_ADAPTIVE_MASKS=1    # save per-scale mask views and npz
SOURCE_PROMPT_FILE=data/IMBA/source_prompts.json
DATA_ROOT=data/IMBA/final_dataset_IMBA
RETAIN_FILTER=true|false|all
OBJECT_FILTER=foreground|background|object|all
LIMIT=-1 START=0 IDS=0,1,5
```

Per-case output:

```text
outputs/imba_aredit/<idx>_<image>/edited.png
outputs/imba_aredit/<idx>_<image>/source.png
outputs/imba_aredit/<idx>_<image>/recon.png
outputs/imba_aredit/<idx>_<image>/mask.png
outputs/imba_aredit/<idx>_<image>/compare.png  # source | source+mask | edited
outputs/imba_aredit/<idx>_<image>/adaptive_mask_scales.png  # raw adaptive vs final mask per scale
outputs/imba_aredit/<idx>_<image>/adaptive_mask_final.png   # final-scale adaptive/final overlay
outputs/imba_aredit/<idx>_<image>/adaptive_masks.npz        # full per-scale per-bit masks
outputs/imba_aredit/<idx>_<image>/meta.json
outputs/imba_aredit/compare_sheet*.png
```

### Adaptive fine-grained mask visualization

AREdit always computes the per-bit probability-drop mask before the optional
user spatial mask:

```text
adaptive_mask = (P_src[source_bit] - P_tgt[source_bit]) > TAU_DROP
final_mask    = adaptive_mask AND user_spatial_mask   # MASK_MODE=bound/given
final_mask    = adaptive_mask                         # MASK_MODE=none
```

Saved per case:

- `adaptive_mask_scales.png`: one row per scale, columns:
  1. raw adaptive mask (before user mask),
  2. user mask (the given mask projected to this grid),
  3. final mask = adaptive AND user mask,
  4. mean probability drop.
  Each row shows `adaptive_frac`, `edit_frac`, `drop_mean`.
- `adaptive_mask_final.png`: source | given user mask overlay | raw adaptive overlay | final overlay.
- `adaptive_masks.npz`: full per-scale per-bit masks:
  `scale_XX_adaptive_bits`, `scale_XX_final_bits`, `scale_XX_adaptive_map`,
  `scale_XX_user_mask_map`, `scale_XX_final_map`, `scale_XX_drop_map`.
- `meta.json` per-scale scalars: `adaptive_frac`, `edit_frac`, `drop_mean`, `user_frac`, `spatial_frac`.

For `retain_object=true` (gamma=3), scales 1–3 are copied from source and their adaptive mask is zero (`reused=True`).
For `retain_object=false` (gamma=1), scale 1 is copied from source and editing starts at scale 2.
Set `SAVE_ADAPTIVE_MASKS=0` to disable saving these visualizations.

## CPAM Table-II metrics

Evaluate an AREdit output directory with CPAM-paper metrics:

- **CLIP ↑**: CLIPScore(edited image, target prompt), `openai/clip-vit-large-patch14`
- **LPIPS ↓**: LPIPS AlexNet on preserved background (edit region zeroed)
- **DS ↓**: DreamSim on preserved background
- **RMSE ↓**: RMSE (0-255) on preserved background pixels

```bash
# install metric packages on the server if not already present
pip install lpips dreamsim

OUT_DIR=outputs/imba_aredit_all bash scripts/eval_imba_aredit.sh
# writes: outputs/imba_aredit_all/cpam_metrics.csv
outputs/imba_aredit_all/CPAM_COMPARISON.md   # markdown comparison vs CPAM Table II
```

Generate only the markdown comparison from an existing CSV:

```bash
python3 tools/make_imba_cpam_report.py \
  --csv outputs/imba_aredit_all/cpam_metrics.csv \
  --out outputs/imba_aredit_all/CPAM_COMPARISON.md \
  --method-name "AREdit (Infinity-2B)"
```

or directly:

```bash
python3 tools/eval_imba_cpam.py outputs/imba_aredit_all \
  --data data/IMBA/final_dataset_IMBA/data.json \
  --out outputs/imba_aredit_all/cpam_metrics.csv
outputs/imba_aredit_all/CPAM_COMPARISON.md   # markdown comparison vs CPAM Table II
```

Generate only the markdown comparison from an existing CSV:

```bash
python3 tools/make_imba_cpam_report.py \
  --csv outputs/imba_aredit_all/cpam_metrics.csv \
  --out outputs/imba_aredit_all/CPAM_COMPARISON.md \
  --method-name "AREdit (Infinity-2B)"
```

The script prints overall and per-group (`retain`, `replace`, `background`) means.
If LPIPS/DreamSim are not installed, pass `SKIP_LPIPS=1 SKIP_DREAMSIM=1` to
compute CLIP/RMSE only.

## Files

- `infinity/models/aredit_editor.py` — standalone AREdit core
- `tools/run_imba_aredit.py` — IMBA runner
- `tools/test_imba_aredit.py` — CPU mock test
- `tools/eval_imba_cpam.py` — CPAM Table-II metrics evaluator
- `scripts/imba_aredit.sh` — shell wrapper
- `scripts/eval_imba_aredit.sh` — evaluation wrapper
- `data/IMBA/source_prompts.json` — new manually labeled source prompts
