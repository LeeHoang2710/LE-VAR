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
2. **First `gamma` scales**: reuse cached source bits exactly.
3. **Later scales**:
   - run target prompt with CFG and sample target bits `R'_k`;
   - compute AREdit adaptive fine-grained mask:
     `M_k = (P_src[R_src] - P_tgt[R_src]) > tau_drop`;
   - multiply by spatial user mask (`given`) or dilated user mask (`bound`);
   - reassemble `R_k = M_k * R'_k + (1 - M_k) * R_src`.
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
GAMMA=3                  # coarse scales copied from source
TAU_DROP=0.2             # probability-drop threshold tau
MASK_MODE=bound          # bound | given | none
MASK_BOUND=0.3           # dilation scale for bound
ATTENTION_CONTROL=0      # 1 to enable prompt-aligned attention control
SOURCE_PROMPT_FILE=data/IMBA/source_prompts.json
DATA_ROOT=data/IMBA/final_dataset_IMBA
RETAIN_FILTER=true|false|all
OBJECT_FILTER=foreground|background|object|all
LIMIT=-1 START=0 IDS=0,1,5
```

Per-case output:

```text
outputs/imba_aredit/<idx>_<image>/edited.png
outputs/imba_aredit/<idx>_<image>/compare.png  # source | source+mask | edited
outputs/imba_aredit/<idx>_<image>/meta.json
outputs/imba_aredit/compare_sheet*.png
```

## Files

- `infinity/models/aredit_editor.py` — standalone AREdit core
- `tools/run_imba_aredit.py` — IMBA runner
- `tools/test_imba_aredit.py` — CPU mock test
- `scripts/imba_aredit.sh` — shell wrapper
- `data/IMBA/source_prompts.json` — new manually labeled source prompts
