# Infinity-2B cross-attention mask probe

This experiment adapts [MLN's cross-attention-difference mask](https://arxiv.org/abs/2604.14591)
and its [released SWITTI implementation](https://github.com/AmirMaEl/MLN/blob/main/methods/mln.py) to the local
Infinity-2B backbone. It **only measures masks**; it does not edit the images
or replace LE-VAR's current mask logic.

## Cases and captions

The [ten-case manifest](../scripts/imba_mln_mask_cases.json) lists IMBA record
indices and manually written source captions. Each selected record has
`object="foreground"` and `retain_object=true`. The target prompt comes from
IMBA's `data.json`. The source captions preserve the target prompt's format and
describe the observed source pose or state. They are human judgments, not
ground-truth captions.

Inspect them without loading weights:

```bash
python scripts/probe_imba_infinity_attention.py --list
```

## Method

1. Load the 1M Infinity-2B model and 1024 px source image. Encode the image
   once into its VAE bit labels at every scale.
2. Replay **the same source bit labels** twice through all VAR scales, once
   with the manually written source caption and once with the IMBA target
   prompt. No edited bits are sampled. Each pass has its own cleared visual
   self-attention cache.
3. At the last grid, capture the actual cross-attention query supplied to
   each selected layer. Recompute its attention probabilities against that
   pass's projected T5 keys. Average over all 16 heads and layers 3–26
   (zero-based; configurable). This leaves model output untouched.
4. Remove special text tokens. The default `t5-word` mode joins T5 subword
   pieces into words and drops standalone `▁` whitespace-marker tokens. It
   removes the released Switti stopwords, aligns corresponding source and
   target words, and compares their summed attention. The absolute per-word
   differences are divided by their global maximum, averaged, then
   max-normalized. `--mask-method switti-position` retains the literal
   source-position comparison, and `--mask-method aligned` retains the older
   T5-ID comparison for controlled ablations.
5. Mark grid cells above the **80th percentile** of the difference map as
   editable. There is no source-mask union, dilation, or target silhouette
   prediction. The resulting mask covers about 20% of the grid by design
   whenever the difference is nonzero.

The 80th percentile is the current Infinity-2B setting. The currently
released SWITTI MLN preset uses `q=0.63` at 1024 px, so this is intentionally
not a numerical reproduction of its default configuration.

`figure_switti_style.png` shows the word pairs used for `D` and `M`. Source
and target attention rows use one grayscale scale; `D` has its own p99.5
display contrast, while the saved difference and mask retain raw values.
The previous literal position comparison was dominated by T5's standalone
`▁` tokens and could pair unrelated words after a replacement changed the
number of T5 pieces. Word grouping fixes that **comparison error**. Infinity
uses T5 rather than Switti's CLIP encoders, so tokens and attention values
still cannot match exactly. The source bit labels are replayed for both
passes; the target row does not depict a generated target object. A better
comparison can still yield a poor mask if Infinity's cross attention does not
respond spatially to the changed words.

To run the **same ten PIE-Bench pairs** used in the official MLN comparison
on Infinity-2B at 1024 px (with the requested 80th-percentile mask):

Run this in the Infinity/LE-VAR Python environment. If you previously ran
`source .venv-mln-switti/bin/activate`, first run `deactivate`; that focused
environment does not contain Infinity's dependencies. If `pytz` is missing
even in your Infinity environment, install it with `python -m pip install pytz`.

```bash
python scripts/probe_imba_infinity_attention.py \
  --pie-manifest experiments/mln_figure5/more_10.json --list
bash scripts/run_imba_mln_masks_1m.sh \
  --pie-manifest experiments/mln_figure5/more_10.json \
  --output results/pie_infinity_switti_masks_1m
```

Each case saves `figure_switti_style.png`, `figure5_attention.png`, raw
`attention_maps.npz`, and `mask_grid.png`. To compare
the literal Switti position rule, run the same command with
`--mask-method switti-position` and a different output directory.

The default average over Infinity layers 3–26 can hide a useful map in a
smaller subset of layers. Inspect all 32 layers for **one PIE-Bench case**
before changing the mask algorithm:

```bash
bash scripts/run_imba_mln_masks_1m.sh \
  --pie-manifest experiments/mln_figure5/more_10.json \
  --case-index 121000000003 --layer-ablation --same-prompt-control \
  --output results/pie_infinity_layers
```

Open `difference_all_layers.png` and `same_prompt_control_layers.png` in
the case directory. The first shows the word-aligned source/target difference
for each layer; the second reveals variation when the source prompt is run
twice. PIE-Bench source masks are not bundled, so this run does not create
foreground-overlap metrics. If individual layers also lack a coherent object
region, changing the percentile or averaging interval will not create one.

To inspect **both layers and individual heads** in the same run, add
`--head-ablation`:

```bash
bash scripts/run_imba_mln_masks_1m.sh \
  --pie-manifest experiments/mln_figure5/more_10.json \
  --case-index 121000000003 \
  --layer-ablation --head-ablation --same-prompt-control \
  --output results/pie_infinity_layer_head
```

This saves `head_difference_layer_00.png` through
`head_difference_layer_31.png`, each showing 16 heads on one grayscale scale
shared across every layer and head. It also saves the raw
`head_difference_maps.npz` and `head_difference_stats.csv`. Head selection is
diagnostic; mean intensity or spatial variance alone does not prove a head
localizes the target edit. The per-head run uses more CPU memory and disk than
the layer-only run, so start with one case.

If you already ran the older probe, reprocess its saved raw maps **without
loading Infinity or CUDA**:

```bash
python scripts/reprocess_infinity_word_masks.py \
  --input results/pie_infinity_switti_masks_1m
```

This leaves the old outputs intact and writes `figure_t5_word.png`,
`mask_t5_word_grid.png`, `word_attention_maps.npz`, and
`word_mask_metrics.json` per case. The metrics name the changed word pairs
and report absolute/relative attention difference and cosine similarity.
A clear word pairing with
nearly identical source and target maps indicates a model-attention limit,
not a token-alignment bug; thresholding still selects roughly 20% of cells
but cannot turn an uninformative map into a precise target mask.

The source and target attention panels in `figure.png` show the summed
attention for changed token spans. `attention_maps.npz` stores all per-token
maps; the difference and mask use the selected method above.

For the paper's Figure-5-style view, open `figure5_attention.png` or
`target_prompt_attention_strip.png` in each case directory. They show **each
target T5 token separately**, with the changed tokens outlined in red. Both
rows are evaluated on the same source image codes. Thus the target row for
"sitting dog" shows where that text attends on the *standing dog input*; it
does not depict a newly generated sitting dog. The per-token grayscale panels
use spatial p10–p99 contrast for display only, while the `.npz` retains raw
attention values.

`changed_phrase_difference.png` compares just the changed token spans. The
source and target phrase maps use a **shared** grayscale scale; the absolute
difference uses its own scale, and the red/blue signed panel shows which prompt
attends more strongly at each location. `changed_phrase_metrics.json` reports
the raw relative mean absolute difference and cosine similarity. This avoids
mistaking separately contrast-adjusted maps for an exact comparison. The
original `Difference D` still averages over all aligned tokens and is the
quantity used for the 80th-percentile mask; these new diagnostics do not alter
that mask.

## Run on Vast

After following [Vast setup](VASTAI_SETUP.md) and pulling the branch with
these files:

```bash
cd /workspace/LE-VAR
bash scripts/run_imba_mln_masks_1m.sh --case-index 40 --output results/imba_mln_masks_1m
bash scripts/run_imba_mln_masks_1m.sh --output results/imba_mln_masks_1m
```

The first command runs the cat case as a smoke check. The second runs all ten
cases, loading Infinity once. For each case the output directory contains
`figure.png`, original image, source and target attention heatmaps,
per-token attention panels,
`difference.png`, binary `mask.png` at 1024 px, `mask_grid.png` at the native
VAR grid, an overlay, raw `attention_maps.npz`, and `metadata.json`.

To render the Figure-5-style strips from an **existing** run, without reloading
Infinity or using a GPU:

```bash
python scripts/render_attention_figure5.py --input results
```

To apply the new 80th-percentile threshold to already saved difference maps
without rerunning Infinity, use:

```bash
python scripts/render_attention_figure5.py --input results --quantile 0.80
```

This creates `mask_grid_q080.png`, `mask_q080.png`, and
`figure5_attention_q080.png` per case. It leaves the original saved mask and
`.npz` unchanged. New probe runs use 0.80 by default.

The renderer searches recursively, so it works with either
`results/imba_mln_masks_1m` or `results/imba_mln_layer_ablation` if those runs
are present. If it finds no `attention_maps.npz`, the probe has not saved raw
attention maps under `results`; check the `--output` path used for that run.

You can test a different layer interval with `--layer-start` and `--layer-end`
(exclusive), and a different mask quantile with `--quantile`. This probe needs
a CUDA GPU and the local Infinity-2B, VAE, and T5 weights. It cannot execute
the model pass on a Mac without CUDA.

## Inspect every Infinity block, as in MLN Figure 6

Run one case first, then the ten-case batch:

```bash
bash scripts/run_imba_mln_masks_1m.sh --case-index 0 --layer-ablation --same-prompt-control \
  --output results/imba_mln_layer_ablation
bash scripts/run_imba_mln_masks_1m.sh --layer-ablation \
  --output results/imba_mln_layer_ablation
```

`--layer-ablation` records all **32** Infinity-2B cross-attention blocks. It
also produces the normal aggregate figure using `--layer-start 3 --layer-end
27` by default; this range is only a comparison with the SWITTI paper, not a
claim that those Infinity blocks are best. Each case additionally saves four
Figure-6-style 4-by-8 grayscale grids:

- `source_changed_layers.png` and `target_changed_layers.png`: attention to
  the changed T5 token spans, averaged over heads, shown separately per layer.
- `difference_all_layers.png`: per-layer raw difference with the selected mask
  method, displayed on one shared grayscale scale.
- `difference_changed_layers.png`: per-layer absolute difference using only
  changed token spans, to expose contamination from shared prompt words.

Every grid uses one shared grayscale scale across its 32 panels. Brightness
can therefore be compared **within a grid**, unlike the independently scaled
panels in `figure.png`. `layer_attention_maps.npz` contains all raw per-layer
maps. `layer_metrics.csv` reports mean difference inside and outside the
source object and precision at the requested 80th-percentile selection. The
source IMBA mask is used **only for these diagnostics**; it does not influence
attention or mask generation. For a changed pose, agreement with the source
mask is informative but is not a target-mask accuracy measurement.

`--same-prompt-control` adds a third pass with the source caption and writes
`same_prompt_control_layers.png` plus per-layer mean absolute differences. If
this control is appreciable relative to the source–target differences, the
probe itself is unstable. The control costs an additional full model replay,
so the second command omits it for the ten-case batch.

## Interpreting the result

The attention difference indicates where a prompt change affects the model's
text-to-image attention on the **source image's grid**. It is a candidate edit
region, not a precise target-object mask. A moving or jumping subject can
occupy cells outside this mask. Inspect the overlay before using it to gate
editing. Do not treat selected area or overlap with the source mask as a
quality score for the eventual edit.

The first source-guided diagnostic (`guided_candidate`) still contained speckles
because it unioned high-difference attention cells with the source silhouette.
Do not use those files as target masks. For a clean, conservative **edit canvas**
that covers the source object and a small uniform margin, run this CPU-only
postprocess:

```bash
python scripts/render_source_guided_masks.py --input results --quantile 0.80 --margin 0.02
```

Each case gets `edit_canvas_comparison_q080_m002.png`,
`edit_canvas_q080_m002.png`, and `edit_canvas_metrics_q080_m002.json`. The raw
attention mask is shown for diagnosis but does not affect the clean canvas.
This canvas is **not a target-object mask**; the current source-bit replay
cannot locate a new pose. A large move beyond the canvas still needs an
explicit larger edit region or a target-shape proposal. The original raw
attention mask and probe outputs stay unchanged.
