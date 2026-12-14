# IMBA retained-foreground target-mask scout

This separate diagnostic proposes **target object masks** for the 42 IMBA
records with `object="foreground"` and `retain_object=true`. It does not change
the CAMP editor. Each case uses only the source image, given source mask, and
target prompt. The mask is a candidate to inspect, not ground truth.

## Why the method is SAMControl-inspired

[SAMControl](https://dl.acm.org/doi/10.1145/3702999), Section 4.1 and Eq. 6–8,
combines a text-token mask with a vision mask into a **soft** mask:

$$
M_t = \alpha A_t + (1-\alpha) B_t.
$$

In the paper, both masks depend on learned projections or MLPs, and are updated
through diffusion steps. Those trained weights are not provided for Infinity,
so this script **does not reproduce SAMControl**. It transfers the two-signal
soft-mask idea to a frozen Infinity-2B scout:

1. Expand the given source mask into a permissive scout canvas. Generate one
   target-prompt draft there, with source-object retention disabled *for the
   draft only*. A bad draft cannot yield a good target mask.
2. Replay the draft's VAE bits with the target prompt. Average final-scale
   cross-attention over layers 4–12 and heads, sum the `object_prompt` tokens,
   and normalize within the canvas. This is the **token score** $A$.
3. Encode the source with the frozen Infinity VAE. Sum quantized residual
   features at the final grid for source and draft. Form source-object and
   source-background feature prototypes using the given mask. At every draft
   cell, compare cosine similarity to both prototypes. Calibrate that margin
   against the source object/background separation to obtain the **vision
   score** $B$. This prototype match replaces the paper's trained vision MLP.
4. Fuse $A$ and $B$ as the soft mask $M$, default $\alpha=0.5$. If one
   signal has nearly no contrast, use the other; if both fail, save an empty
   low-confidence proposal. Scores outside the scout canvas are zero. There
   is **no union with the source mask** and no source-area bound on $M$.

The main output is `soft_target_mask.png` (and its 64×64 grid version). The
`target_mask.png` file is only a **binary preview** at $M\geq 0.5$, useful
for overlay. The earlier attention-only, Otsu plus area-bound heuristic is
available with `--mask-method attention` for comparison. That older mode saves
its normalized token map as `soft_target_mask.png`, but it is not fused.

## Run on Vast

Use the Infinity environment and weights from
[CAMP Vast setup](CAMP_VAST_SETUP.md). Then:

```bash
cd /workspace/LE-VAR
git pull --ff-only origin camp-mask
python scripts/scout_imba_target_masks.py --list
python scripts/scout_imba_target_masks.py --index 40 \
  --output results/imba_retain_samcontrol_scout_smoke
python scripts/scout_imba_target_masks.py \
  --output results/imba_retain_samcontrol_scout
```

The last command loads Infinity once and processes all 42 matching records.
Use `--start 40 --limit 5` for a small range. Repeat with `--resume` to reuse
cases with matching settings. The same seed (default 0) is reused for every
case. To compare with the old method on the same draft seed, run:

```bash
python scripts/scout_imba_target_masks.py --mask-method attention \
  --output results/imba_retain_attention_scout
```

Open `index.html` in either output folder. Each review shows the source, given
mask, draft, token $A$, vision $B$, fused soft $M$, and binary preview.
Per-case `maps.npz` stores full-precision grids; `metadata.json` records
component confidence and settings. Check the draft, scout canvas, and both
component maps before trusting the fused mask. A canvas that cuts off the new
pose needs a larger `--scout-expansion`; a weak source feature separation
means the visual component cannot identify the object reliably.

This is a final-scale scout, not SAMControl's dynamic diffusion-step mask. It
has not been run locally because this Mac lacks CUDA and Infinity weights.
