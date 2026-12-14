# IMBA retained-foreground target-mask scout

This separate diagnostic proposes **target object masks** for the 42 IMBA records
where `object="foreground"` and `retain_object=true`. It does not change CAMP
editing. Inputs are only the source image, IMBA source mask, and target prompt.
The proposal is a heuristic to inspect, not a labeled target silhouette.

## What runs for each case

1. Dilate the given source mask into a **scout canvas**. The default radius is
   `0.6 × sqrt(source-mask area)` pixels. The canvas is saved, so it is clear
   when it excludes a desired new pose.
2. Run one permissive Infinity edit inside that canvas with target text. Source
   codes are kept outside; only the global first scale is kept inside. Source
   object retention is disabled **for this draft only**, so the new pose can
   emerge. The resulting `scout_draft.png` is an intermediate diagnostic.
3. Replay the draft's actual bit labels under the target prompt, with target
   text everywhere. At the final 64×64 scale, average cross-attention over
   layers 4–12 and heads, then sum the target `object_prompt` token maps.
4. Smooth that map by one grid cell, restrict it to the scout canvas, and
   choose an Otsu threshold. The selected area is bounded to 0.5–2.5 times
   the source-mask area. This is an **area bound**, not a union with the old
   mask: the proposal can leave the old pose entirely. A nearly flat map
   produces an empty proposal marked `low_confidence`.

The object phrase comes from IMBA's `object_prompt` field and is matched
against `target_text` using T5 character offsets. The script checks this match
for each case. No source caption, segmenter, or extra learned weights are used.

## Run on Vast

Use the Infinity environment and weights from
[CAMP Vast setup](CAMP_VAST_SETUP.md). Then:

```bash
cd /workspace/LE-VAR
git pull --ff-only origin camp-mask
python scripts/scout_imba_target_masks.py --list
python scripts/scout_imba_target_masks.py --index 40 \
  --output results/imba_retain_scout_smoke
python scripts/scout_imba_target_masks.py \
  --output results/imba_retain_scout_masks
```

The last command loads Infinity once and processes all 42 matching records.
Use `--start 40 --limit 5` to inspect a small range before the full run.
One seed, default `0`, is reused for each case; it is recorded in metadata.
If the full run stops early, repeat its command with `--resume` to reuse
completed cases with matching settings.

Open `results/imba_retain_scout_masks/index.html` for all review panels. Each
case directory saves `source.png`, `source_mask.png`, `scout_canvas.png`,
`scout_draft.png`, `target_attention.png`, `target_mask_grid.png` (64×64),
`target_mask.png` (1024×1024), `review.png`, `maps.npz`, and `metadata.json`.
The root also saves `summary.json`.

The review panel compares the red **given source mask** with the green
**proposed target mask** on the draft. Check the draft first: a failed draft
cannot provide a reliable target mask. Also inspect `scout_canvas.png` and
`low_confidence` in metadata. A proposal cut off by the canvas can be rerun
with a larger `--scout-expansion`. `--layer-start` and `--layer-end` can probe
another CA interval; the default 4–12 is an exploratory early-block choice.

This experiment uses one draft and one CA replay per case. It has not been run
locally because the Mac lacks a CUDA GPU and Infinity weights.
