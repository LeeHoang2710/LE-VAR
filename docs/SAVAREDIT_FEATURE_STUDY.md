# SAVAREdit Figure 4 and 5 probes on `camp-mask`

These are **new, isolated diagnostics** in the `camp-mask` branch. They use this branch's Infinity-2B backbone and do not call CAMP, LE-VAR editing, or the CPAM diffusion pipeline. The paper is [SAVAREdit](https://arxiv.org/pdf/2603.28367); its complete implementation has not been publicly linked. The scripts implement the stated feature probes and one-position intervention, not the full editing framework.

## Question and output

| Probe | What happens | Inspect |
| --- | --- | --- |
| Figure 4 style | Encode a source image into Infinity residuals, teacher-force them with the source caption, capture the SA, CA, and FFN module outputs at one block and scale | `figure4_probe.png`: three PCA feature maps, one word's CA map, and an SA attention PCA map |
| Figure 5 style | Run target-prompt generation repeatedly with the same seed. At one `(scale, layer)`, blend the source feature into the target module output | `figure5_sweep.png` grid, `score_heatmap.png`, per-cell PNGs, and `scores.csv` |

The injection is

\[
f^{\mathrm{out}}_{s,l}=w f^{\mathrm{src}}_{s,l}+(1-w)f^{\mathrm{tgt}}_{s,l}.
\]

The paper prefers the FFN output. `--feature sa` injects **fSA, the self-attention module output**, at the same position and with the same blending formula as `--feature ffn`. It does not replace the self-attention probability matrix. `--feature sa-vs-ffn` runs both in one paired sweep. CA output injection is another control. Indices are **zero-based**: paper scales 5–8 mean the sixth through ninth scales of the 13-scale Infinity schedule.

The paper's Figure 5 bottom histograms come from optimizing a full scale-by-layer injection matrix over roughly 100 examples. The sweep below does **not** reproduce that optimization. It tests whether individual positions have a useful effect in this backbone. Target-prompt generation without injection is the baseline for every run. This experiment does not include the paper's token localization, token reassembly, or reinforcement learning.

## Setup on Vast.ai

Use [CAMP_VAST_SETUP.md](CAMP_VAST_SETUP.md) to clone `camp-mask`, install PyTorch/FlashAttention, and download the Infinity-2B, VAE, and FLAN-T5-XL weights. Then install the extra measurement packages:

After pulling the latest `camp-mask` branch, check for `scripts/study_savaredit_features.py`. The ZIP is an optional transfer fallback if the Vast checkout is offline or has not been updated:

```bash
scp -P YOUR_SSH_PORT \
  /Users/builehoang/Documents/Projects/NewApproach/camp_mask_savaredit_feature_study.zip \
  root@YOUR_VAST_HOST:/workspace/
```

On Vast:

```bash
unzip -o /workspace/camp_mask_savaredit_feature_study.zip -d /workspace/LE-VAR
```

This ZIP contains only the two new scripts, guide, and CPU test; it does not replace the branch's model code.

Then install the extra measurement packages:

```bash
cd /workspace/LE-VAR
python -m pip install matplotlib scikit-image
python -m pip check
```

The commands below use `datasets/final_dataset_IMBA/images/cat.jpeg`, a white cat sitting on dry grass that is already in this repository. Keep the source caption aligned with the selected image. You can substitute any existing image path and matching caption.

## Figure 4 style: features and attention

```bash
cd /workspace/LE-VAR
python scripts/study_savaredit_features.py --mode features \
  --image datasets/final_dataset_IMBA/images/cat.jpeg \
  --source-prompt 'A white cat sitting on dry grass' \
  --word cat --scale 12 --layer 0 \
  --model-path weights/infinity_2b_reg.pth \
  --vae-path weights/infinity_vae_d32reg.pth \
  --out results/savaredit_features_cat
```

`fSA`, `fCA`, and `fFFN` are the *module output feature maps*, visualized with PCA. The CA panel sums attention to the T5 tokens matching `cat` and averages over heads. The last panel, **SA attention PCA**, compresses each current-scale query's attention over all visible keys (earlier scales plus the current scale) into three colors. A single center-query view is saved separately as `sa_center_query.png`; `sa_attention_meta.json` records how much of that query's attention went to current-scale keys. The previous center-query panel appeared mostly black because it discarded earlier-scale keys. Neither SA view is an object mask. PCA colors can flip or rotate between runs; compare spatial boundaries and object/background separation. With `--resolution 1M`, scale 12 is the final 64×64 grid; omitting `--scale` also selects the final grid.

## Figure 5 style: scale and layer dependency

First run a small grid:

```bash
python scripts/study_savaredit_features.py --mode sweep \
  --image datasets/final_dataset_IMBA/images/cat.jpeg \
  --source-prompt 'A white cat sitting on dry grass' \
  --target-prompt 'A purple cat sitting on dry grass' \
  --scales 5-8 --layers 0,4,8 \
  --feature ffn --weight 1 --seed 42 --cfg 1 \
  --model-path weights/infinity_2b_reg.pth \
  --vae-path weights/infinity_vae_d32reg.pth \
  --clip-model openai/clip-vit-base-patch32 \
  --out results/savaredit_ffn_cat
```

To run the matching **self-attention feature injection alone**, change `--feature ffn` to `--feature sa` and use `--out results/savaredit_sa_cat`. For a directly paired comparison under one model load and source replay, run:

```bash
python scripts/study_savaredit_features.py --mode sweep \
  --image datasets/final_dataset_IMBA/images/cat.jpeg \
  --source-prompt 'A white cat sitting on dry grass' \
  --target-prompt 'A purple cat sitting on dry grass' \
  --scales 5-8 --layers 0,4,8 \
  --feature sa-vs-ffn --weight 1 --seed 42 --cfg 1 \
  --model-path weights/infinity_2b_reg.pth \
  --vae-path weights/infinity_vae_d32reg.pth \
  --clip-model openai/clip-vit-base-patch32 \
  --out results/savaredit_sa_vs_ffn_cat
```

This saves `figure5_sa_vs_ffn.png`, individual `figure5_sa.png` and `figure5_ffn.png` grids, feature-specific score heatmaps, and one `scores.csv` with both methods. Each image filename includes `_sa` or `_ffn`.

For a larger Figure 5 style grid, use `--scales 0,2,4,5,6,7,8,10,12 --layers 0,2,4,6,8,10` (55 target generations including baseline for one feature; 109 for the paired comparison). Use `--weight 0.5` for partial injection. The default `--cfg 1` avoids ambiguity from a second unconditional branch; if raised, the same source feature is injected into both branches.

Each cell varies **one** `(scale, layer)` and keeps the source image, source caption, target caption, seed, CFG, sampler, and weight fixed. Look for a source-like layout that still satisfies the target color or object change. `scores.csv` includes grayscale SSIM to the source and pixel change from baseline; with `--clip-model`, it also includes CLIP cosine to the target caption, a `3×CLIP + SSIM` diagnostic reward, and deltas from the baseline. High SSIM alone can mean the requested edit failed. The CLIP/SSIM values are diagnostics, not the paper's exact fitness implementation.

`score_heatmap.png` shows change from the no-injection baseline. With CLIP enabled it plots the diagnostic reward delta; otherwise it plots grayscale SSIM delta. A positive cell warrants inspecting its image, since the scalar reward can hide distortions.

To verify seeded equivalence and the hook path, rerun a single pair with `--scales 5 --layers 0 --weight 0`; the script asserts that output pixels exactly match `baseline.png`.

For a lower memory first run, add `--resolution 0.25M` and choose only scales `0..9`. The full paper-style grid uses `--resolution 1M`, which has 13 scales. The Python file can be syntax checked locally, but full inference requires CUDA and the downloaded checkpoints.
