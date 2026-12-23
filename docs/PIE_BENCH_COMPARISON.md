# PIE-Bench comparison — SPACE-VAR vs VAR editing papers

PIE-Bench (700 cases). Background-preservation metrics are computed on the unedited
region (local-mask cases; full-image masks excluded), and CLIP metrics follow the
official `torchmetrics CLIPScore` protocol (×100 scale).

| Method | Backbone | PSNR ↑ | LPIPS ↓ | MSE ↓ | SSIM ↑ | CLIP Whole ↑ | CLIP Edited ↑ | Structure Dist. ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AREdit | Infinity-2B | 24.19 | 0.0870 | – | 0.8370 | 25.42 | 22.77 | 0.0305 |
| EditInfinity | Infinity-2B | 27.95 | 0.0331 | 0.002427 | 0.9212 | 26.41 | 23.47 | – |
| MLN | Switti-2.5B | 29.70 | 0.0365 | 0.002330 | 0.8680 | 26.15 | 22.72 | – |
| VAREdit-2.2B | Infinity-2B | – | – | – | – | 26.00 | 22.50 | – |
| VAREdit-8.4B | Infinity-8B | – | – | – | – | 25.50 | 22.40 | – |
| VARIN | HART VAR | 26.54 | 0.0540 | 0.003833 | 0.8539 | 25.05 | 21.49 | 0.0115 |
| BitResEdit | Infinity-2B | 26.67 | 0.0432 | 0.003161 | 0.9171 | **27.13** | **24.54** | – |
| **SPACE-VAR (ours)** | **Infinity-2B** | **30.92** | **0.0238** | **0.001249** | **0.9387** | 26.93 | 24.36 | 0.0525 |

Notes:
- Best value per column is bold.
- SPACE-VAR is best on all four background-preservation metrics
  (PSNR, LPIPS, MSE, SSIM), and second on CLIP Whole / CLIP Edited
  (behind BitResEdit by 0.20 / 0.18).
- Structure distance is the tradeoff: VARIN 0.0115 and AREdit 0.0305
  are lower (better); SPACE-VAR is 0.0525.
- Backbones differ across rows: MLN uses Switti-2.5B, VARIN uses HART;
  only Infinity-2B rows are direct backbone comparisons.
