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
| BitResEdit | Infinity-2B | 26.67 | 0.0432 | 0.003161 | 0.9171 | 27.13 | 24.54 | – |
| **SPACE-VAR (ours)** | **Infinity-2B** | **32.26** | **0.0210** | **0.000971** | **0.9428** | 26.26 | 23.41 | 0.0301 |

## Key takeaways

- **Best background preservation**: SPACE-VAR has the highest PSNR (32.26),
  lowest LPIPS (0.0210), lowest MSE (0.000971), and highest SSIM (0.9428).
- **Text alignment**: CLIP Whole 26.26 and CLIP Edited 23.41 are competitive with
  EditInfinity (26.41 / 23.47) and above AREdit, MLN, VARIN; BitResEdit is higher
  on alignment (27.13 / 24.54).
- **Structure distance**: 0.0301 is close to AREdit (0.0305); VARIN reports a
  lower distance (0.0115) but uses a different HART backbone.
- Backbones/protocols differ across rows: MLN uses Switti-2.5B, VARIN uses HART,
  VAREdit-8.4B uses Infinity-8B. Only Infinity-2B rows are direct backbone
  comparisons.

## Files with full per-case / per-category results

```text
outputs/space_var_all/eval/metrics.md
outputs/space_var_all/eval/metrics.json
outputs/space_var_all/eval/per_case_metrics.csv
```
