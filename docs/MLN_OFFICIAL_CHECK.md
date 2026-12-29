# Checking the official MLN release on Vast.ai

This runs the authors' own code ([AmirMaEl/MLN](https://github.com/AmirMaEl/MLN), commit `3824c21`,
Switti at 512 px) on 50 PIE-Bench cases and compares the scores with the ones they report. MLN's
code is not modified.

## 1. Instance

- One NVIDIA GPU with 24 GB or more (estimate; the run prints the real peak), Linux, Python 3.10–3.12.
- 60 GB of disk: about 22 GB of weights plus the Python environment.
- RTX 50-series needs a newer PyTorch than MLN's 2.5.1. Before step 2:

```bash
export TORCH_VERSION=2.7.1 TORCHVISION_VERSION=0.22.1 TORCH_INDEX=https://download.pytorch.org/whl/cu128
```

## 2. Run

```bash
cd /workspace
git clone --branch camp-mask --single-branch https://github.com/LeeHoang2710/LE-VAR.git
cd LE-VAR

CASES=2 bash scripts/check_mln_official.sh     # setup plus a 2-case trial
bash scripts/check_mln_official.sh run report  # all 50 cases
```

If `/workspace/LE-VAR` already exists: `git fetch origin camp-mask && git switch camp-mask && git pull`.

The script fetches MLN, builds a separate Python environment (LE-VAR's stays as it is), downloads the
weights, takes PIE-Bench from the `cpam` branch, then edits and scores. If it stops, run it again:
finished downloads and edits are skipped. `CASES=700` runs the full benchmark.

## 3. Results

In `outputs/mln_official/`, also packed as `outputs/mln_official.tar.gz`:

| File | Content |
|---|---|
| `report.md` | scores next to the authors' numbers, with 95% intervals |
| `sheet_1.jpg` … | source with PIE mask, MLN's mask, and each result side by side |
| `per_case.csv` | all scores per case |

Cases follow the proportions of the 10 edit types and are evenly spaced, not hand-picked. Rows:

| Row | Meaning |
|---|---|
| `mln` | the release as is: image and two prompts, PIE's mask is never given to it |
| `nomask` | same nudging, whole image editable, no background repair (the release's `global_edit=True`) |
| `recon` | source tokens decoded without any edit: the loss from tokenization alone |
| `source` | the untouched image: the CLIP score of doing nothing |

## 4. Is it legit?

1. **Reproduces:** the README values fall inside the 95% intervals of the `mln` row. With 50 cases
   the intervals are wide, so a match is good evidence but not proof; use `CASES=700` for a close call.
2. **Really edits:** the CLIP gain over the untouched source is clearly above 0. High PSNR alone can
   come from barely changing the image.
3. **The mask matters:** mask precision is clearly above random placement, and `mln` beats `nomask`
   on background scores without losing most of the CLIP gain.
4. **Looks right:** check the sheets, especially pose (5), delete (3) and background (8).

## 5. Known before running

- The repo's README scores are lower than the paper's as listed in our comparison table: PSNR 27.52
  against 29.70, CLIP whole 24.96 against 26.15. Compare with the README first, since that describes
  the released code.
- The released mask ignores a fixed word list that includes `cat`, `cup`, `ocean`, `rocks` and
  `standing`, not only grammar words. Cases with those words may get a worse mask.
- The released nudging has a factor `(1 − TV)^1.5` that is not in the paper's equation.
- Scoring uses `tools/eval_pie_bench.py`, the evaluator used for SPACE-VAR on the `cpam` branch.
  Small differences from the authors' evaluator are possible.
