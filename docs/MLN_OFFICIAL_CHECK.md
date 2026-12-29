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

Already ran an earlier version? Then only this; finished edits that are still valid are reused:

```bash
cd /workspace/LE-VAR && git pull && bash scripts/check_mln_official.sh run report
```

The script fetches MLN, builds a separate Python environment (LE-VAR's stays as it is), downloads the
weights, takes PIE-Bench from the `cpam` branch, then edits and scores. If it stops, run it again.

## 3. Results

In `outputs/mln_official/`, also packed as `outputs/mln_official.tar.gz`: `report.md` (scores with 95%
intervals), `sheet_1.jpg` … `sheet_5.jpg` (all results side by side), `per_case.csv`, and per case the
full-size `edited.png`, `mask.png` and `words.txt` (word pairs behind the mask).

Switti has 10 scales. "Copied" scales are taken from the source image unchanged.

| Column | Copied scales | Pull to the source inside the mask | Mask |
|---|---:|---|---|
| `mln` | 5 | α, weakened by `(1−TV)^1.5` | the release's |
| `paper` | 6 | α | the paper's, with matching words |
| `papergt` | 6 | α | PIE's |
| `free4` | 4 | none | PIE's |
| `free2` | 2 | none | PIE's |
| `recon` | 10 | – | – (tokenization only) |

`mln` is the authors' unmodified code. The older columns `mlnfix`, `mlngt` and `nomask` are still
available: `VARIANTS=mln,mlnfix,mlngt,nomask,recon`. Style edits (type 9) use no mask and no background
repair in every column, as the paper specifies; the first version of this script did not do that.

## 4. How to read it

1. **`papergt` better than `paper`:** the mask is a weak part.
2. **`free4` or `free2` edits where `papergt` does not:** the copied scales and the pull to the source
   block the edit. This is the main suspicion for color, background, pose and style.
3. **`free2` fails too:** Switti cannot do the edit with this setup, whatever the settings.
4. `free4` and `free2` are tests of the cause, not MLN. Expect more change inside the mask, including
   identity and texture.

## 5. Paper against released code

| | Paper | Release `3824c21` |
|---|---|---|
| Copied scales (512 px) | 6 (Sec. 4, 6.2, 6.3) | 5 |
| Pull inside the mask, scales 7–10 | 6, 3, 1.5, 0.5 (Fig. 7) | same, plus 8 at scale 6 |
| Pull outside the mask, β | 12 | 12 |
| Factor `(1−TV)^1.5` on both | not mentioned (Eq. 9) | yes |
| Guidance switched off at scale | 8 (Sec. 6.3) | 9 |
| Attention maps scaled to [0, 1] | each map (Sec. 3.3) | the differences only |
| Words compared for the mask | not specified | wrong token, wrong partner, skips `cat`, `cup`, `ocean`, `rocks`, `standing` |
| Mask threshold, repair steps, τ | 0.80, 5, 0.2 | same |

Not settled by the paper, so `paper` is a best reading, not a guaranteed copy:

- Scale numbers may count from 0 or 1; Fig. 10 names 7 as the starting scale where the text says 6.
- The guidance strength and the negative prompt are not given; both releases use 8 and the source prompt.
- Its tables disagree: PSNR 29.7 (Table 1) and 24.7 (Table 8) for the chosen settings, LPIPS 36.5 (Table 1)
  and 118 (Table 5) ×10⁻³. Keeping the top 20% also cannot give 10.6% coverage or 63% IoU.

The three paper settings that differ (more copied scales, no weakening factor, less guidance) all make
edits weaker, so `paper` may well change the image **less** than `mln`.

## 6. The 50 cases

The first selection was evenly spaced over PIE-Bench. 13 cases that could not show whether an edit works
were replaced by cases of the same edit type. Replacements were chosen from the source image, prompts
and PIE mask, before seeing any result for them. Clear cases on which MLN fails were kept.

| Removed | Why | Replacement |
|---|---|---|
| a man with his hands hanging down standing by a house → a man with his hands rasing standing by a house | raised hands would be outside the picture | a cat is sitting on a red blanket → a cat is sitting on a blue blanket |
| a black wolf is standing on rocks in a dark forest → a white wolf is standing on rocks in a dark forest | the wolf is almost invisible in the source | a rabbit is sitting in a pile of colorful eggs → a cat is sitting in a pile of colorful eggs |
| the city of dresden, germany, europe → a sunny day of the city of dresden, germany, europe | the source already looks sunny | a cute dog holding a red heart → a cute dog holding a pink heart |
| a woman's face is framed in a large photo on a wall → a woman's face is framed in a large painting on a wall | photo -> painting of a framed face: no clear target | a horse in a grass field → a zebra in a grass field |
| a cartoon woman in a red cloak walking through the woods with bat → a cartoon woman in a red cloak walking through the woods | tiny scattered bats | a cartoon character with a backpack → a cartoon character |
| a painting of an orange chair and a lamp in a living room → a painting of a lamp in a living room | PIE marks the lamp, the prompt removes the chair | an elephant walking on the beach with a dark sky → a beach under a dark sky |
| christmas cookies in a box and a cup of tea → wedding cookies in a box and a cup of tea | wedding cookies: no clear target | a white horse running in the dirt → a white unicorn running in the dirt |
| coffee cups arranged around on a table that looks like 9 o'clock → coffee cups arranged around on a table that looks like 6 o'clock | the prompt never mentions the spoons that should move | a light brown bear sitting on the ground → a light brown bear stand on the ground |
| a young girl in traditional clothing making bread → a young girl in traditional clothing making bread looking at the camera | the face is only a few pixels wide | a man with black shirt and hands down → a man with black shirt and crossed arms |
| a couch with a green curtain and a window → a cottony couch with a green curtain and a window | cottony couch: no clear target | a photo of a horse in the field → a photo of a bronze horse in the field |
| sunset over mountains with a pink sky → sunset over mountains with a blue sky | sunset with a blue sky contradicts itself | a digital painting of a cat with big eyes in front of yellow background → a digital painting of a cat with big eyes in front of blue background |
| a cat and a bunny → a photo of a cat and a bunny | the source already looks like a photo | a bernese mountain dog is sitting in the grass → stained glass window of a bernese mountain dog is sitting in the grass |
| halloween night in the city → realistic photo of halloween night in the city | realistic photo of a fantasy scene: no clear target | a lake with mountains in the background → cartoon of a lake with mountains in the background |

These averages are therefore not a fair match for the authors' 700-image numbers. For that, use the even
selection or everything: `CASE_SET=even OUT=outputs/mln_even` or `CASES=700`. Scoring uses
`tools/eval_pie_bench.py`, the evaluator used for SPACE-VAR on the `cpam` branch.
