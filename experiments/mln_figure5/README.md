# Official MLN Figure 5 reproduction

This branch pins the [authors' MLN code](https://github.com/AmirMaEl/MLN) as
`third_party/mln` at commit `3824c2121f20ddf68ce0292f2f53a09872bc0a06`.
The experiment calls its **unchanged `MLN.edit_mask`** method, captures the two
`word_attention` results, and checks that the reconstructed difference
threshold agrees with the returned official mask within 0.1% of grid cells
(allowing for CPU/GPU quantile rounding). It does not run the LE-VAR Infinity probe.

## Exact source image and prompts

`data/pie_000000000087.jpg` is the 512 px jockey-and-horse image shown in the
paper's Figure 5. It is PIE-Bench sample `000000000087`, obtained from the
[PIE_Bench_pp public dataset](https://huggingface.co/datasets/UB-CVML-Group/PIE_Bench_pp)
(subset `0_random_140`, row ID `000000000087`; license CC BY-SA 4.0). The
[PIE-Bench project](https://github.com/csiejimmyliu/direct_inversion) provides
the original benchmark. The file is unmodified; its SHA-256 is
`c4a4c872fd704df781592bca884d1154cb23a788296fe33f0f3e322a67d5adf7`.

The *paper Figure 5* prompts are `A jockey riding on a horse` and
`A jockey riding on a dragon`. The PIE-Bench row's own prompts differ:
`a jockey rides a horse on a grassy field` and
`a [girl] rides a [dog] on a [snow] field`. This runner defaults to the
paper's pair, not the row's benchmark edit.

## Run on a CUDA machine

From the LE-VAR checkout:

```bash
git fetch origin mln-switti-reproduction
git switch --track origin/mln-switti-reproduction
git submodule update --init third_party/mln
python experiments/mln_figure5/run.py --check
bash experiments/mln_figure5/setup_switti.sh
source .venv-mln-switti/bin/activate
python experiments/mln_figure5/run.py --output results/mln_figure5
```

The first model run downloads the authors' Switti-512, VQ-VAE, and two CLIP
encoders from Hugging Face. This uses substantial GPU memory and disk space.
The focused setup skips Infinity and HART weights. For the authors' 1024 px
preset, add `--resolution 1024`; that loads Switti-1024 and uses its released
`q=0.63` setting. The 512 px preset uses `q=0.80`.

Outputs are `figure5.png`, `mask_grid.png`, `attention_maps.npz`, and
`metadata.json`. Source and target word maps share one grayscale scale in the
figure; `D` and `M` are the exact official mask calculation. The resulting
mask is a **candidate edit region** on the source image, not a generated
dragon silhouette.

## Local check

`--check` verifies the pinned code and the exact source image without models.
The full experiment requires CUDA because the released Switti code calls
`.cuda()` directly. macOS cannot execute that unmodified model path.
