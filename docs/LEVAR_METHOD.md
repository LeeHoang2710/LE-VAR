# LE-VAR: Localized Editing with Visual Autoregression

This document specifies the inference-time method implemented in `infinity/models/levar.py` and `scripts/edit_imba.py`. It operates on the existing Infinity image tokenizer, transformer, and T5 encoder without training new weights. CPAM motivates the spatial preservation and localized text control; the source trajectory here is a replay of *discrete autoregressive codes*, not a diffusion inversion trajectory.

## Inputs and mask convention

For an IMBA record, let $I^S$ be the source image, $p$ its `target_text`, and $M^{\mathrm{file}}\in\{0,1\}^{H\times W}$ the stored binary mask. `alter_mask`, when present, selects an alternate mask filename. White pixels are $1$. The editing zone is

```math
M=\begin{cases}
1-M^{\mathrm{file}}, & \text{if object is background},\\
M^{\mathrm{file}}, & \text{otherwise}.
\end{cases}
```

The same cover-resize and center-crop operation is applied to the image and mask. At scale $s$, the spatial mask $m_s$ is nearest-neighbor resized to the transformer's $h_s\times w_s$ grid and may be dilated by a configurable fraction of the grid width. For spatial patchification, a second mask $m_s^{\mathrm{code}}$ is resized to the tokenizer's $2h_s\times2w_s$ bit grid. The first scale has only one **global** transformer token, so it cannot represent a local edit mask. The `--first-scale` switch selects whether that whole token and its bit codes come from the source (`source`) or target-prompt generation (`edit`, the default).

## Source code replay

Infinity's tokenizer produces bit labels for the source at $S$ scales:

```math
(B_1^S,\ldots,B_S^S)=\operatorname{BSQEncode}(I^S),
\qquad B_s^S\in\{0,1\}^{h_s\times w_s\times d_b}.
```

At each scale, LE-VAR runs a **source pass** with the source bit-code prefix and an empty T5 prompt. It caches the transformed visual keys and values $K^S_{s,\ell},V^S_{s,\ell}$ at each self-attention layer $\ell$. It then runs a separate **edited pass** whose state includes all previously merged codes $B_1^*,\ldots,B_{s-1}^*$. Source and edited KV caches are independent. This distinction matters because Infinity's usual inference cache concatenates previous-scale keys and values.

## Localized visual and text information

Queries in both attention modules come from the *current edited visual features*. Their projections are distinct:

```math
Q^{\mathrm{SA}}_{s,\ell}=W^{\mathrm{SA}}_{Q,\ell}\,H^E_{s,\ell},
\qquad
Q^{\mathrm{CA}}_{s,\ell}=W^{\mathrm{CA}}_{Q,\ell}\,\widetilde H^E_{s,\ell}.
```

For self-attention, let $K^E,V^E$ be the edited cache and $m^{\mathrm{hist}}$ the concatenation of masks over all scales visible to the query. The target context uses edited KV for masked key positions and source KV elsewhere:

```math
K^*=m^{\mathrm{hist}}\odot K^E+(1-m^{\mathrm{hist}})\odot K^S,
\quad
V^*=m^{\mathrm{hist}}\odot V^E+(1-m^{\mathrm{hist}})\odot V^S.
```

For query position $i$, source-background attention permits source keys $j$ with $m_j^{\mathrm{hist}}=0$; target attention sees $(K^*,V^*)$. If there are no background keys, source attention uses all source keys. With $A(Q,K,V)$ denoting scaled dot-product attention, the output is

```math
\begin{aligned}
Y^{\mathrm{SA}}_{s,i}
&=(1-m_{s,i})A(Q^{\mathrm{SA}}_{s,i},K^S_{\mathrm{bg}},V^S_{\mathrm{bg}}) \\
&\quad +m_{s,i}\bigl[(1-\rho_s)A(Q^{\mathrm{SA}}_{s,i},K^*,V^*) \\
&\qquad\qquad +\rho_s A(Q^{\mathrm{SA}}_{s,i},K^S,V^S)\bigr].
\end{aligned}
```

For records with `retain_object=true`, the current implementation sets $\rho_s=\tfrac12(1-\frac{s-1}{S-1})$; otherwise $\rho_s=0$. This retains more source structure early and releases it at fine scales. It is a fixed inference schedule, not a learned gate.

Let $T_\varnothing$ and $T_p$ be T5 features of the empty and editing prompts, respectively. Cross-attention uses the edited visual query with two different text KV sets:

```math
\begin{aligned}
Y^{\mathrm{CA}}_{s,i}
&=(1-m_{s,i})A(Q^{\mathrm{CA}}_{s,i},K(T_\varnothing),V(T_\varnothing)) \\
&\quad +m_{s,i}A(Q^{\mathrm{CA}}_{s,i},K(T_p),V(T_p)).
\end{aligned}
```

Thus text is **never the query**. The edit prompt affects only masked visual positions through this route.

## Spatial shared AdaLN and first token

Infinity already projects a pooled text condition into the six shared AdaLN parameters $(\gamma_1,\gamma_2,a_1,a_2,b_1,b_2)$. LE-VAR computes these parameters for both prompts and interpolates them per spatial token:

```math
\Theta_{s,i}=(1-m_{s,i})\Theta_\varnothing+m_{s,i}\Theta_p.
```

The output head likewise receives a per-token interpolated pooled condition. In the default `edit` mode, the edited trajectory starts from the target-prompt pooled SOS, and the first-scale visual, text, AdaLN, output-head, and bit-code masks are all $1$. Thus the first sampled code $B_1^*$ is $\widehat B_1^E$, which we denote $R_1'$. The source trajectory still starts from empty-prompt SOS and replays the encoded source code $B_1^S$ (source $R_1$). In `source` mode, the edited trajectory starts from empty-prompt SOS, all first-scale masks are $0$, and $B_1^*=B_1^S$. Fresh queries at later scales arise naturally from the edited code prefix; no query tensor is copied between self-attention and cross-attention.

Because $R_1'$ is global, choosing it can change coarse structure outside the specified mask. Later scales still merge source codes outside the mask, but this does not guarantee an unchanged background. Compare `edit` and `source` modes on both target-object change and background preservation.

## Bitwise update and reconstruction

After the edited forward pass, sample bit labels $\widehat B_s^E$ from the conditioned logits. The actual scale code is

```math
B_s^*=m_s^{\mathrm{code}}\odot\widehat B_s^E
 +(1-m_s^{\mathrm{code}})\odot B_s^S.
```

At $s=1$, $m_1^{\mathrm{code}}=1$ in `edit` mode and $0$ in `source` mode. At later scales, the code mask follows the resized spatial edit region.

Both source and edited prefixes are converted back to codes using the original Infinity BSQ quantizer. Their multiscale code sums produce the next-scale source and edited visual inputs. At the final scale,

```math
I^E=\operatorname{BSQDecode}\!\left(
\sum_{s=1}^{S}\operatorname{Upsample}(\operatorname{Code}(B_s^*))
\right).
```

The VAE decoder has a spatial receptive field, so exact source bits outside the mask do **not** guarantee pixel-identical background. Measure both code preservation and decoded background error.

## Run one existing IMBA case

Requires the same CUDA, FlashAttention, checkpoint, and T5 dependencies as the upstream Infinity inference code. Indices are zero-based in `data.json`.

```bash
python scripts/edit_imba.py \
  --dataset datasets/final_dataset_IMBA \
  --index 38 \
  --model-path /path/to/infinity_2b_reg.pth \
  --vae-path /path/to/infinity_vae_d32reg.pth \
  --t5-path /path/to/flan-t5-xl \
  --first-scale edit \
  --output results/imba_38.png
```

The runner uses the record's image, selected mask, `target_text`, `object` category, and `retain_object` flag. `object_prompt` is present in IMBA metadata but is not needed by this full-prompt inference path.

Each output PNG is a comparison image: the cropped original appears on the left, the edited result on the right, and the record's `target_text` is printed above both. IMBA does not provide an original text prompt, so none is displayed.

To run the entire dataset with one model load, replace `--index 38` with `--all` and pass a directory to `--output`. `--limit 5` runs the first five records; `--start 39 --limit 10` runs records 39–48 without reloading the model.

For a direct first-scale ablation, rerun with `--first-scale source` and a different output filename. The 1M wrapper `scripts/run_imba_1m.sh` exposes the same switch and saves the modes separately as `r1prime` and `r1` outputs.

## Scope and evaluation

This implementation uses fixed masks and optional dilation, two T5 attention calls per edited block, and no classifier-free guidance or attention-derived mask refinement. These are explicit experimental choices. Evaluate source tokenizer reconstruction first, then compare code preservation alone, cross-attention routing, AdaLN routing, and the complete method. IMBA provides source images, masks, and edit requests, but no reference target image per record; report edit alignment and preservation outside the region separately.

## References

- Vo et al., [CPAM: Context-Preserving Adaptive Manipulation for Zero-Shot Real Image Editing](https://arxiv.org/abs/2506.18438).
- Han et al., [Infinity: Scaling Bitwise AutoRegressive Modeling for High-Resolution Image Synthesis](https://arxiv.org/abs/2412.04431).
