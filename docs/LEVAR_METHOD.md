# LE-VAR: Localized Editing with Visual Autoregression

This document specifies the inference-time method implemented in `infinity/models/levar.py` and `scripts/edit_imba.py`. It operates on the existing Infinity image tokenizer, transformer, and T5 encoder without training new weights. CPAM motivates the spatial preservation and localized text control; the source trajectory here is a replay of *discrete autoregressive codes*, not a diffusion inversion trajectory.

## Inputs and mask convention

For an IMBA record, let $I^S$ be the source image, $p$ its `target_text`, and $M^S\in\{0,1\}^{H\times W}$ the stored source-object mask. `alter_mask`, when present, selects an alternate mask filename. White pixels are $1$. The annotated `object` field selects the source editing region:

```math
E^S=\begin{cases}
1-M^S, & \text{if object is background},\\
M^S, & \text{if object is foreground or object}.
\end{cases}
```

The same cover-resize and center-crop operation is applied to image and mask. For foreground/object edits, form an initial target mask $M_0^T=\operatorname{Dilate}(M^S,\alpha)$ and a larger allowable envelope $U=\operatorname{Dilate}(M^S,\beta)$, where $\alpha=0.1$ and $\beta=0.25$ by default. The radius is the fraction of the source-object equivalent square width. For background edits, $M_0^T=U=1-M^S$. At scale $s$, the effective edit region is $E_s=E^S\cup M_s^T$. Foreground regions use max pooling to include any touched token. Background regions require more than 99% cell coverage so a cell overlapping the protected object remains source-owned. A separate code mask uses the same rule at the tokenizer grid size. The first scale has only one **global** transformer token; `--first-scale` selects source $R_1$ or target-prompt $R_1'$ (default). A prompt-driven global token can still affect the protected region.

## Target mask adaptation across scales

The IMBA `object_prompt` identifies words for the desired object within `target_text`. At the final four cross-attention layers of each edited pass, LE-VAR measures how much attention each visual query gives to those target-object tokens. It averages heads and selected layers, upsamples the resulting map to image resolution, and normalizes it inside $U$. Starting at scale index 3, the *next* scale's target mask is

```math
M_{s+1}^{T}=M_s^T\cup\left[U\cap\left\{x:\frac{A_s(x)-\min_U A_s}{\max_U A_s-\min_U A_s}\ge\tau\right\}\right],\qquad\tau=0.45.
```

If the map is flat, the previous target mask is kept. The mask only grows because earlier bit labels cannot be revisited; the update changes only later scales. The initial mask keeps the old object editable, while the attention map can add a new silhouette inside the envelope. This is an inference heuristic, not a ground-truth target mask. `--no-mask-refinement` fixes the initial target mask, and `--target-mask-envelope` controls how far new shape may extend.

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

For self-attention, let $K^E,V^E$ be the edited cache and $m^{\mathrm{hist}}$ the concatenation of effective edit masks over all scales visible to the query. The target context uses edited KV for masked key positions and source KV elsewhere:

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
&\quad +m_{s,i}\bigl[(1-\rho_{s,\ell})A(Q^{\mathrm{SA}}_{s,i},K^*,V^*) \\
&\qquad\qquad +\rho_{s,\ell} A(Q^{\mathrm{SA}}_{s,i},K^S_{\mathrm{obj}},V^S_{\mathrm{obj}})\bigr].
\end{aligned}
```

Here $K^S_{\mathrm{obj}},V^S_{\mathrm{obj}}$ are source keys and values restricted to the *original object mask*, tracked separately across scales. $\rho_{s,\ell}=0.35$ only when `retain_object=true`, scale index $s\ge3$, and layer index $\ell$ is in the latter half of the transformer; it is $0$ otherwise. If no source-object keys exist yet, retention is skipped. Thus `retain_object=false` never copies source-object attention into the edited region. The schedule and strength are CLI controls, not learned parameters.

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

The runner uses the record's image, selected mask, `target_text`, `object` category, `retain_object` flag, and `object_prompt`. The latter selects target-text tokens for the attention-derived mask; if the phrase is absent, the code falls back to all non-special prompt tokens.

Each output PNG is a comparison image: the cropped original appears on the left, the edited result on the right, and the record's `target_text` is printed above both. IMBA does not provide an original text prompt, so none is displayed.

To run the entire dataset with one model load, replace `--index 38` with `--all` and pass a directory to `--output`. `--limit 5` runs the first five records; `--start 39 --limit 10` runs records 39–48 without reloading the model.

For a direct first-scale ablation, rerun with `--first-scale source` and a different output filename. The 1M wrapper `scripts/run_imba_1m.sh` exposes the same switch and saves the modes separately as `r1prime` and `r1` outputs.

## Scope and evaluation

This implementation uses geometric target-mask seeding and bounded attention-derived refinement, two T5 attention calls per edited block, and no classifier-free guidance. Evaluate source tokenizer reconstruction first, then compare static versus adaptive masks, code preservation alone, cross-attention routing, AdaLN routing, and source-object retention. IMBA provides source images, masks, and edit requests, but no reference target image per record; report edit alignment and preservation outside the region separately. Shape changes outside the envelope remain impossible with the default controls. The source bit prefix and decoder can also change pixels outside the edit region, particularly when selecting $R_1'$.

## References

- Vo et al., [CPAM: Context-Preserving Adaptive Manipulation for Zero-Shot Real Image Editing](https://arxiv.org/abs/2506.18438).
- Han et al., [Infinity: Scaling Bitwise AutoRegressive Modeling for High-Resolution Image Synthesis](https://arxiv.org/abs/2412.04431).
