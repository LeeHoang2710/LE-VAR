# LE-VAR: source guided localized editing with Infinity

This document describes the inference method in `infinity/models/levar.py`. It is an experimental, training-free editor for the Infinity bitwise autoregressive backbone.

**Default mask mechanism (this branch): CAMP.** The target mask at each scale is a Cross-Attention Mask Posterior: the user edit mask is the spatial prior, a target-prompt cross-attention probe on the source prefix is the evidence, and their per-scale log-odds fusion gives the mask. CAMP uses only the source image, the user mask, and the target prompt. See [CAMP.md](CAMP.md). The earlier discrete-code, grow-only-mask, 0.6 source-object-attention path remains available with `--mask-mode legacy` and is described below for reference. Residual, correspondence, matched-retain, and pixel-composite ideas remain opt-in ablations because initial 1M results showed substantial artifacts.

## Inputs and three spatial roles

The input is an image $I^S$, an original object mask $M^S$, a target prompt $p$, and IMBA's `retain_object` and `object` flags. All masks use one for the named region. For a foreground edit, let $M_s^T$ estimate the **new** object silhouette at VAR scale $s$. Under CAMP, $M_s^T$ is the posterior of the user-mask prior and a target-prompt cross-attention probe on the source prefix; its prior is the area coverage of the user mask, and a dilation $U$ of the user mask bounds the allowed edit canvas. A user can add a white-on-black canvas with `--edit-canvas`; it is unioned with $U$ for a foreground/object edit. For a background edit, $M_s^T=U=1-M^S$ and a separate canvas is not used. The legacy path instead seeds $M_s^T$ with a dilation of $M^S$ and grows it after each eligible scale.

| Region | Text and visual goal | Can sampled content replace source? |
| --- | --- | --- |
| New target object $M_s^T$ | Target prompt; use compatible source-object appearance | Yes |
| Vacated source area $M^S\setminus M_s^T$ | Empty prompt; synthesize newly exposed background from source-background context, only when target-mask replacement is enabled | Yes |
| Protected area outside $W_s=M^S\cup M_s^T$ | Empty prompt; source-background visual context | No |

For background edits, the write region is $W_s=(1-M^S)\cup M_s^T=1-M^S$ and the original object is protected. The default grow-only mask keeps the old object area target-conditioned. `--target-mask-update replace` can assign vacated positions to empty-text queries, although earlier VAR scales may still carry the old object there. The optional pixel composite retains exact source pixels outside the final write region. Newly exposed scene content must be generated rather than recovered from the photograph.

## Source and edited VAR trajectories

The BSQ tokenizer encodes the source into bit labels $B_1^S,\ldots,B_S^S$. At each scale, a source pass replays the encoded source prefix under empty text and stores self-attention keys and values. An edited pass runs separately with its own code prefix and self-attention cache. Both use the same frozen Infinity and BSQ VAE weights. The global first scale has one token, so the editor always keeps $R_1=B_1^S$ and copies its source KV cache. For `retain_object=true`, the stable default keeps the first two source scales; `--identity-scales 1` is a pose-flexibility ablation.

The current edited visual hidden state supplies the query to both attention modules, through their own query projections. Text never supplies the query.

## Target silhouette update

The last four cross-attention layers measure each edited visual query's attention mass on `object_prompt` tokens. The map is averaged and resized to image resolution. Within the envelope $U$, a normalized map above `--mask-threshold` proposes a target silhouette. From zero-based scale index `--mask-refine-start-scale` onward, the default `--target-mask-update union` adds this proposal to the *next* scale's $M^T$. A flat or empty proposal leaves it unchanged. `--target-mask-update replace` is experimental: it lets old object pixels become vacated-background queries, but may erase useful conditioning or produce inconsistent coarse and fine scales. This attention map is a heuristic, not a ground-truth target mask.

## Localized attention and AdaLN

At each self-attention layer, edited queries outside $M_s^T$ read source keys and values from the protected source region (original background for foreground edits, original object for background edits). Queries inside $M_s^T$ read a mixed history: edited KV at writable positions and source KV elsewhere. Cross-attention routes the current visual position to target-text KV inside $M_s^T$ and empty-text KV outside it. Shared AdaLN parameters and the output head's pooled text condition use the same target-mask switch.

For `retain_object=true`, later layers from `--retain-start-scale` also attend to source-object KV. Let $A(Q,K,V)$ be scaled dot-product attention, $Y^E_i$ the mixed-history output, and $Y^S_i$ the source-object output. The stable default is `--retain-mode hard --retain-weight 0.6`, which gives $Y_i=0.4Y^E_i+0.6Y^S_i$ from scale index 2 in the latter half of layers. `--retain-mode matched` is experimental and uses a query-dependent strength:

```math
c_i=\sigma\!\left(\frac{\max_{j\in M^S}\cos(Q_i,K^S_j)-\tau}{T}\right),
\qquad Y_i=(1-\lambda c_i)Y^E_i+\lambda c_iY^S_i.
```

Here $\tau$ is `--match-threshold`, $T$ is `--match-temperature`, and $\lambda$ is `--retain-weight`. Matching is in projected attention space and is only an uncalibrated heuristic correspondence score; the current images do not establish that it improves identity. `hard` uses $c_i=1$. This branch runs only for target-object queries and only in the scheduled later layers.

## Source anchored code composition

Infinity samples new bit labels $\widehat B_s^E$ at each editable scale. The stable default `--composition discrete` chooses source or sampled bit labels at each scale, then decodes their multiscale sum. The experimental `--composition residual` instead converts source and sampled bits to continuous BSQ codes, upsamples each scale to the final VAE grid, then applies a spatial gate $G_s$ derived from $W_s$:

```math
C_s^*=C_s^S+G_s\odot(\widehat C_s^E-C_s^S),
\qquad Z^*=\sum_{s=1}^{S}C_s^*.
```

The edited code sum $Z^*$ supplies the next scale's input and final VAE decoding. At mask boundaries, fractional gates create continuous values that need not correspond to valid quantizer codes. That is a plausible cause of the observed smeared textures and geometric artifacts, but requires an ablation to confirm. In residual mode, the returned bit list contains raw sampled labels rather than an exact encoding of $Z^*$. In discrete mode, it contains the merged labels.

Decoder receptive fields can alter pixels beyond the latent gate. The optional `--pixel-composite` copies source pixels outside a margin around the union of the old and final target silhouettes, intersected with $U$. A feather weight $\alpha(x)$ lies inside this region $B$:

```math
I^{\mathrm{out}}(x)=
\begin{cases}
I^S(x)+\alpha(x)\bigl(I^{\mathrm{dec}}(x)-I^S(x)\bigr), & x\in B,\\
I^S(x), & x\notin B.
\end{cases}
```

When enabled, the original image tensor is copied exactly outside $B$. The composite is off by default because the current results show visible seams and ghosting. Image encoding to PNG can still quantize values.

## What this can and cannot solve

The current examples show that combining moving-mask replacement, fractional residual composition, correspondence gating, and pixel feathering worsened results. The stable default now recovers the earlier behavior; each new mechanism can be tested separately. The editor cannot know the true floor behind the source cat or unseen sides of that cat. Those pixels must be inferred. The attention-derived target silhouette can be wrong, and the source-object attention score is not an identity embedding.

The two IMBA branches expose a different limitation. For `retain_object=false`, only the global source scale is fixed and no source-object attention is applied; object replacement can follow the target prompt freely. For `retain_object=true`, the first two source scales are fixed and later target queries receive 0.6 source-object attention. This can oppose a large pose change and produce duplicated or distorted anatomy. It also cannot guarantee the same individual, because most foreground codes are still newly sampled from the target prompt. Compare `--identity-scales 1` and `--retain-weight 0` separately to locate the conflict before designing stronger source conditioning.

Evaluate separately: action adherence, coat and face similarity, plausibility of newly exposed background and unseen object parts, exact outside-canvas pixel difference, and seams at the composite boundary. Compare `matched` with `hard`, residual with discrete composition, and target-mask replacement with union on the same seeds. Full 1M Infinity-2B inference has not been validated locally in this workspace.

## Run

Use `bash scripts/run_imba_1m.sh --index 38` after the setup in `docs/VASTAI_SETUP.md`. Each output PNG shows the original, target prompt, and edited image. IMBA contains a source mask and target prompt, not a ground-truth target silhouette. All commands and optional controls are documented in the setup guide.

## Related work

- [CPAM](https://arxiv.org/html/2506.18438v2): source background/object attention and spatial text routing during diffusion denoising.
- [Cora](https://arxiv.org/html/2505.23907): correspondence-aware use of source appearance for matching regions, generation for unmatched regions.
- [BitResEdit](https://arxiv.org/html/2606.13558): source-anchored residual editing in bitwise autoregression.
- [VAREdit](https://arxiv.org/html/2508.15772): scale-aligned source feature conditioning for visual autoregressive editing.
- [Infinity](https://arxiv.org/abs/2412.04431): the bitwise VAR backbone used here.
