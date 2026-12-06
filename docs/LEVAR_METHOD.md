# LE-VAR: source guided localized editing with Infinity

This document describes the inference method in `infinity/models/levar.py`. It is an experimental, training-free editor for the Infinity bitwise autoregressive backbone. It aims to change a requested action or object while retaining recognizable source appearance and exactly preserving observed pixels outside an allowed edit canvas. These are design goals, not validated guarantees.

## Inputs and three spatial roles

The input is an image $I^S$, an original object mask $M^S$, a target prompt $p$, and IMBA's `retain_object` and `object` flags. All masks use one for the named region. For a foreground edit, let $M_s^T$ estimate the **new** object silhouette at VAR scale $s$. Its seed is a dilation of $M^S$; attention to the phrase `object_prompt` can revise it after each eligible scale. A larger dilation $U$ bounds the allowed edit canvas. A user can add a white-on-black canvas with `--edit-canvas`; it is unioned with $U$ for a foreground/object edit. For a background edit, $M_s^T=U=1-M^S$ and a separate canvas is not used.

| Region | Text and visual goal | Can sampled content replace source? |
| --- | --- | --- |
| New target object $M_s^T$ | Target prompt; use compatible source-object appearance | Yes |
| Vacated source area $M^S\setminus M_s^T$ | Empty prompt; synthesize newly exposed background from source-background context | Yes |
| Protected area outside $W_s=M^S\cup M_s^T$ | Empty prompt; source-background visual context | No |

For background edits, the write region is $W_s=(1-M^S)\cup M_s^T=1-M^S$ and the original object is protected. The final pixel composite retains exact source pixels outside the allowed write region. Inside it, newly exposed scene content is generated rather than recovered from the photograph.

## Source and edited VAR trajectories

The BSQ tokenizer encodes the source into bit labels $B_1^S,\ldots,B_S^S$. At each scale, a source pass replays the encoded source prefix under empty text and stores self-attention keys and values. An edited pass runs separately with its own code prefix and self-attention cache. Both use the same frozen Infinity and BSQ VAE weights. The global first scale has one token, so the editor always keeps $R_1=B_1^S$ and copies its source KV cache. The default `--identity-scales 1` does not freeze later scales; larger values are optional identity versus pose ablations for `retain_object=true`.

The current edited visual hidden state supplies the query to both attention modules, through their own query projections. Text never supplies the query.

## Target silhouette update

The last four cross-attention layers measure each edited visual query's attention mass on `object_prompt` tokens. The map is averaged and resized to image resolution. Within the envelope $U$, a normalized map above `--mask-threshold` proposes a target silhouette. From zero-based scale index `--mask-refine-start-scale` onward, the default `--target-mask-update replace` sets the *next* scale's $M^T$ to this proposal. A flat or empty proposal leaves it unchanged. `--target-mask-update union` is a grow-only ablation. Replacement lets old object pixels change roles from target-object queries to vacated-background queries; previous scales remain committed because VAR cannot revisit them. This attention map is a heuristic, not a ground-truth target mask. `--target-mask-envelope` must be large enough to contain a moved object.

## Localized attention and AdaLN

At each self-attention layer, edited queries outside $M_s^T$ read source keys and values from the protected source region (original background for foreground edits, original object for background edits). Queries inside $M_s^T$ read a mixed history: edited KV at writable positions and source KV elsewhere. Cross-attention routes the current visual position to target-text KV inside $M_s^T$ and empty-text KV outside it. Shared AdaLN parameters and the output head's pooled text condition use the same target-mask switch.

For `retain_object=true`, later layers from `--retain-start-scale` also attend to source-object KV. Let $A(Q,K,V)$ be scaled dot-product attention, $Y^E_i$ the mixed-history output, and $Y^S_i$ the source-object output. The default `matched` mode uses a query-dependent strength:

```math
c_i=\sigma\!\left(\frac{\max_{j\in M^S}\cos(Q_i,K^S_j)-\tau}{T}\right),
\qquad Y_i=(1-\lambda c_i)Y^E_i+\lambda c_iY^S_i.
```

Here $\tau$ is `--match-threshold`, $T$ is `--match-temperature`, and $\lambda$ is `--retain-weight`. Matching is in projected attention space and is only a heuristic correspondence score. It suppresses copying source details into poorly matched new pose locations, while allowing compatible coat or face detail to flow into matched areas. `--retain-mode hard` uses $c_i=1$ as an ablation. This branch runs only for target-object queries and only in scheduled later layers. Unmatched or newly visible object parts therefore rely more on Infinity's generative prior and the target prompt.

## Source anchored code composition

Infinity samples new bit labels $\widehat B_s^E$ at each editable scale. With the default `--composition residual`, the editor converts source and sampled bits to continuous BSQ codes, upsamples each scale to the final VAE grid, then applies a spatial gate $G_s$ derived from $W_s$:

```math
C_s^*=C_s^S+G_s\odot(\widehat C_s^E-C_s^S),
\qquad Z^*=\sum_{s=1}^{S}C_s^*.
```

The edited code sum $Z^*$ supplies the next scale's input and final VAE decoding. The continuous blend may not correspond to a discrete bit label, so the returned bit list contains **raw sampled labels**, not an exact encoding of $Z^*$. `--composition discrete` switches to the earlier hard bitwise code merge for comparison.

Decoder receptive fields can alter pixels beyond the latent gate. The final image therefore composites decoded output with the input in pixel space. The composite area $B$ is a margin around the union of the old and final target silhouettes, intersected with $U$. A feather weight $\alpha(x)$ lies inside $B$:

```math
I^{\mathrm{out}}(x)=
\begin{cases}
I^S(x)+\alpha(x)\bigl(I^{\mathrm{dec}}(x)-I^S(x)\bigr), & x\in B,\\
I^S(x), & x\notin B.
\end{cases}
```

Thus the original image tensor is copied exactly outside $B$. Image encoding to PNG can still quantize values, and the composite may show a seam if the generated patch differs strongly from the source.

## What this can and cannot solve

This refactor gives the model a writable vacated region, preserves source pixels outside the canvas, and gives target-object queries a scheduled, correspondence-weighted source appearance path. It cannot know the true floor behind the source cat or unseen sides of that cat. Those pixels must be inferred. The attention-derived target silhouette can be wrong, and the source-object attention score is not an identity embedding. A convincing action change with the same recognizable individual requires visual evaluation and may need learned correspondence or reference conditioning if this training-free version is insufficient.

Evaluate separately: action adherence, coat and face similarity, plausibility of newly exposed background and unseen object parts, exact outside-canvas pixel difference, and seams at the composite boundary. Compare `matched` with `hard`, residual with discrete composition, and target-mask replacement with union on the same seeds. Full 1M Infinity-2B inference has not been validated locally in this workspace.

## Run

Use `bash scripts/run_imba_1m.sh --index 38` after the setup in `docs/VASTAI_SETUP.md`. Each output PNG shows the original, target prompt, and edited image. IMBA contains a source mask and target prompt, not a ground-truth target silhouette. All commands and optional controls are documented in the setup guide.

## Related work

- [CPAM](https://arxiv.org/html/2506.18438v2): source background/object attention and spatial text routing during diffusion denoising.
- [Cora](https://arxiv.org/html/2505.23907): correspondence-aware use of source appearance for matching regions, generation for unmatched regions.
- [BitResEdit](https://arxiv.org/html/2606.13558): source-anchored residual editing in bitwise autoregression.
- [VAREdit](https://arxiv.org/html/2508.15772): scale-aligned source feature conditioning for visual autoregressive editing.
- [Infinity](https://arxiv.org/abs/2412.04431): the bitwise VAR backbone used here.
