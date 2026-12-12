# LE-VAR methodology

**Inputs:** source image I, given mask M, target prompt p, and `retain_object`. This describes the foreground path on `test-query`. M marks the *original edit area*, not the desired final object shape. The method estimates that shape as it generates finer scales.

## 1. Source and edited paths

Encode I into source bit maps, one per scale. Replay them with empty text to cache source self-attention keys and values (KV); the edited path has its own KV history. Scale 1 copies source bits, and `retain_object=true` also copies scale 2. At scales 1–4, edited attention uses p globally so coarse structure can respond to the prompt, but sampled bits replace source bits only inside M.

## 2. Probe before each later scale

From scale 5, run two read-only probes on the **same edited prefix**: one with p and one with empty text. They estimate where to edit *before* the real pass at that scale. Neither probe commits bits or KV. Let aₖ(x) be selected target-token cross-attention and αₖ(x,y) the local self-attention affinity:

$$
A_k(x)=\operatorname{Norm}_U\!\left(\tfrac12 a_k(x)+\tfrac12\sum_{y\in\mathcal N(x)}\alpha_k(x,y)a_k(y)\right).
$$

Aₖ uses up to two prompt content tokens whose attention contrasts most strongly with the area around M or its allowed envelope U. It averages the last four cross-attention blocks, then spreads evidence once through the five local self-attention neighbors. U bounds how far the edit may expand; normalization is within U. Aₖ is relative saliency, not a calibrated probability.

For each original source bit, compare the two probes:

$$
d_k(x)=\frac1B\sum_{b=1}^{B}\left[\Pr_{\varnothing}\!\left(R_{k,x,b}^{\mathrm{src}}\right)-\Pr_p\!\left(R_{k,x,b}^{\mathrm{src}}\right)\right]_+,
\qquad D_k(x)=\operatorname{clip}\!\left(\frac{d_k(x)}{q_{0.95}^{U}(d_k)},0,1\right).
$$

Dₖ is large where the target prompt makes a source bit less likely than empty text does. Because both probabilities use the same edited prefix, their difference isolates the text condition more cleanly than comparing two different images. Empty text is a baseline, not a source prompt. Dₖ is reliable only if its 95th percentile inside U exceeds 0.05; otherwise, use attention alone. A flat Aₖ freezes the mask for that scale.

## 3. Update the mask

With the default scale-5 start, initialize binary target region T₄ = M and soft confidence P₄ = 0.65 M. For later scales:

$$
E_k(x)=\begin{cases}
A_k(x)\bigl(0.25+0.75D_k(x)\bigr),&D_k\text{ reliable},\\
A_k(x),&\text{otherwise},
\end{cases}
\qquad P_k(x)=0.25P_{k-1}(x)+0.75E_k(x).
$$

$$
T_k(x)=U(x)\begin{cases}
1,&P_k(x)\ge0.65,\\
0,&P_k(x)\le0.35,\\
T_{k-1}(x),&\text{otherwise}.
\end{cases}
$$

$$
C_k(x)=\begin{cases}
M(x)\,\mathbf1[D_k(x)\ge0.80]\,(1-T_k(x)),&D_k\text{ reliable},\\
0,&\text{otherwise},
\end{cases}
\qquad W_k(x)=\max\{T_k(x),C_k(x)\}.
$$

Eₖ combines *where the prompt attends* with *where it rejects source bits*. Pₖ retains 25% of previous confidence and takes 75% from current evidence. Confidence above 0.65 turns a cell on; below 0.35 turns it off; between them, its previous binary state remains. Thus Tₖ can grow **and shrink**, without a union with earlier masks.

Tₖ holds target content. Cₖ marks a source-mask cell that is no longer target content but still strongly disagrees with the prompt, so old content can be regenerated. Wₖ is the union of these two *current* write roles. If Dₖ is unreliable, Cₖ is empty.

## 4. Route attention and write bits

| Region | Text in cross-attention, AdaLN, and output head | Self-attention KV | Bits |
| --- | --- | --- | --- |
| Tₖ | Target | Mixed edited/source | Sample target |
| Cₖ | Empty | Source scene | Sample replacement |
| Outside Wₖ | Empty | Source scene | Copy source |

When `retain_object=true`, later target queries may also read matched source-object KV:

$$
Y_{\mathrm{target}}=(1-\lambda)Y_{\mathrm{mixed}}+\lambda Y_{\mathrm{source\ object}},
\qquad \lambda=0.30\,\sigma\!\left(\frac{\max_{j\in M}\cos(q,k_j^{\mathrm{src}})-0.35}{0.07}\right).
$$

The match strength λ is at most 0.30 and applies only to target queries in later layers. It helps carry source appearance into changed object regions. With `retain_object=false`, λ = 0, leaving the new content freer to follow p. In either case, cells outside Wₖ copy source bits.

**Numbers for a jumping cat (`retain_object=true`):** A new paw cell outside M but inside U can have Aₖ = 0.95, Dₖ = 0.90, and previous confidence 0. This gives Eₖ ≈ 0.879 and Pₖ ≈ 0.659, so it enters Tₖ. An old standing-leg cell inside M can have Aₖ = 0.05, Dₖ = 0.90, and previous confidence 0.65. Then Pₖ ≈ 0.197: it leaves Tₖ and enters Cₖ. The background outside Wₖ copies source bits.

**Sweater addition (`retain_object=false`):** The marked cat torso seeds Tₖ. Sweater-relevant cells remain target-conditioned; cat and background cells that leave Tₖ keep source bits unless Cₖ calls for clearing. No extra source-object KV is blended into target queries.

These are intended mechanics, not measured outputs. A later mask change cannot undo bits already committed at an earlier scale.

The [retained-object scale ablation](LEVAR_RETAINED_SCALE_ABLATION.md) tests
earlier geometry writes and staged source-object KV. Its canvas and trajectory
outputs are experimental options; they are not the default method above.
