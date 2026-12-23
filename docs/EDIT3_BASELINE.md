# edit3 baseline: target-prompt stream + soft retain on the inverted source K/V

Code: [infinity/models/edit3_baseline.py](../infinity/models/edit3_baseline.py) ·
runner: [tools/run_edit3_baseline.py](../tools/run_edit3_baseline.py) ·
scripts: [scripts/edit3_baseline.sh](../scripts/edit3_baseline.sh) (one run),
[scripts/exp5_edit3.sh](../scripts/exp5_edit3.sh) (baseline + tweaks, scores, montage).

Unlike edit1/edit2, nothing is copied from the source, there is no mask refinement and no AREdit. The prompt drives
every scale. The source is used in only two places: the background blend, and the source K/V inside the mask.

## 1. Method

Three batch rows go through the transformer together at every scale:

| row | role | prompt | input at scale k |
|---|---|---|---|
| E | edit stream | target, SOS(target) | edited running sum |
| U | CFG partner of E | null, SOS(null) | the same as E |
| S | source stream, the "inversion" | `SRC_PROMPT`: null / class / target | the **source** running sum |

**Source K/V from inversion.** In a VAR model the inversion is exact and needs no optimisation. The VAE's multi-scale
quantiser gives the source image's bit labels at every scale. Row S is *teacher-forced* with them: its input at
scale k is the source residuals of scales < k, upsampled and summed, which is the same input Infinity would get
if it had sampled exactly the source. Row S is never sampled. Its only output is the KV cache of every block: the
source K/V of all positions at all scales seen so far. IMBA has no source prompt, so row S uses the null prompt.

**Source row prompt: two configs** (`exp5_edit3.sh` runs every setting under both, `<run>__null` and `<run>__class`).
The image reaches row S only through its input tokens, and the newest scale always lags one scale behind: at
scale 1 (1×1) row S's K/V are SOS + prompt only, at scale 2 they have seen only the 1×1 mean colour. Under the null
prompt the AdaLN of every block is also unconditional, so the source K/V hold the image but little class meaning,
and they sit in a different AdaLN space from E's target-conditioned queries.
- `null`: Infinity's null prompt (cfg_uncond cut to the target length), the default.
- `class`: "A photo of a dog." from the head noun of `object_prompt` ("teddy bear" kept as a compound). That head
  noun names the *target* object, so it is the source class only for `retain_object=true` records (pose and
  attribute edits). Other records fall back to `null`, and results.jsonl logs `src_prompt` / `src_prompt_text`. A
  `source_class` field in data.json overrides it. Template: `SRC_CLASS_TEMPLATE` (default `A photo of {}.`).

**Soft retain.** In a retain block, every query of rows E and U inside the mask (area fraction of M > 0 on that
scale's grid) attends to

    softmax( q · [K_own(scales ≤ k) ; K_src(scales ≤ k)] / √d + [0 ; src_logit] ) · [V_own ; V_src]

in one softmax. Both sets of keys carry 2D RoPE at their own positions. Queries outside the mask attend to their own
K/V only. By default every block, every scale and every source position is used (`SRC_KEYS=all`).

**Per scale:** blocks → CFG on logits (E vs U, Infinity's `cfg_insertion_layer=0`) → one sample → residual
upsampled to the finest VAE grid and blended with the source residual (area fraction of M) → next inputs (E/U ← edited
sum, S ← source sum). The mask is M_0 dilated by 0.1·√area (CPAM's default) and stays fixed.

**Sanity check built in.** With `retain=False, blend=False` (variant `t2i`) the loop is Infinity's own
`autoregressive_infer_cfg` on the target prompt, and the same seed gives the same image (up to the numerics of
Infinity's fused norms). If `t2i` looks like a normal Infinity sample for the prompt, the re-implemented blocks are
right.

**Variants** (one run can do all three): `base` = blend + retain, `noretain` = blend only (what the prompt does
inside the mask with no source K/V), `t2i` = neither.

**Diagnostic `src_mass`** (results.jsonl, per scale): the mean softmax mass that row E's retain queries put on the
source keys (128 sampled queries, all heads and retain blocks). ≈0.5 means the queries read about as much from the
source as from their own stream. It tells you how strong retain *actually* is, independently of how it is set.

## 2. What to expect from the baseline

With `SRC_KEYS=all` at every scale, the source key at the query's **own position** (same RoPE, near-identical
content at coarse scales) is the easiest match. So the baseline will probably sit at one of two ends:

- **too strong**: the mask region is rebuilt close to the source and the pose or attribute barely changes
  (`change_in` low, `gain` well below `noretain`'s, `dino_id` high), or
- **too weak** at the coarse scales, where the layout is set: the object follows the prompt but becomes a generic
  member of its class (the edit1 finding: scale 3 (4×4) decides pose against identity).

`noretain` against `base`, together with the `src_mass` row per scale, shows which end you are at.

## 3. Recommended tweaks (most promising first)

1. **Fixed-ratio retain instead of one shared softmax.** One softmax over the concatenated keys is a convex mix of
   two attentions, `(1−ρ)·Attn(q, K_own) + ρ·Attn(q, K_src)`, where ρ is set implicitly by the log-sum-exp gap
   between the two key sets. That gap changes per query, per scale and with the number of source keys. Set ρ
   explicitly instead: two SDPA calls and a weighted sum. Then a per-scale schedule ρ_k (e.g. 0.2 at scales 1–4 so
   the prompt sets the pose, 0.5–0.7 at 5–13 for texture and identity) means the same thing on every image. It is
   about 10 lines in `_self_attention`, and `src_mass` already tells you which ρ the baseline uses implicitly.
2. **Two-weight CFG (identity vs prompt).** Retain on E and U makes CFG's E − U cancel most of the source signal.
   Retain on E only (T5) multiplies it by w. Neither lets you set the two strengths separately. Add a fourth row
   U₀ (null prompt, no retain) and merge the logits the InstructPix2Pix way:
   `ℓ = ℓ_U₀ + w_src (ℓ_U − ℓ_U₀) + w_txt (ℓ_E − ℓ_U)`, with E and U both retaining. `w_src` = how much the
   source is followed, `w_txt` = how much the prompt is. This costs one more row.
3. **A prompt for the source row that matches the edit stream.** Source K/V computed under the null prompt are
   "unconditional" features, while E's are target-conditioned. Options, cheapest first: `SRC_PROMPT=target` (T6), a
   generic source prompt built from the head noun ("a photo of a dog", from `object_prompt`), or one source row per
   edit row (S_tgt for E, S_null for U, so each CFG half reads source K/V under its own prompt).
4. **Scale and block schedule of retain** (T3, T4). Read these with the `src_mass` table. If identity is lost at
   scale 3 even with retain on there, the next lever is scale 3 itself (edit2's `SCALE3_MIX`), not stronger retain.
5. **Let the pose leave M_0 at coarse scales.** The blend mask is the old silhouette, so a new pose has to fit
   inside it. Blend with bbox(dilated M_0) at scales 1–4 and with M_0 afterwards, as edit1's `LOOSE_REGION` does,
   while the source keys keep using M_0.
6. **Which source keys** (T1): `object` (source object only) against `all`. With `all`, background source keys
   almost duplicate the queries' own background keys, so they mostly change how ρ is normalised. That makes (1) the
   cleaner fix.

Not re-proposed: retain without RoPE on the source keys (tried on edit1, rejected).

## Mask refinement and background restoration (variant `restore`, no identity yet)

Code: [infinity/models/edit3_refine.py](../infinity/models/edit3_refine.py), run: `bash scripts/edit3_restore.sh`.

1. **Pass 1**: target prompt, no retain, blend region = input mask dilated by 0.3 (`BLEND_PAD`), so the pose is free.
2. **Object mask T**: per-token cross-attention to the head noun (blocks 3-13, scales 7-13), Otsu, GrabCut, 3% dilation.
3. **Prefill**: the vacated area (M_0 minus T) gets translated copies of the image's own background (`FILL=shift`),
   and the result is encoded as the new source.
4. **Pass 2**: T keeps the pass-1 residuals, outside M_0 are the source's, the vacated area takes the prefill
   and is sampled only from `FILL_START` on (null prompt, source background K/V: `BG_KV`).

Findings (5 cases, seed 0): background K/V alone (`FILL=none FILL_START=1`, any `BG_KV`) does not remove the old
object: the hole has its silhouette and the model paints a new thing in it. The prefill is what fixes it. With a smooth
prefill, grass and branches stay blurred, whether or not the K/V are read.

## 4. Run

    bash scripts/edit3_baseline.sh                      # 5 cases x {base, noretain, t2i} -> outputs/edit3_baseline_2b
    bash scripts/exp5_edit3.sh                          # baseline + T1-T6, scores.csv, src_mass.txt, montage
    PART=B,T2 bash scripts/exp5_edit3.sh

Download `outputs/exp5_edit3.summary.tar.gz` before the instance is released.
