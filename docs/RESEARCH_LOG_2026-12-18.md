# Research log 18/12/2026: pose and identity in single-pass edit1 (Infinity-2B, IMBA)

> Previous log: [RESEARCH_LOG_2026-12-17.md](RESEARCH_LOG_2026-12-17.md). Details of exp4–13:
> [EDIT1_SCALE3_MIX.md](EDIT1_SCALE3_MIX.md). Method: [EDIT1_METHOD_DETAIL.md](EDIT1_METHOD_DETAIL.md).
> Switches: [EDIT1_TWEAKS.md](EDIT1_TWEAKS.md).
>
> Results archive: `/workspace/results_2026-12-18.zip`. `/workspace` is not a volume, so the archive must be
> downloaded before the instance is recycled.

**Conventions.** Scales are 1-based: 1 = 1×1, 2 = 2×2, **3 = 4×4**, 4 = 6×6, 5 = 8×8, 6 = 12×12, …, 13 = 64×64.
Environment variables keep their own convention: `AREDIT_START_SCALE=3` means scale 4, while `RETAIN_SCALE_BANDS`
and `MATCH_SCALES` are 1-based. Blocks are 0-based (0–31).

**How results are judged.** Images first. BLIP pose and DINO identity are averages over 4–12 cases with one
seed; they swing between near-identical images and reward a pasted-back source as "identity". Every claim below
was checked on the comparison sheets (§8). Numbers are given as support only.

---

## 0. Summary

1. **Scale 3 (4×4) is the pose.** Only a fully free scale 3 changes the pose. On 4 pose cases, pose goes from
   0.29 (edit1) to 0.83 (scale 3 free). Loosening edit1's scale-3 rule does nothing, even with a 100% flip budget
   (exp14).
2. **Scales 1–2 are the framing.** Mixing the target into them (exp15) resizes and duplicates the object and hurts
   the background, with no identity gain. They stay copied from the source.
3. **Bits are near-binary.** At temperature 0.5 each bit's probability is about 0 or 1. Soft or per-bit gates do
   almost nothing; what matters is which tokens may change (exp13, exp14).
4. **Putting the source back by position fights the new pose.** Source statistics (exp4–9), a scale-3 source bias
   (exp12), stronger retain (exp16), wider retain bands (exp17) and a content-matched bit blend (exp18) all either
   bring the old pose back or paint the old head next to the new one. The reason: retain keys keep their 2D RoPE
   position, and logit blends act at fixed token positions.
5. **New finding: AREdit reassembly at scales 4–6 destroys faces after a pose change.** It keeps source bits wherever
   the target does not strongly reject them. Once scale 3 has moved the head, those kept bits are the source's
   neck, back or sky at the new head position, so the face turns into a fur blob. Every run in which the Shiba
   (dog_01) keeps a recognisable face has reassembly off (`AREDIT_REASSEMBLY=0`). exp16–18 all ran with
   reassembly on, so their face failures are partly this effect. exp19 (running) repeats the best identity
   settings without reassembly.
6. **Full IMBA (104 edits), CPAM metrics, `edit1_s3free`:** CLIP 24.96, LPIPS 0.127, DreamSim 0.170, RMSE 30.6.
   LPIPS lies between CPAM-SD1.5 and CPAM-SDXL; DreamSim and RMSE are worse. 77% of the background error is the
   new object covering ground-truth background.
7. **Dropped by decision:** two-pass correspondence (edit2), extra modules, scales 1–2 mixing (soft keep), and
   post-processing (pixel composite) for now. The method must stay single-pass edit1 with scale 3 free.

---

## 1. Setting

- **Model.** Infinity-2B, 1024 px, CFG 4, temperature 0.5, one seed per record.
- **Rows.** E is the target prompt on the edited prefix. U is the null prompt on the edited prefix. S is the null
  prompt on the source bits.
- **edit1** ([scripts/edit1_aredit.sh](../scripts/edit1_aredit.sh)):
  - Scales 1–2: copied from the source.
  - Scale 3: kept from the source. A bit may flip only if `drop > 0.2` and `p_E ≤ 0.25`, on at most 25% of tokens.
  - Scales 4–6 inside the edit region T: AREdit reassembly. The source bit is kept wherever
    `drop = p_S − p_E ≤ 0.2`.
  - Soft retain (source keys added to attention) in blocks 3–15 at all scales.
  - Background blend outside T.
  - T is refined from cross-attention and prompt-contrast cues at scales 4–6, then frozen.
- **edit1_s3free** (current base): edit1 plus `SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3`. Scale 3 is sampled from
  the target alone; reassembly runs at scales 4–6.
- **noreasm**: s3free plus `AREDIT_REASSEMBLY=0`. Scales 4–6 inside T are sampled from the target, guided only by
  retain.
- **Test cases.**
  - 4 pose cases: dog2 sitting (0), dog_01 sitting (19), cat_3 yawning (17), new_cat_3 sleeping (40).
  - The 12-case set adds teddy standing (57), giraffe sitting (37), dog2 jumping and lying (1, 3), new_cat_3
    standing and facing the camera (41, 43), white horse jumping (61), and goat jumping over cat (80).

## 2. Metrics

| Metric | What it measures | Tool |
|---|---|---|
| pose | BLIP-VQA P(yes) for "Is this a \<target\>?" | [tools/score_edits.py](../tools/score_edits.py) |
| identity | DINOv2 similarity of the object crop, edit vs source | same |
| ghost | old-object leftovers in the vacated region | same |
| CLIP ↑ | 100 · max(cos, 0), CLIP ViT-L/14, whole edited image vs target text | [tools/eval_cpam.py](../tools/eval_cpam.py) |
| LPIPS ↓ / DS ↓ | LPIPS-alex / DreamSim on the background, edit region set to 0 in both images | same |
| RMSE ↓ | 0–255, over ground-truth background pixels | same |

The CPAM paper names its metrics but ships no code; backbone, masking and scale above are our choices. Our CLIP
values are not comparable with the paper's: the VAE reconstruction of the unedited source alone scores 21.3.
Background is the complement of the IMBA mask (the object mask for background edits), undilated.

## 3. Experiments of the day

| exp | Question | Outcome |
|---|---|---|
| 4–9 | Scale 3 free plus source statistics (bit fractions, AdaIN at scales 4–6) | Little identity; AdaIN pulls the pose back. Removed |
| 10–11 | Two-pass DINOv2 correspondence bias (edit2) | Best identity seen (dog2 keeps the German Shepherd saddle), but two passes and an extra module. Dropped |
| 12 | Scale-3 strength of that bias | λ₃ ≥ 32 copies the source layout back |
| 13 | Per-token / per-bit gate on the scale-3 bias | No gain; per-bit probabilities are 0/1 |
| 14 | edit1 scale-3 flip budget 0.4–1.0 | Pose unchanged (§3.1) |
| 15 | Scales 1–2 mixed with the target (soft keep) | Reframing and duplicates (§3.2). Removed |
| 16 | Retain switches on s3free | Stronger retain pastes the old pose (§4) |
| 17 | Retain scale and block bands on s3free | Band only moves along the same trade-off (§5) |
| 18 | In-pass content-matched bit blend | Darker coats, but second heads and messy faces (§6) |
| 19 | exp16–18's best settings without reassembly | Running (§7) |

Scripts: `scripts/exp5_*.sh` … `scripts/exp19_*.sh`. The edit2 code path is in git history (`3ca23bf`).

### 3.1 exp14: loosening edit1's scale 3 does not change the pose (4 pose cases)

| run | pose | identity |
|---|---|---|
| edit1 (budget 0.25) | 0.29 | 0.82 |
| budget 0.4 | 0.28 | 0.77 |
| budget 0.6 / 0.8 / 1.0 | 0.30 | 0.76 |
| **scale 3 free** | **0.83** | 0.52 |

A bit flips only when the target strongly rejects it (`p_E ≤ 0.25` and `drop > 0.2`). Few tokens have such bits,
so the budget stops binding at about 0.6. On the images, dog2 still stands in every budget run.

### 3.2 exp15: scales 1–2 mixed (4 pose cases)

| run | bits equal to source at scale 1 / 2 | pose | identity | LPIPS | DS | RMSE |
|---|---|---|---|---|---|---|
| s3free (copy) | 1.00 / 1.00 | 0.83 | **0.52** | **0.124** | **0.245** | **30.6** |
| λ 16 | 0.83 / 0.94 | 0.95 | 0.50 | 0.146 | 0.295 | 37.0 |
| λ 8 | 0.69 / 0.84 | 0.91 | 0.38 | 0.159 | 0.299 | 37.3 |
| λ 4 | 0.59 / 0.68 | 0.87 | 0.38 | 0.158 | 0.309 | 36.5 |

Unbiased, the target agrees with the source on only 46% and 54% of bits at scales 1 and 2: it has its own framing.
On the images, cat_3 becomes a close-up, new_cat_3 and the giraffe get a second body, and the tomato appears only as
red patches.

## 4. exp16: retain switches on s3free (12 cases)

| run | change | pose ↑ | identity ↑ | ghost ↓ |
|---|---|---|---|---|
| s3free | – | 0.61 | 0.58 | 0.19 |
| `rows_e` | `RETAIN_ROWS=e` | 0.35 | 0.82 | 0.32 |
| `logit07` | `RETAIN_SRC_LOGIT=0.7` | 0.42 | 0.68 | 0.25 |
| `logit14` | `RETAIN_SRC_LOGIT=1.39` | 0.35 | 0.76 | 0.31 |
| `bbox` | `RETAIN_SRC_POS=bbox` | 0.59 | 0.54 | 0.16 |
| `excl10` | `RETAIN_SRC_EXCLUDE=0.1` | 0.61 | 0.52 | 0.18 |
| `rows_e_bbox` | `rows_e` + `bbox` | 0.54 | 0.73 | 0.22 |

What the images show:

- **`rows_e` and `logit*`:** identity rises because the old pose is pasted back. dog2 and dog_01 grow a second
  head, sitting bodies get standing legs, and new_cat_3 gets a second body. Stronger settings are worse.
- **`bbox` and `excl10` alone:** look like s3free. At default strength the key positions do not matter.
- **`rows_e_bbox`:** the bbox mode re-rotates source keys from the source box onto the new box T (a rigid
  stretch per axis). Colours come back: the horse stays white and dogs 1 and 3 keep the German Shepherd coat. A box
  cannot rotate a head, though. dog_01's head is blurry with double ears, and on dog2 the source's side-view muzzle
  is pasted under the new head.

## 5. exp17: where the default retain acts (12 cases)

Default retain is blocks 3–15 at scales 1–13; only the band changes.

| run | scales | blocks | pose ↑ | identity ↑ | ghost ↓ |
|---|---|---|---|---|---|
| s3free | 1–13 | 3–15 | 0.61 | 0.58 | 0.19 |
| `sc4_13` | 4–13 | 3–15 | 0.57 | 0.57 | 0.18 |
| `sc5_13` | 5–13 | 3–15 | 0.64 | 0.57 | 0.18 |
| `sc7_13` | 7–13 | 3–15 | 0.69 | 0.49 | 0.15 |
| `sc1_6` | 1–6 | 3–15 | 0.72 | 0.48 | 0.16 |
| `L3_21` | 1–13 | 3–21 | 0.48 | 0.64 | 0.21 |
| `L3_31` | 1–13 | 3–31 | 0.42 | 0.77 | 0.23 |
| `L16_31` | 1–13 | 16–31 | 0.74 | 0.42 | 0.13 |
| `L0_31` | 1–13 | 0–31 | 0.21 | 0.86 | 0.30 |

- **Retain at scales 1–3 has no visible effect:** `sc4_13` looks like s3free. Identity comes from retain at scales
  4–6 and 7–13 together.
- **More blocks mean stronger retain and the same failure as exp16.** `L3_31` and `L0_31` paste the old pose back,
  with a second head on dog2, dog_01 and the teddy. `L3_21` is the mild version: a darker coat on dog2, but the
  teddy has a second head.
- **Blocks 16–31 alone give the weakest identity.** The useful retain sits in the early and middle blocks.
- **Conclusion:** the band only moves along the same pose–identity curve. Position-based retain cannot add
  identity without the old layout.

## 6. exp18: in-pass content-matched bit blend (12 cases)

**Idea.** Blend source bits by part, not by position, inside the single pass.

**How it works:**

1. At block `MATCH_LAYER` (default 15), take the hidden states of row E (edited) and row S (source), and center
   each on its mean token. Raw cosine was 0.86–0.96 for every pair, which made matching useless; after centering
   the median similarity is about 0.3–0.4.
2. Match each query token in T to the source-object token with the highest cosine.
3. At the scales in `MATCH_SCALES`, add `λ · w · onehot(source bit of the match)` to row E's bit logits. The
   weight is `w = clamp((sim − lo)/(hi − lo))`.

**Switches:** `MATCH_LAMBDA` (0 = off), `MATCH_SCALES` (default 4-6), `MATCH_LAYER`, `MATCH_SIM_LO/HI`.

**Match check.** On new_cat_3 the map sends tail to tail and head to head. T also contains background tokens,
which match poorly.

| run | change | pose ↑ | identity ↑ | ghost ↓ |
|---|---|---|---|---|
| s3free | – | 0.61 | 0.58 | 0.19 |
| `m4` | λ 4, scales 4–6 | 0.60 | 0.61 | 0.22 |
| `m8` | λ 8, scales 4–6 | 0.51 | 0.67 | 0.26 |
| `m8_s58` | λ 8, scales 5–8 | 0.51 | 0.70 | 0.24 |
| `m8_s4_10` | λ 8, scales 4–10 | 0.49 | 0.74 | 0.26 |
| `m8_L8` | λ 8, match at block 8 | 0.44 | 0.70 | 0.29 |

(All with `MATCH_SIM_LO=0.30 MATCH_SIM_HI=0.55`.)

**What the images show.** The dog2 coat is darker and its face stays clean. But dogs 1 and 3 and the teddy get a
second head, and dog_01's head is messy. The match is only as good as the hidden states at the new head, and those
are already corrupted by reassembly (§0.5). Not adopted.

## 7. Identity follows the new pose only without reassembly (qualitative)

**dog_01 (Shiba, side view → sitting, front view).** The face is recognisable only in runs with reassembly off:
exp7 `noreasm`, the edit2 runs and exp13. In every run with reassembly on (s3free, exp16–18), the head is a fur
blob or doubled.

**dog2_standing → sitting**, all 20 runs ([outputs/compare/dog2_all_runs.png](../outputs/compare/dog2_all_runs.png)):

| group | runs | what the image looks like |
|---|---|---|
| Sitting, German Shepherd identity, clean face | edit2 `corr_l8_s4free` (exp11), `s3l8`, `s3l16` (exp12) | black saddle and dark ears; `s3l16` best. Ears droop. All are two-pass with reassembly off |
| Sitting, clean face, generic dog | s3free, exp7 `noreasm`, `bbox`, `sc5_13`, exp15 `ks16`, exp13 `tk32_65` (two-pass) | pose right, coat becomes a plain tan dog (`tk32_65` keeps a little saddle); `noreasm` has the clearest face |
| Sitting, some identity | `L3_21`, `m8_s58`, `m8_s4_10` | darker back, face fine, small grey blob where the old head was |
| Broken | `rows_e`, `L3_31` (second head), `rows_e_bbox` (side-view muzzle pasted under the head) | – |
| Pose not changed | edit1, exp14 budget 1.0 | still standing |

**Reading.** On both dogs, every result that has both a clean face and identity was made with reassembly off.
The remaining question is whether single-pass identity settings (`rows_e_bbox`, `L3_21`, matched blend), which
looked harmful on top of reassembly, become useful without it.

**exp19** ([scripts/exp19_noreasm_identity.sh](../scripts/exp19_noreasm_identity.sh), 12 cases, base
`SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 AREDIT_REASSEMBLY=0`):

| run | added on the noreasm base |
|---|---|
| `noreasm` | – |
| `noreasm_rows_e_bbox` | `RETAIN_ROWS=e RETAIN_SRC_POS=bbox` |
| `noreasm_L3_21` | `RETAIN_LAYER_BANDS=3-21` |
| `noreasm_m8_s58` | `MATCH_LAMBDA=8 MATCH_SCALES=5-8 MATCH_SIM_LO=0.30 MATCH_SIM_HI=0.55` |

Status at the time of writing: `noreasm` is done and `noreasm_rows_e_bbox` is half done. Results go to
`outputs/exp19_noreasm_identity`. Next: per-case comparison sheets, judged on the dog_01 face, the dog2 coat, the
teddy and the cats.

**Risk.** Without reassembly the background-side bits of T are no longer protected. On the full benchmark this may
raise the background error on replace edits, and it may make the "no change" records (§8) change.

## 8. Full IMBA benchmark (104 edits)

`edit1_s3free` ([scripts/full_imba.sh](../scripts/full_imba.sh), `outputs/full_imba/edit1_s3free`):

| group | n | CLIP ↑ | LPIPS ↓ | DS ↓ | RMSE ↓ |
|---|---|---|---|---|---|
| **all** | 104 | 24.96 | 0.127 | 0.170 | 30.6 |
| retain (pose / action) | 42 | 24.70 | 0.136 | 0.214 | 32.2 |
| replace / add | 56 | 25.33 | 0.130 | 0.153 | 30.8 |
| background | 6 | 23.35 | 0.038 | 0.016 | 17.1 |
| VAE reconstruction only | 104 | 21.33 | 0.046 | 0.005 | 8.7 |

CPAM Table II (paper, SD-based, CLIP / LPIPS / DS / RMSE):

| method | CLIP | LPIPS | DS | RMSE |
|---|---|---|---|---|
| CPAM-SDXL | 29.77 | 0.118 | 0.044 | 18.90 |
| CPAM-SD1.5 | 29.26 | 0.180 | 0.072 | 23.42 |
| PnP | 29.03 | 0.238 | 0.075 | 24.36 |

Where the background error comes from (ground-truth background pixels):

| region | share of pixels | share of squared error | RMSE |
|---|---|---|---|
| inside the new object mask T | 13% | **77%** | 75.9 |
| edit mask outside T (dilation ring) | 5% | 12% | 48.0 |
| outside the edit mask | 82% | 11% | 11.7 |

**What the images show:**

- **Edits that work:** dog2 sitting, jumping and lying; dog_01 sitting and jumping; new_cat_3 standing, jumping and
  facing the camera; the jumping horse; goat and cat (79–82); cyclist; traffic jam; person on elephant; flower,
  fruit and tree swaps.
- **Edits that do nothing:** giraffe (35–37), standing bear (84) and elephant (87), teddy poses (56–59), birds (8,
  10, 11), tennis ball → tomato (5), Messi rugby / tennis ball (100–101), cookie next to the lamp (103).
- **Artifacts:**
  - a yellow-orange halo along the mask edge on every white_horse2 edit (61, 71, 72, 94–96);
  - distorted arms (29, 30);
  - a new face on the thumbs-up edit (31).
- **T grows on edits that should not need it:** bananas from 0.23 to 0.34 of the image, cats 41–43 from 0.42 to
  0.55.
- **Pixel composite (parked).** Edited pixels inside T ∪ input mask, source elsewhere, 9 px feather: LPIPS 0.079,
  DS 0.161, RMSE 26.3 at CLIP 24.83. Post-processing is parked until in-pass identity is solved.
- **The plain edit1 full run was stopped** after 15 records (`outputs/full_imba/edit1`). It is not needed now that
  scale 3 is free.

## 9. Open problems and next steps

1. **Finish exp19 and judge it on images.** If a noreasm variant keeps the dog_01 face and adds coat identity on
   dog2, run it on the full IMBA with CPAM metrics. Compare against `edit1_s3free`, especially on replace edits.
2. **Faces under a view change.** Position-based retain, even box-mapped, cannot rotate a head. The content-matched
   blend has not yet been tested on a clean (noreasm) base.
3. **Ghost at the old head position.** Many single-pass runs leave a faint grey blob where the source head was.
4. **T over-growth** inflates the background error on non-pose edits (`REFINE_BOUND`).
5. **Edits that do nothing** (~15 records): reassembly at scales 4–6 keeps the source; for replace records there is
   no source object to keep. Turning reassembly off may fix part of this; to be checked in the full run.
6. **Evidence.** One seed and 4–12 cases. Images decide; add seeds before any final claim.
7. **Process.** Two edit jobs on the 47 GB GPU run out of memory, so sweeps run one after another.

## 10. Code and files

| File | What | State |
|---|---|---|
| [infinity/models/cpam_editor.py](../infinity/models/cpam_editor.py) | editor; content-matched blend (`match_*` in `EditConfig`, logged in `match`) | blend uncommitted |
| [tools/run_cpam_edit.py](../tools/run_cpam_edit.py) | `--match_lambda`, `--match_scales`, `--match_layer`, `--match_sim_lo/hi` | uncommitted |
| [scripts/edit_cpam.sh](../scripts/edit_cpam.sh) | passes `MATCH_*` | uncommitted |
| [tools/eval_cpam.py](../tools/eval_cpam.py) | CPAM metrics by group, VAE floor row | committed |
| [scripts/full_imba.sh](../scripts/full_imba.sh) | single-pass edit1 on all 104 records + metrics (`NAME=`, any edit1 variable) | committed |
| [scripts/exp14_s3_budget.sh](../scripts/exp14_s3_budget.sh) | scale-3 flip budget sweep | committed |
| [scripts/exp16_retain_s3free.sh](../scripts/exp16_retain_s3free.sh) | retain switches on s3free | committed |
| [scripts/exp17_retain_bands.sh](../scripts/exp17_retain_bands.sh) | retain scale and block bands | committed |
| [scripts/exp18_match_blend.sh](../scripts/exp18_match_blend.sh) | content-matched blend sweep | uncommitted |
| [scripts/exp19_noreasm_identity.sh](../scripts/exp19_noreasm_identity.sh) | identity settings without reassembly | uncommitted |

**Outputs:**

- `outputs/full_imba/edit1_s3free`
- `outputs/exp14_*` … `outputs/exp19_noreasm_identity`
- comparison sheets in `outputs/compare/`: `dog2_all_runs.png`, `dog01_all_runs.png`, `best_12cases.png`,
  `dog2_best.png`

**Git.** Branch `edit2`. Four local commits (`5266143`, `3ca23bf`, `303b363`, `5d0f04d`) are not pushed, because
the instance has no GitHub credentials.

**Reproduce:**

- the full run: `NAME=edit1_s3free SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 bash scripts/full_imba.sh`
- the noreasm full run: add `AREDIT_REASSEMBLY=0` and set `NAME=edit1_noreasm`.
