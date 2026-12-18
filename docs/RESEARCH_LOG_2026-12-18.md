# Research log 18/12/2026: the pose lives at scale 3; identity has to follow the new pose (Infinity-2B, IMBA)

> **For the next session.** Previous log: [RESEARCH_LOG_2026-12-17.md](RESEARCH_LOG_2026-12-17.md). Details of
> exp4–13 (statistics, correspondence, edit2): [EDIT1_SCALE3_MIX.md](EDIT1_SCALE3_MIX.md). Method:
> [EDIT1_METHOD_DETAIL.md](EDIT1_METHOD_DETAIL.md). Switches: [EDIT1_TWEAKS.md](EDIT1_TWEAKS.md).
>
> Results archive: `results_2026-12-18.zip` (edited images, sources, score files and comparison sheets; §8).
> `/workspace` is not a volume, so `outputs/` on the server is lost on recycle: keep the archive.

Scale numbers are 1-based (1 = 1×1, 2 = 2×2, **3 = 4×4**, 4 = 6×6, 5 = 8×8, 6 = 12×12, …, 13 = 64×64).
Environment variables keep their own convention (`AREDIT_START_SCALE=3` is scale 4). Blocks are 0-based (0–31).

---

## 0. Summary

1. **Scale 3 (4×4) is the pose.** Only a fully free scale 3 changes the pose: on the 4 pose cases, BLIP pose
   0.29 (edit1) → 0.83 (scale 3 free), DINO identity 0.82 → 0.52. Loosening edit1's scale 3 does nothing, even
   with a 100% flip budget (exp14).
2. **Scales 1–2 are the framing, not the pose.** Mixing the target into them (exp15) changed the object's size and
   position, duplicated bodies and hurt the background, with no identity gain. Keep copying them.
3. **Bits are near-binary.** At temperature 0.5 each bit's probability is ~0 or ~1, so soft or per-bit gates do
   almost nothing; only the choice of which tokens may flip matters (exp13, exp14).
4. **Putting the source back by position fights the new pose.** Statistics/AdaIN (exp4–9), a scale-3 source bias
   (exp12) and stronger soft retain (exp16) all bring the old pose back or paint it on top (second head,
   standing legs). Retain keys keep their 2D RoPE position, so a query copies what the source had at that spot.
5. **Best single-pass identity so far: retain on row E only + box-mapped source keys** (`rows_e_bbox`, exp16):
   identity 0.58 → 0.73 at pose 0.61 → 0.54 on 12 cases; source colours come back. Faces still fail when the
   head changes view (one box cannot rotate a head).
6. **Full IMBA (104 edits), CPAM metrics, `edit1_s3free`:** CLIP 24.96, LPIPS 0.127, DreamSim 0.170, RMSE 30.6.
   LPIPS sits between CPAM-SD1.5 and CPAM-SDXL; DreamSim and RMSE are worse. 77% of the background error is the
   new object covering ground-truth background.
7. **Dropped:** the two-pass correspondence method (edit2): it helped identity but adds a module and a pass.

---

## 1. Setting

- Model: Infinity-2B, 1024 px, CFG 4, temperature 0.5, one seed per record.
- Streams: E (target prompt, edited prefix), U (null prompt, edited prefix), S (null prompt, source bits).
- **edit1** ([scripts/edit1_aredit.sh](../scripts/edit1_aredit.sh)): scales 1–2 copied; scale 3 source-first
  (a bit flips only if `drop > 0.2` and `p_E ≤ 0.25`, on ≤ 25% of tokens); AREdit reassembly at scales 4–6
  inside T (keep the source bit where `drop = p_S − p_E ≤ 0.2`); soft retain blocks 3–15, all scales;
  background blend. T is refined from cross-attention and prompt-contrast cues at scales 4–6, then frozen.
- **edit1_s3free**: edit1 with `SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3` (scale 3 fully target, no
  reassembly there). Everything else unchanged.
- Pose cases: dog2 sitting (0), dog_01 sitting (19), cat_3 yawning (17), new_cat_3 sleeping (40); extended set adds
  teddy standing (57), giraffe sitting (37), dog2 jumping / lying (1, 3), new_cat_3 standing / facing camera
  (41, 43), white horse jumping (61), goat jumping over cat (80).

## 2. Metrics

| Metric | What | Tool |
|---|---|---|
| pose | BLIP-VQA P(yes) to "Is this a \<target\>?" | [tools/score_edits.py](../tools/score_edits.py) |
| dino_id | DINOv2 similarity of the object crop, edit vs source | same |
| ghost | old-object leftovers in the vacated region | same |
| CLIP ↑ | 100 · max(cos, 0), CLIP ViT-L/14, whole edited image vs target text | [tools/eval_cpam.py](../tools/eval_cpam.py) |
| LPIPS ↓ / DS ↓ | LPIPS-alex / DreamSim on the background, edit region set to 0 in both images | same |
| RMSE ↓ | 0–255, over ground-truth background pixels | same |

The CPAM paper names its metrics but ships no code; backbone, masking and scale above are our choices. Our CLIP
values are not comparable with the paper's (the VAE reconstruction of the source alone scores 21.3). Background =
complement of the IMBA mask (object mask for background edits), undilated.

## 3. Experiments of the day

| exp | Question | Result |
|---|---|---|
| 4–9 | Free scale 3 + source statistics (bit fractions, AdaIN at scales 4–6 / 5–6 / overlap) | Little identity gain; AdaIN pulls the pose back; overlap fit worse. Removed |
| 10–11 | Two-pass DINOv2 correspondence bias (edit2), scale 4 free | λ 8: pose 0.81, identity 0.60; dog_01 keeps a face only with scale 4 unbiased |
| 12 | Scale-3 strength of the bias, λ₃ 8–64 | λ₃ ≥ 32 copies the source layout back (pose 0.52, identity 0.71) |
| 13 | Per-token / per-bit gate on the scale-3 bias | No gain; per-bit p is ~0/1, the dropped tokens hold the colour too |
| 14 | edit1 scale-3 flip budget 0.4 / 0.6 / 0.8 / 1.0 | Pose stays 0.28–0.30 (edit1: 0.29); 0.6–1.0 identical |
| 15 | Scales 1–2 as target + source mix (soft keep λ 4 / 8 / 16) | Pose 0.87–0.95 but identity 0.38–0.50, reframing, duplicates, background worse. Removed |
| 16 | Soft-retain switches on s3free (12 cases) | see §4 |
| 17 | Which scales / blocks the default retain acts on (12 cases) | see §5 |

Details and tables for exp4–13: [EDIT1_SCALE3_MIX.md](EDIT1_SCALE3_MIX.md). Scripts: `scripts/exp5_*.sh` …
`scripts/exp17_*.sh`. exp15's switch and edit2's code path stay in git history (`3ca23bf`); exp15 was reverted.

### exp14: loosening edit1's scale 3 does not change the pose (4 pose cases)

| run | pose | identity |
|---|---|---|
| edit1 (budget 0.25) | 0.29 | 0.82 |
| budget 0.4 | 0.28 | 0.77 |
| budget 0.6 / 0.8 / 1.0 | 0.30 | 0.76 |
| **scale 3 free** | **0.83** | 0.52 |

A bit may flip only when the target strongly rejects it (`p_E ≤ 0.25` and `drop > 0.2`); few tokens have such
bits, so the budget stops binding at ~0.6.

### exp15: scales 1–2 mixed (4 pose cases; background on 9 records)

| run | bits = source at s1 / s2 | pose | identity | LPIPS | DS | RMSE |
|---|---|---|---|---|---|---|
| s3free (copy) | 1.00 / 1.00 | 0.83 | **0.52** | **0.124** | **0.245** | **30.6** |
| λ 16 | 0.83 / 0.94 | 0.95 | 0.50 | 0.146 | 0.295 | 37.0 |
| λ 8 | 0.69 / 0.84 | 0.91 | 0.38 | 0.159 | 0.299 | 37.3 |
| λ 4 | 0.59 / 0.68 | 0.87 | 0.38 | 0.158 | 0.309 | 36.5 |

Before the bias the target agrees with the source on only 46% / 54% of the bits at scales 1 / 2: it has its own
framing. Images: cat_3 becomes a close-up, new_cat_3 and the giraffe get a second body, the tomato appears only as
red patches on the ball.

## 4. exp16: soft-retain switches on s3free (12 cases)

| run | change | pose ↑ | identity ↑ | ghost ↓ | LPIPS ↓ | DS ↓ | RMSE ↓ |
|---|---|---|---|---|---|---|---|
| s3free | – | 0.61 | 0.58 | 0.19 | 0.131 | 0.277 | 31.3 |
| `rows_e` | `RETAIN_ROWS=e` | 0.35 | 0.82 | 0.32 | 0.104 | 0.202 | 24.1 |
| `logit07` | `RETAIN_SRC_LOGIT=0.7` | 0.42 | 0.68 | 0.25 | 0.123 | 0.244 | 29.1 |
| `logit14` | `RETAIN_SRC_LOGIT=1.39` | 0.35 | 0.76 | 0.31 | 0.108 | 0.215 | 26.2 |
| `bbox` | `RETAIN_SRC_POS=bbox` | 0.59 | 0.54 | 0.16 | – | – | – |
| `excl10` | `RETAIN_SRC_EXCLUDE=0.1` | 0.61 | 0.52 | 0.18 | – | – | – |
| **`rows_e_bbox`** | both | 0.54 | **0.73** | 0.22 | 0.122 | 0.248 | 27.9 |

(pose averages BLIP over all 12 prompts; the lying dog, giraffe and teddy score ~0 in every run.)

- `rows_e`, `logit*`: identity rises mostly because the old pose is pasted back: second head (dog2, dog_01),
  standing legs under a sitting body, a second cat body (new_cat_3). Stronger = worse.
- `bbox`, `excl10` alone: look like s3free; at default strength the key positions do not matter.
- `rows_e_bbox`: CFG amplifies retain and the box map moves the source keys onto the new body. The jumping horse
  stays white, dogs 1 and 3 keep the German Shepherd coat, cat_3 cream, new_cat_3 orange; poses mostly hold.
  Failures: dog_01's head (blurry, double ears; pose 0.14), muddled cat faces (41, 43), darker dog2 face.

## 5. exp17: where the default retain acts (12 cases)

Default retain (blocks 3–15, scales 1–13 in s3free); only the band changes.

| run | scales | blocks | pose ↑ | identity ↑ | ghost ↓ | LPIPS ↓ | DS ↓ | RMSE ↓ |
|---|---|---|---|---|---|---|---|---|
| s3free | 1–13 | 3–15 | 0.61 | 0.58 | 0.19 | 0.131 | 0.277 | 31.3 |
| `sc4_13` | 4–13 | 3–15 | 0.57 | 0.57 | 0.18 | 0.135 | 0.273 | 32.7 |
| `sc5_13` | 5–13 | 3–15 | 0.64 | 0.57 | 0.18 | 0.137 | 0.279 | 33.0 |
| `sc7_13` | 7–13 | 3–15 | 0.69 | 0.49 | 0.15 | 0.142 | 0.290 | 34.6 |
| `sc1_6` | 1–6 | 3–15 | 0.72 | 0.48 | 0.16 | 0.137 | 0.277 | 32.6 |
| `L3_21` | 1–13 | 3–21 | 0.48 | 0.64 | 0.21 | 0.124 | 0.257 | 30.2 |
| `L3_31` | 1–13 | 3–31 | 0.42 | 0.77 | 0.23 | 0.112 | 0.229 | 26.3 |
| `L16_31` | 1–13 | 16–31 | 0.74 | 0.42 | 0.13 | 0.134 | 0.259 | 31.1 |
| `L0_31` | 1–13 | 0–31 | 0.21 | 0.86 | 0.30 | 0.095 | 0.184 | 22.9 |

- **Retain at scales 1–3 does nothing visible** (`sc4_13` ≈ s3free). Blending the source into scale 3 through
  retain neither adds identity nor fights the pose. Identity comes from retain at scales 4–6 and 7–13 together
  (dropping either loses ~0.1).
- **More blocks = stronger retain = the same failure as exp16.** `L3_31` and `L0_31` paste the old pose back
  (second head on dog2, dog_01 and the teddy; L0_31 is close to the source pose, pose 0.21). `L3_21` is the mild
  version (white horse, teddy with a second head). Blocks 0–2 alone carry a lot of retain strength.
- Blocks 16–31 only: weakest identity. The useful retain is in the early-to-middle blocks.
- Conclusion: the band only moves along the same pose–identity curve. Position-based retain cannot add identity
  without the old layout; the blend has to follow the new pose (content-matched), see §7.

## 6. Full IMBA benchmark (104 edits)

`edit1_s3free` ([scripts/full_imba.sh](../scripts/full_imba.sh), `outputs/full_imba/edit1_s3free`):

| group | n | CLIP ↑ | LPIPS ↓ | DS ↓ | RMSE ↓ |
|---|---|---|---|---|---|
| **all** | 104 | 24.96 | 0.127 | 0.170 | 30.6 |
| retain (pose / action) | 42 | 24.70 | 0.136 | 0.214 | 32.2 |
| replace / add | 56 | 25.33 | 0.130 | 0.153 | 30.8 |
| background | 6 | 23.35 | 0.038 | 0.016 | 17.1 |
| VAE reconstruction only | 104 | 21.33 | 0.046 | 0.005 | 8.7 |

CPAM Table II (paper, SD-based): CPAM-SDXL 29.77 / 0.118 / 0.044 / 18.90; CPAM-SD1.5 29.26 / 0.180 / 0.072 /
23.42; PnP 29.03 / 0.238 / 0.075 / 24.36.

Where the background error comes from (ground-truth background pixels):

| region | share of pixels | share of squared error | RMSE |
|---|---|---|---|
| inside the new object mask T | 13% | **77%** | 75.9 |
| edit mask outside T (dilation ring) | 5% | 12% | 48.0 |
| outside the edit mask | 82% | 11% | 11.7 |

- Works: dog2 sitting / jumping / lying, dog_01 sitting / jumping, new_cat_3 standing / jumping / facing camera,
  jumping horse, goat and cat (79–82), cyclist, traffic jam, person on elephant, flower / fruit / tree swaps.
- No change: giraffe (35–37), standing bear (84) and elephant (87), teddy poses (56–59), birds (8, 10, 11),
  tennis ball → tomato (5), Messi rugby / tennis ball (100–101), cookie next to the lamp (103).
- Artifacts: yellow-orange halo along the mask edge on every white_horse2 edit (61, 71, 72, 94–96); distorted
  arms (29, 30); a new face on the thumbs-up edit (31).
- T grows on edits that should not need it (bananas 0.23 → 0.34 of the image, cats 41–43 0.42 → 0.55).
- A pixel composite (edited pixels inside T ∪ input mask, source elsewhere, 9 px feather) would give LPIPS 0.079,
  DS 0.161, RMSE 26.3 at CLIP 24.83. Parked: post-processing is out of scope for now.

The plain edit1 (AREdit-like defaults) full run is queued: §6b below when finished.

## 7. Open problems and next steps

1. **Identity on heads and faces when the view changes.** Position-based retain (even box-mapped) cannot rotate a
   head; this is the main open problem.
2. **Content-matched blending.** exp16/17: strength and band only trade pose for identity; retain at scales 1–3 is
   inert. Identity must be blended by part, not position (e.g. match rows E and S hidden states, scale ≥ 4).
3. **T over-growth** inflates the background error on non-pose edits (`REFINE_BOUND`).
4. **Edits that do nothing** (~15 records): reassembly at scales 4–6 keeps the source; for replace records there
   is no source object to keep.
5. **Evidence:** one seed, 4–12 cases; BLIP pose swings between near-identical images. Check images, add seeds.
6. Process: two edit jobs on the 47 GB GPU run out of memory; run sweeps one after another.

## 8. Code and files

| File | What |
|---|---|
| [tools/eval_cpam.py](../tools/eval_cpam.py) | CPAM metrics (CLIP, LPIPS, DreamSim, RMSE) by group, VAE floor row |
| [scripts/full_imba.sh](../scripts/full_imba.sh) | single-pass edit1 on all 104 records + metrics (`NAME=`, any edit1 variable) |
| [scripts/exp14_s3_budget.sh](../scripts/exp14_s3_budget.sh) | edit1 scale-3 flip budget sweep |
| [scripts/exp16_retain_s3free.sh](../scripts/exp16_retain_s3free.sh) | retain switches on s3free |
| [scripts/exp17_retain_bands.sh](../scripts/exp17_retain_bands.sh) | retain scale / block bands on s3free |

Reproduce the full run: `NAME=edit1_s3free SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3 bash scripts/full_imba.sh`.
