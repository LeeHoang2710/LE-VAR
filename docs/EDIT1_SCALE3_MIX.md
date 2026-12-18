# Posture edits with identity: from scale 3 statistics to part correspondence (18/12/2026)

Follow-up to [RESEARCH_LOG_2026-12-17.md](RESEARCH_LOG_2026-12-17.md): scale 3 (4×4) is where pose and identity trade
off. This page records experiments 4–11 on that trade-off and the method that came out of them, **edit2**
([scripts/edit2_corr.sh](../scripts/edit2_corr.sh)). Scale numbers are 1-based (scale 3 = 4×4, scale 4 = 6×6,
scale 5 = 8×8, scale 6 = 12×12); environment variables keep their own convention.

## Result in one paragraph

Copying scales 1–3 (edit1, `ref_copy`) keeps the object but cannot change its posture: in a VAR the 4×4 layout *is*
the pose, and later scales only add detail to it. Freeing scale 3 gives the posture but a generic object. Putting the
source back **at the same position** (bit reassembly) or **as one set of statistics** (AdaIN) fights the target
wherever a part moved or changed view: a collaged or faceless head. What works is to take the source from the
**matching part**. A first pass gives the new pose; DINOv2 matches each of its object patches to a source patch
(head → head, legs → legs); a second pass biases each bit towards the bit of the matched source token, at scales 3
and 5–6, leaving scale 4 (where the head's view forms) to the target. On the four posture cases this keeps the new
pose (0.81 against 0.29 for edit1) while bringing back the coat colour (dino 0.60 against 0.50 without it).

## Recipe (edit2)

| Scale | What happens |
|---|---|
| 1–2 | copied from the source (as edit1) |
| 3 | free for the target inside the loose canvas (`SCALE3_KEEP_SOURCE=0 AREDIT_START_SCALE=3`), no reassembly (`AREDIT_REASSEMBLY=0`) |
| pass 1 | the setting above, alone: new pose |
| pass 2, scales 3 and 5–6 | same, plus `logit += λ·w·onehot(bit of the matched source token)` on pass 1's object tokens; λ = 8; w = match confidence, 0 at cosine 0.55, 1 at 0.75 |
| pass 2, scale 4 | no bias; soft retain as usual |

```bash
OUT_DIR=outputs/edit2_pose INDICES=0,19,17,40 bash scripts/edit2_corr.sh     # -> outputs/edit2_pose/pass2
```

Switches (all in [edit_cpam.sh](../scripts/edit_cpam.sh)): `CORR_FROM` (pass 1 run dir), `CORR_LAMBDA` (0 = off),
`CORR_SCALES` (1-based bands, default `3-6`; edit2 uses `3,5-6`), `CORR_SIM_LO` / `CORR_SIM_HI`. Code:
`corr_token_map` and the "C" step before sampling in `cpam_edit` ([cpam_editor.py](../infinity/models/cpam_editor.py)),
`first_pass_correspondence` in [run_cpam_edit.py](../tools/run_cpam_edit.py), DINOv2 helpers in
[corr_utils.py](../infinity/models/corr_utils.py). Self-test without weights: [tools/test_corr.py](../tools/test_corr.py).
Check the matches of a finished run before trusting a new case:
`python -I tools/check_correspondence.py <pass1 run> --out <dir>`.

**Local edits** (yawning, eyes closed) do not need the layout to move: use edit1
([edit1_aredit.sh](../scripts/edit1_aredit.sh)), which keeps the most identity (cat_3 yawning: pose 0.98, dino 0.76).

## Metrics

[tools/score_edits.py](../tools/score_edits.py) now also reports **`pose`**: BLIP-VQA P(yes) for "Is this
\<target\>?" on the edited image (`pose_src` on the source). CLIP gain and two CLIP-based pose scores could not tell a
sitting dog from a standing one (0.02 standing vs 0.9+ sitting for BLIP). `pose` does not see a faceless or collaged
head: read it with the images. Numbers below are means over the four cases whose posture any setting changes:
dog2 and dog_01 sitting, cat_3 yawning, new_cat_3 sleeping (`INDICES=0,19,17,40`, plus 57 teddy and 37 giraffe in the
runs, which no setting moved).

## Experiments

| exp | Question | Finding |
|---|---|---|
| 4 | Free scale 3 + source statistics: O1 bit-fraction matching at scale 3, O2 hidden-state AdaIN at scale 4, on `SCALE3_KEEP_SOURCE=0` | O1 flips ~20% of bits, identity does not move. O2 +0.05 dino. But the base itself did not change the posture: `SCALE3_KEEP_SOURCE=0` still reassembles scale 3 |
| 5 | Which constraint blocks the pose? ([exp5_pose_baseline.sh](../scripts/exp5_pose_baseline.sh)) | Fully free scale 3 (`AREDIT_START_SCALE=3`) makes the dogs sit, at a dino cost (0.54). Freeing scale 4 too adds nothing; freeing scale 2 replaces the object (dino 0.29) |
| 6 | O2 on the free scale 3 | AdaIN brings colour back (white horse) but pulls the pose back (dog_01) |
| 7 | Reassembly only inside T ∧ M₀; O2 on top | The gate cleans moved parts (dog_01's head) and keeps overlapping ones; O2 on top still breaks dog_01 |
| 8 | O2 only at scales 5–6 | Weaker correction, dog_01 still loses its face |
| 9 | O2 fitted only on T ∧ M₀ | Worse: few tokens at 6×6 make the fit noisy and the body stands up again |
| 10 | Two-pass correspondence bias, λ 1–8 ([exp10_corr_bias.sh](../scripts/exp10_corr_bias.sh)) | λ = 8: colour back on the right parts (cat_3 cream, dog2 saddle); dog_01's head faceless again; new_cat_3 a duplicated face at λ 3 / scales 3–10 |
| 11 | Free scale 4 ([exp11_s4free.sh](../scripts/exp11_s4free.sh)) | No bias at scale 4 keeps dog_01's face (`corr_l8_s4free` = edit2). Removing retain at scale 4 too gives the best pose (0.96) but, with the bias, a faceless head again |
| 12 | Scale 3 strength λ₃ 8–64 ([exp12_s3_lambda.sh](../scripts/exp12_s3_lambda.sh)) | λ₃ raises identity (0.60 → 0.71 at 32, cat_3 cream) but agreement with the matched bits goes 0.77 → 0.98 and the dogs stand again (pose 0.52); from 16 dog_01's head is the source profile on a frontal body |
| 13 | Scale 3 bias gated per token by the target's own p of the matched bits ([exp13_s3_token_gate.sh](../scripts/exp13_s3_token_gate.sh), `CORR_S3_GATE=token`) | No gain over λ₃ = 8 (best `tk32_65`: pose 0.83, dino 0.59). Gated tokens keep the pose and dog_01's face, but the dropped tokens are also where the identity colour is (dog2 loses its saddle). Per bit p is ~0 or ~1 (temperature 0.5), so a per-bit gate only pushes bits the target already agrees with |

| Run | Setting | pose | dino_id |
|---|---|---|---|
| `ref_copy` | edit1 | 0.29 | **0.82** |
| `noreasm` | scale 3 free, no reassembly (pass 1) | 0.90 | 0.50 |
| `s4full` | + no retain at scale 4 | **0.96** | 0.46 |
| `noreasm_O2s46` | + AdaIN at scales 4–6 (best of exp6–9) | 0.78 | 0.59 |
| `corr_l8` | + correspondence bias λ 8, scales 3–6 | 0.80 | 0.61 |
| **`corr_l8_s4free`** | **edit2**: bias at scales 3, 5–6 | 0.81 | 0.60 |
| `s3l32` | edit2 with λ₃ 32 | 0.52 | 0.71 |
| `tk32_65` | edit2 with λ₃ 32 on tokens with mean p ≥ 0.65 (ramp to 0.80) | 0.83 | 0.59 |

Outputs: `outputs/exp5_pose_baseline` … `outputs/exp13_s3_token_gate` (`scores.csv`, montages). `/workspace` is not a
volume: copy them off the instance.

### Why the source has to come through the match

| Source put back as | Where it lands | Result |
|---|---|---|
| bits at the same position (reassembly) | the new head lies over old sky and back | collage head |
| one affine over the object (AdaIN) | profile, cream-muzzle statistics on a frontal head | face replaced by fur |
| AdaIN on the overlap only | 3–6 tokens at 6×6 | noisy fit, pose pulled back |
| matched source bits, scale 4 included | profile head bits while the target settles a frontal head | faceless head |
| matched source bits, scale 4 left to the target | coat and parts, not the view | pose and face kept, colour back |

The pattern: whichever stream comes later must agree with what the earlier scales committed. A hard source signal at
the scale where the target settles the view overrides it; no source signal there (or only soft retain) lets the
later bias agree with it.

## Removed

The switches tried here that did not help were removed after exp11 so the editor keeps only what edit2 uses:
`SCALE3_MIX` (O1 stats, O2 feat, both) with `SCALE3_OBJ_MODE`, `SCALE3_STATS_ALPHA`, `SCALE3_FEAT_*` including
`SCALE3_FEAT_REGION`; `AREDIT_GATE`; their self-test and the exp4/6–9 scripts. O1/O2 as of exp4 are in commit
`bcca036`. Rebuilding the removed code is not needed to read the tables above.

The DINOv2 helpers come from `2e77a3a` (16/12), which was reverted four minutes after it was added and never run on
the GPU; it injected matched source K/V from scale 7 on. It is listed as "rejected" in the 17/12 log and
EDIT1_TWEAKS.md, but it was never evaluated. edit2 uses only its matching, not its injection.

## Open

- **View changes.** The matched source head is a profile; edit2 keeps the target's frontal face but not the source's
  face shape (no Shiba face, German Shepherd ears floppy).
- **Duplicated parts.** Nearest-neighbour matching is many-to-one (≈30% mutual); new_cat_3 shows an extra ear.
  Balanced (Sinkhorn) matching is the next candidate (a bias only where the target is uncertain was tried in exp13: at scale 3 the target is almost never uncertain per bit).
- **Vacated region.** Old-object leftovers in M₀ \ T (dog2's old snout, dog_01's sand patch) are untouched by
  everything here.
- **Two passes.** Pass 2 assumes its layout stays close to pass 1's; not measured. A failed pass 1 is inherited.
- **Scale 3 cannot split layout from appearance.** The tokens where the target disagrees with the matched source
  carry both the new layout and the lost colour (exp12, exp13), so any scale 3 constraint trades one for the other.
- **Evidence.** Four posture cases, one seed; dino moves ±0.05 between near-identical runs. More posture cases and
  2–3 seeds are needed before tuning λ or the scales further.
