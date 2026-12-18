# Research log 17/12/2026: scale 3 is the pose against identity trade-off (edit1, Infinity-2B)

> **For the next session.** Read this before touching the scale 3 or soft retain settings again.
> Method: [EDIT1_METHOD_DETAIL.md](EDIT1_METHOD_DETAIL.md). Switches and sweep:
> [EDIT1_TWEAKS.md](EDIT1_TWEAKS.md). Previous log: [RESEARCH_LOG_2026-12-15.md](RESEARCH_LOG_2026-12-15.md).
>
> ⚠️ **The outputs of these runs are lost.** They ran on the GPU server and `outputs/` was not downloaded before
> the instance was recycled (`/workspace` is not a volume). This log records what was seen on the images. There
> are **no saved scores** (`gain`, `dino_id`, `ghost`) for these runs. Re-run with the commands in §5 if numbers
> are needed.

Scale numbers are 1-based (scale 1 = 1×1, 2 = 2×2, **3 = 4×4**, 4 = 6×6, 5 = 8×8, 6 = 12×12, …, 13 = 64×64).
Environment variables keep their own convention, noted where it matters.

---

## 0. Summary

1. **Scale 3 (4×4) is the main trade-off between pose and identity.** Nothing else tested so far moves the
   balance as much.
   - **Scale 3 free** (target bits sampled inside the loose canvas): the pose changes as the prompt asks, but the
     object's **identity is lost** (it turns into a generic member of the class).
   - **Scale 3 copied from the source, then loosened** (source bits kept, a limited number of strong target flips
     allowed): identity is **kept**, but the pose **barely changes**.
2. **Soft retain at coarse scales makes little difference.** Turning soft retain off at scales 1–4 and starting
   it at scale 5 gives results close to the default (retain on scales 1–13). Identity and pose are already
   decided by the scale 3 bits by the time retain could matter, and retain cannot undo that.
3. So the lever for the trade-off is **how scale 3 is formed**, not the retain schedule. The next experiments
   should change scale 3 selectively in space, not by a global amount (§4).

---

## 1. Setting

- Runner: [scripts/edit1_aredit.sh](../scripts/edit1_aredit.sh) (the `edit1` defaults), default 5-case set:
  `retain_object=true`, foreground, 2 dog + 2 cat + 1 other, `VARIANTS=refine`.
- What happens at each scale in `edit1`:

| Scale (grid) | What happens |
|---|---|
| 1–2 (1×1, 2×2) | Copied from the source everywhere (`KEEP_SCALES=3`) |
| **3 (4×4)** | Inside the loose canvas: **this log's variable**. Outside: source |
| 4 (6×6) | Free pose inside the loose canvas, then AREdit reassembly inside T |
| 5–6 (8×8, 12×12) | AREdit reassembly inside T: keep a source bit when `drop ≤ τ` (`AREDIT_BIT_THRESH=0.2`) |
| 4–6 | Mask refinement updates T; frozen from scale 7 |
| retain band | Soft self-attention retain in layers 3–15 (`RETAIN_LAYER_BANDS=3-15`), on scales `RETAIN_SCALE_BANDS` (default `1-13`) |

Scale 3 switches in [cpam_editor.py](../infinity/models/cpam_editor.py) (search `scale3_source_mode`):

| Env variable | Default in `edit1` | Meaning |
|---|---|---|
| `LOOSE_FREE_LAST_KEEP` | `1` | Free the last kept coarse scale (scale 3) inside the loose canvas |
| `SCALE3_KEEP_SOURCE` | `1` | `0`: scale 3 uses the sampled target bits inside the canvas. `1`: keep the source bits, allow only strong flips |
| `SCALE3_FLIP_MAX_PROB` | `0.25` | A source bit may flip only if the target gives it probability ≤ this value |
| `SCALE3_CHANGE_BUDGET` | `0.25` | At most this fraction of gate tokens may change at scale 3 |

---

## 2. Observations

### 2.1 Scale 3 free: the pose follows the prompt, identity is lost

- Setting: `SCALE3_KEEP_SOURCE=0` (scale 3 sampled from the target inside the loose canvas, as in r20).
- The new pose shows up (sitting, lying, jumping as the prompt says).
- The object no longer looks like the source animal: coat pattern, colour layout and face shape are replaced by
  a generic one. This matches the r20 finding in the 15/12 log (dog → golden retriever, DINO around 0.3–0.4).

### 2.2 Scale 3 copied from the source, then loosened: identity is kept, the pose barely changes

- Setting: `SCALE3_KEEP_SOURCE=1`, the source bits kept at scale 3, loosened with the flip budget and flip
  threshold (`SCALE3_CHANGE_BUDGET`, `SCALE3_FLIP_MAX_PROB`).
- Identity is kept: the edited animal is recognisably the source one.
- The pose stays close to the source. The free pose at scale 4 (6×6) and the reassembly at scales 5–6 cannot
  move the layout that scale 3 fixed. They add local changes (head, legs) but not the change of posture the
  prompt asks for.
- Loosening within the ranges tried did not find a middle point that gives both. The pose only moves once enough
  scale 3 tokens flip, and by then the identity is going too.

### 2.3 Soft retain ablation: off at scales 1–4, on from scale 5

- Setting: `RETAIN_SCALE_BANDS=5-13` (soft retain off at scales 1–4), against the default `1-13`, with the same
  layer band `RETAIN_LAYER_BANDS=3-15`.
- **Not much changes.** Neither pose nor identity moves in a way that shows on the images.
- This was expected for scales 1–2, which are copied (E3 in [EDIT1_TWEAKS.md](EDIT1_TWEAKS.md)). It also holds
  for scales 3–4, where the pose is formed: retain at those scales is not what keeps or loses identity.

---

## 3. Interpretation

- At 4×4 the token map already holds the object's **coarse layout and its coarse appearance together**: where
  the body, head and legs sit, and the main colour blocks. In a VAR, every later scale only adds a residual on
  top of this map. So whatever scale 3 decides, the later scales refine.
- A pose change means changing the scale 3 layout, and with it the coarse appearance that carries identity. A
  global setting (all free, all copied, or a budget over the whole canvas) can only slide along one line between
  "new pose, new object" and "same object, same pose".
- Soft retain works on attention inside a scale. It cannot change which bits scale 3 already committed to. This is
  why moving the retain start from scale 1 to scale 5 makes little difference. It also fits the 15/12 finding
  that starting retain earlier on top of r20 (r22, r23) did not bring identity back.

---

## 4. Next steps (proposals, not run)

> **18/12 update:** chosen next step = free scale 3 + source statistics (AdaIN-style), two options, implemented in
> [EDIT1_SCALE3_MIX.md](EDIT1_SCALE3_MIX.md) / `scripts/exp4_scale3_mix.sh`. Note that `SCALE3_KEEP_SOURCE=0`
> ("free") still runs the AREdit reassembly at scale 3 (source bit kept where drop ≤ τ); a fully free scale 3 is
> `AREDIT_START_SCALE=3`.
>
> **18/12, later:** the statistics options did not help and were removed; the outcome is edit2, a two-pass
> part-correspondence bias ([EDIT1_SCALE3_MIX.md](EDIT1_SCALE3_MIX.md), `scripts/edit2_corr.sh`). The DINOv2
> correspondence `2e77a3a` listed below as rejected was reverted without ever being run; edit2 reuses its matching.

The trade-off is at scale 3, so the next tests should decide **which scale 3 tokens** change, not how many:

1. **Free where the pose moves, copy where it does not.** Let scale 3 sample the target only in cells where the
   object must move (the coarse target mask from the cross-attention at scale 2, minus its overlap with M₀), and
   keep the source bits on the overlap, where the body stays. The copied part carries identity, the free part
   carries the pose. Needs a coarse target estimate before scale 3, which per-token CA gives from scale 2
   (AUROC about 0.9, 15/12 log).
2. **Move the source scale 3 layout instead of freeing it.** Shift and scale the source 4×4 tokens by the
   bbox(M₀) → bbox(T) map (the same idea as `RETAIN_SRC_POS=bbox`, but applied to the bits), then let scale 4
   adjust the pose. Covers a translated or rescaled object, not a change of posture.
3. **Two passes.** Run scale 3 free to get the pose, then re-run scales 3–4 with the source bits forced on the
   tokens whose free and source versions agree on "object". Costs one more pass over scales 1–4, which are cheap.
4. Before any of these, re-run §5 to get numbers for the three findings above, so the new tests have a measured
   baseline.

Not to re-propose as they were (already rejected): source keys before RoPE (`RETAIN_SRC_ROPE=0`), the
`p_src ≥ 0.5 & p_tgt ≥ 0.5` agreement in reassembly (`f6ffe8f`), DINOv2 correspondence transfer (`2e77a3a`).

---

## 5. Re-running these results

From the repo root on the GPU server (set up with `scripts/setup.sh`). **Download `outputs/` before releasing
the instance.**

```bash
OUT=outputs/log_20261217

# 2.1 scale 3 free
SCALE3_KEEP_SOURCE=0 OUT_DIR=$OUT/s3_free bash scripts/edit1_aredit.sh

# 2.2 scale 3 copied, then loosened (budget 0 = pure copy; 0.25 = edit1 default)
SCALE3_KEEP_SOURCE=1 SCALE3_CHANGE_BUDGET=0    OUT_DIR=$OUT/s3_copy_b000 bash scripts/edit1_aredit.sh
SCALE3_KEEP_SOURCE=1 SCALE3_CHANGE_BUDGET=0.25 OUT_DIR=$OUT/s3_copy_b025 bash scripts/edit1_aredit.sh
SCALE3_KEEP_SOURCE=1 SCALE3_CHANGE_BUDGET=0.4  OUT_DIR=$OUT/s3_copy_b040 bash scripts/edit1_aredit.sh

# 2.3 soft retain from scale 5 only (default band is 1-13)
RETAIN_SCALE_BANDS=5-13 OUT_DIR=$OUT/retain_5_13 bash scripts/edit1_aredit.sh

# scores and side-by-side sheet
source scripts/env.sh
python3 -I tools/score_edits.py --out $OUT/scores.csv $OUT/*/ | tee $OUT/scores.txt
python3 -I tools/montage_runs.py --variant refine --out $OUT/montage.png $OUT/*/

# then, from the local machine
# rsync -avz <server>:/workspace/LE-VAR/outputs/log_20261217 outputs/
```

The scale 3 budget runs are also part E4 of `scripts/exp3_tweaks.sh` (`PART=base,E4`). What to check in the
numbers: `gain` (edit strength) should go up and `dino_id` (identity) down from copied to free. The
retain 5–13 run should stay within noise of `base` on both.
