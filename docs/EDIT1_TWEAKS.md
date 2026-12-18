# edit1 tweaks: what changed and what to run (17/12/2026)

This note adds four switches and one metric on top of the current `edit1` method
([EDIT1_METHOD_DETAIL.md](EDIT1_METHOD_DETAIL.md)), and a sweep that tests them one at a time.
Every new switch defaults to the old behaviour, so a run with no new variables reproduces `edit1` as it is.

Scale numbers are 1-based (scale 1 = 1×1 … scale 13 = 64×64). Environment variables keep their own convention,
noted where it matters.

## Constraints

- **IMBA has no source prompt.** `data.json` only has `target_text` and `object_prompt`, so row S (the source
  stream, fed the real source bits) stays on the null prompt. Everything below works without a source prompt.
- **Already tried and rejected, not repeated here:**
  - soft retain with source keys taken before RoPE (`RETAIN_SRC_ROPE=0`): results were bad;
  - requiring `p_src ≥ 0.5` and `p_tgt ≥ 0.5` before keeping a source bit (`f6ffe8f`, reverted);
  - DINOv2-correspondence identity transfer (`2e77a3a`, reverted without being run; its matching is reused by edit2,
    [EDIT1_SCALE3_MIX.md](EDIT1_SCALE3_MIX.md)).

## The problems these tweaks target

1. **Ghost parts inside T** (extra ears, extra paws). The keep/edit test keeps a source bit when
   `drop = p_S − p_E ≤ 0.2`. Two things make `drop` too small on old-pose bits:
   - `p_S` comes from row S on the source image, and `p_E` from row E on the already-edited image. `drop`
     mixes the prompt's effect with how far the edit has drifted.
   - `p_E` is the raw target distribution, but sampling uses CFG (w = 4) and temperature 0.5. The raw value
     understates how strongly the target rejects a source bit.
2. **Identity and pose are tied** (report 14/12, §4). Retain blocks that allow the pose to change also lose
   identity, because with RoPE a query matches the source key at its own position and copies the old layout.
   Without RoPE, every source key looks like it sits at the query's position, and the object turns to mush.
3. **CFG cancels retain.** Retain writes both rows E and U, so CFG's `E − U` difference removes most of the
   identity signal.
4. **The vacated region M₀ \ T** (where the old pose was) is generated under the full target prompt, which
   paints object-like texture there. The existing switches for this were never tested on `edit1`.
5. **Cue C may still be flat.** The 14/12 report measured a spatial std of about 0.006. `edit1` uses per-token
   min–max maps, which should fix this, but it has not been checked.

## New switches

| Env variable | Values (default first) | What it does | Code |
|---|---|---|---|
| `AREDIT_RULE` | `src` \| `uncond` \| `cfg` | Which two distributions the keep/edit test compares (below) | `cpam_edit`, AREdit block |
| `RETAIN_SRC_POS` | `same` \| `bbox` | `bbox`: source keys are rotated at positions moved by the box map bbox(M₀) → bbox(T) | `MaskPyramid._prepare_src_positions`, `_rotate_rope` |
| `RETAIN_SRC_EXCLUDE` | `0` \| radius | A retain query ignores source keys within this distance of its own position (fraction of the image side) | `MaskPyramid._prepare_src_positions`, `_soft_source_attn` |
| `RETAIN_ROWS` | `eu` \| `e` | Retain on rows E and U, or on row E only | `edited_self_attention` |

### `AREDIT_RULE`: the keep/edit test

In every case a source bit is kept (inside T, scales 4–6) when `drop ≤ AREDIT_BIT_THRESH`; otherwise the
sampled target bit is used.

| Rule | drop | Idea |
|---|---|---|
| `src` (current) | `p_S(raw) − p_E(raw)` | AREdit-style; the two rows have different prefixes |
| `uncond` | `p_U(raw) − p_E(raw)` | Rows U and E share the **same edited prefix**, so `drop` measures the prompt's effect only. The null prompt plays the role of a pose-neutral source prompt. This is the signed, per-bit version of cue D |
| `cfg` | `p_S(raw) − p_cfg` | Compares the source against the CFG + temperature distribution that is actually sampled |

Notes:
- `drop` has a different typical size under each rule, so the threshold has to be swept per rule. `uncond`
  gives smaller drops; `cfg` gives larger ones.
- The scale 3 strong-flip test (`p_tgt ≤ SCALE3_FLIP_MAX_PROB`) uses the same `p_tgt` as the rule, so `cfg`
  also changes scale 3.

### `RETAIN_SRC_POS=bbox`: box-mapped source positions (keeps RoPE)

- The source key positions are moved by the affine map from the box of M₀ to the box of the current T, then
  snapped to the key's own scale grid. Each key is rotated with the RoPE of its new cell.
- The object's internal layout is kept, but the keys no longer pull queries back to the old location. This sits
  between full RoPE (copies by position) and no RoPE (mush).
- The rotations are the model's own RoPE values at grid cells, so they stay in distribution.
- Before T exists (scales 1–3) the map is the identity, which is the same as `same`.
- Requires `RETAIN_SRC_ROPE=1`; the editor raises an error otherwise.

### `RETAIN_SRC_EXCLUDE=r`: hide nearby source keys

- A retain query gets `−inf` on source keys whose position (box-mapped when `bbox` is on) is within `r` of its
  own position. It must then match source content from elsewhere. The SOS key is never hidden.
- For scale: one 64×64 token is 0.016 of the image side, and one 8×8 token is 0.125.
  - `r = 0.05` hides about 3 fine tokens around the query.
  - `r = 0.1` also hides the same-cell keys at 8×8 and finer.
- Cost: one extra bias of size [retain queries × (own + source keys)] per retain call, only when `r > 0`.

### `RETAIN_ROWS=e`: retain on row E only

- Row U stays the plain null stream. CFG's `U + w(E − U)` then amplifies the identity signal by w = 4 instead of
  cancelling it.
- Risk: too much identity, or artifacts. One run is enough to see which.

## New metric: ghost

[score_edits.py](../tools/score_edits.py) now also reports:

- `ghost`: mean CLIPSeg probability of the object's head noun (from `object_prompt`, for example "dog") on the
  edited image, inside the vacated region V = M₀ \ T (`mask_input.png` minus `refine_mask_obj.png`). Lower is
  better.
- `ghost_src`: the same on the source image (where V still shows the old object), as a reference.
- `ghost_rel`: `ghost / ghost_src`.
- `vac_area`: the area of V.

The ghost values are NaN when there is no T (variant `fixed`) or V is empty. CLIPSeg is downloaded by
`scripts/setup.sh`.

What `ghost` does not measure: ghost parts **inside** T (extra ears or legs overlapping the new pose). Those
still need to be judged on the montage.

## Tools

- [tools/test_edit1_tweaks.py](../tools/test_edit1_tweaks.py): self-test with no model weights. It checks that:
  - the new rotation equals Infinity's `apply_rotary_emb`;
  - box mapping is the identity before T exists and moves object keys into bbox(T) after;
  - exclusion never hides SOS and does hide the same-position key;
  - the attention helper is unchanged when no bias is given.

  `exp3_tweaks.sh` runs it first and stops if it fails.
- [tools/check_refine_cue.py](../tools/check_refine_cue.py): reads `refine_maps.npz` and prints, per refined
  scale, the spatial std of cue C and the mean of C inside M₀ minus outside (the same for D). No GPU needed.

## Experiments: `scripts/exp3_tweaks.sh`

One factor at a time against the `edit1` defaults, on the default 5-case set (2 dog, 2 cat, 1 other). There are
23 runs in all, 5 records each, with trajectories off.

| Part | Runs | Variables | What to look at |
|---|---|---|---|
| base | `base` | — | Reference for every part |
| E1 | `E1_bbox`, `E1_excl005`, `E1_excl010`, `E1_bbox_excl005` | `RETAIN_SRC_POS`, `RETAIN_SRC_EXCLUDE` | Does `dino_id` rise while `gain` holds? Mush (bbox too loose), or the old pose copied (exclusion too small)? |
| E2 | `E2_promptmask`, `E2_vacate_soft`, `E2_both` | `PROMPT_MASK=1 PROMPT_MASK_START=4`, `VACATE_BG_KV=1 VACATE_MODE=soft` | `ghost` and `ghost_rel` down; vacated area clean rather than blocky |
| E3 | `E3_band3_13`, `E3_band4_13` | `RETAIN_SCALE_BANDS` | Expected to make little difference; if it does, copied scales still matter through the cache |
| E4 | `E4_budget000`, `E4_budget015`, `E4_budget040` | `SCALE3_CHANGE_BUDGET` | The coarse pose against identity trade-off: `gain` and `dino_id` should move in opposite directions |
| E5 | `E5_src_t{0.1,0.3}`, `E5_uncond_t{0.05,0.1,0.2}`, `E5_cfg_t{0.2,0.3,0.4}` | `AREDIT_RULE`, `AREDIT_BIT_THRESH` | Fewer ghost parts inside T (montage) at similar `dino_id` |
| E6 | `E6_rows_e` | `RETAIN_ROWS=e` | `dino_id` up; watch for over-saturated or copied objects |
| E7 | `E7_alpha05` | `REFINE_ALPHA=0.5` | Run if `refine_cue.txt` shows a flat C; check whether T fits the new pose better |

PROMPT_MASK_START is zero-based: 4 means scale 5, so the full target prompt stays on while the pose forms in the
scale 4 loose phase.

### Run

```bash
# from the repo root on the GPU server (set up once with scripts/setup.sh)
bash scripts/exp3_tweaks.sh                          # everything, then scoring

# subsets
PART=base,E2,E3,E4,E7 bash scripts/exp3_tweaks.sh    # parts that only use flags that existed before
PART=base,E1,E5,E6 bash scripts/exp3_tweaks.sh       # parts that use the new switches
PART=E5 TAUS_UNCOND=0.02,0.05 bash scripts/exp3_tweaks.sh

# finalists on all 42 retain/foreground records
LIMIT=-1 SAMPLE_MIX= PART=base,E5 OUT_ROOT=outputs/exp3_full bash scripts/exp3_tweaks.sh

# re-score only (runs that are done are skipped)
PART=none bash scripts/exp3_tweaks.sh
```

A run whose `results.jsonl` exists is skipped, so an interrupted sweep can be restarted with the same command.
Set `SKIP_DONE=0` to redo runs.

### Outputs (`outputs/exp3_tweaks/`)

- `<run>/…`: the usual per-record folders (`refine_edited.png`, `refine_mask_obj.png`, `refine_maps.npz`, …)
- `runs.tsv`: run name → the variables it set
- `scores.csv`, `scores.txt`: `gain`, `dino_id`, `bg_out`, `ghost`, `ghost_rel`, `vac_area` per run and per image
- `refine_cue.txt`: cue C and D statistics per run and scale
- `montage.png`: source | edited for every run

### Reading the results

- Judge each part against `base`, never against other parts: they all change one thing.
- A useful tweak raises `dino_id` (identity) or lowers `ghost` without `gain` (edit strength) dropping much.
  `dino_id` alone also rises when nothing was edited.
- Five records are only a direction. Re-run the best one or two settings per part on all 42 records before
  combining them.
- Combine the winners only after that, starting with the two largest effects.

## Limits

- The four switches only affect records with `retain_object=true` (E1, E6) or the AREdit window, scales 3–6 (E5).
- `bbox` uses a single box-to-box map. It cannot follow a non-rigid pose change (a leg that moves while the body
  stays), only shift and scale of the whole object.
- `ghost` relies on CLIPSeg finding the head noun. For abstract nouns or very small objects it is noisy.
