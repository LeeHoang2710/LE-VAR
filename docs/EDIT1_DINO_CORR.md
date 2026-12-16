# edit1 v2: pose-first + DINOv2 correspondence identity + old-pose cleanup

Goal: retain-object=true / foreground edits where the pose changes significantly, while preserving the
source object's identity (e.g. same German shepherd, not a generic golden-retriever head on a shepherd body)
and removing the old-pose ghost.

## Why the previous version failed

`scripts/edit1_aredit.sh` kept source bits / source keys **at fixed token coordinates** (`AREDIT_REASSEMBLY`,
pooled soft retain with RoPE). When the pose is non-rigid:

- new head coordinates contain source background / old body, so the prompt generates a generic head there;
- old head/body source bits stay at old coordinates -> phantom + hybrid breed/body.

Threshold changes only trade pose freedom against identity; the failure is coordinate-indexed identity.

## What the new version does

Implemented in `infinity/models/corr_utils.py` + `infinity/models/cpam_editor.py`, run through
`scripts/edit1_corr.sh` (`tools/run_cpam_edit.py` / `scripts/edit_cpam.sh` accept the new options).

1. **Pose-first coarse scales (s0-s5)**
   - `KEEP_SCALES=3` (s0-s2 source prefix), `LOOSE_REGION=bound` through s3; mask updated only s3-s5
     (one-based scales 4-6), frozen from zero-based `s6` (`REFINE_END_SCALE=6`).
   - `AREDIT_MASK=0`, `AREDIT_REASSEMBLY=0`: no source bit anchoring inside the target mask `T`.
   - Background blend keeps the source exactly outside the edit mask `M`.

2. **DINOv2 dense-correspondence identity from s6 onward** (`CORR_RETAIN=1`)
   - At the end of zero-based `s5` (12x12, `CORR_ANCHOR_SCALE=5`) the partial edit is decoded with the VAE.
   - Frozen `facebook/dinov2-base` (already downloaded by `scripts/setup.sh`; no training) extracts dense
     patch features (448px longest side -> up to 32x32 patches, normalized):
     `F_src` from the source image, `F_tgt` from the partial edited image.
   - Source candidate patches are those inside `M_0` (`CORR_SRC_MASK_THRESH=0.25`).
   - For every target DINO patch, top-k source patches (`CORR_TOPK=4`) are selected by cosine similarity
     `F_tgt @ F_src^T`; stored as normalized source coordinates `*_corr.npz`.
   - At scales `s6..s12`, token-grid cells of `T` are mapped through that correspondence to source token
     indices on the source scale grid (`CORR_SRC_SCALE=-1`: same scale).
   - In each block `>= 14` (`CORR_START_LAYER_FRAC=0.45`), target queries (rows E/U, tokens in `T`) perform a
     content-only attention over the matched top-k **pre-RoPE source K/V** from the source row cache, and
     the weighted source V is added to the attention output with strength `CORR_ALPHA=1.0`.
   - `CORR_DISABLE_RETAIN=1`: the old pooled/RoPE soft retain is disabled while correspondence is active,
     so source identity is not pulled back to old coordinates.

3. **Old-pose cleanup** (`VACATE_CLEANUP=1`)
   - Vacated mask `M_0 \ T` (old silhouette not covered by the new target mask) must become background.
   - At rebuild and after every residual update (s4 onward), latent cells in `M_0 \ T` are replaced by
     background latent propagated from clean source-background cells outside `M_0` (3x3 normalized
     propagation, `VACATE_FILL_ITERS=64`, `VACATE_FILL_THRESH=0.25`), from the source running sum.
   - This removes s0-s2 old-object residuals and later-scale ghost residuals in the vacated region.
   - Optional extra routing: `VACATE_BG_KV=1 VACATE_MODE=soft VACATE_THRESH=0.1` makes vacated queries also
     attend to source-background K/V; `PROMPT_MASK=1` routes the target prompt only to `T`.

## Run (GPU server, from repo root)

```bash
# 5 retain_object=true foreground cases: 2 dog + 2 cat + 1 other
VARIANTS=refine OUT_DIR=outputs/edit1_corr_5cases bash scripts/edit1_corr.sh

# one image
NAMES=dog2_standing VARIANTS=refine OUT_DIR=outputs/edit1_corr_dog bash scripts/edit1_corr.sh

# all 42 retain=true foreground records (same filters, no limit)
LIMIT=-1 VARIANTS=refine OUT_DIR=outputs/edit1_corr_all bash scripts/edit1_corr.sh

# trajectory sheets for the run
python tools/render_trajectory.py --out_dir outputs/edit1_corr_5cases --variants refine
```

Outputs per record: `<variant>_edited.png`, `<variant>_mask_pred.png`, `<variant>_mask_obj.png` if present,
`<variant>_grid.png`, `<variant>_maps.png`, `<variant>_corr.npz` (DINO match coordinates/sims).
`results.jsonl` also stores `corr_stats` (grid, candidates, mean/min similarity) and `vacate_stats`.

## Tuning knobs

| env | default | meaning |
| --- | --- | --- |
| `CORR_ANCHOR_SCALE` | 5 | scale after which DINO correspondence is computed (s5=12x12) |
| `CORR_START_SCALE` | 6 | first scale injecting matched source K/V (s6=16x16) |
| `CORR_START_LAYER_FRAC` | 0.45 | first block (0.45*32=14) |
| `CORR_TOPK` | 4 | matched source tokens per target token |
| `CORR_ALPHA` | 1.0 | injection strength |
| `CORR_SIM_TEMP` | 1.0 | softmax temperature over matched source keys |
| `CORR_DINO_LOGIT` | 0.0 | adds DINO similarity to injection logits |
| `CORR_SRC_SCALE` | -1 | source K/V scale (-1 = current scale) |
| `CORR_DISABLE_RETAIN` | 1 | turn off old pooled/RoPE retain |
| `VACATE_CLEANUP` | 1 | fill `M_0 \ T` from surrounding source background latent |
| `VACATE_FILL_ITERS` | 64 | propagation steps |
| `VACATE_BG_KV` | 0 | optional source-background attention for vacated queries |

If identity is too weak: raise `CORR_ALPHA` (1.5-2), lower `CORR_START_SCALE` (5) or anchor earlier (4),
or try `CORR_DINO_LOGIT=0.5`. If pose is suppressed or artifacts appear: lower `CORR_ALPHA` to 0.5,
raise `CORR_START_SCALE=7`, or lower `CORR_TOPK=2`. If old-pose ghost remains: enable `VACATE_BG_KV=1`
or `PROMPT_MASK=1`; check `vacate_stats` has nonzero fill cells.

## Verification status

- Local: `py_compile` passed; unit tests for DINO matching top-k coordinates, token-grid mapping, latent
  fill propagation, and top-k K/V gather/einsum shapes passed on CPU.
- DINO model load/extraction and full Infinity generation were not run locally (no GPU/weights/transformers);
  run the 5-case command on the server to validate.
