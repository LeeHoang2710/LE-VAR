# How to interpret the two attention/retain experiments

This note explains what the two diagnostic experiments mean and how to turn them into concrete
choices for the edit1 pipeline. Two helper tools do the numeric interpretation:

- `tools/interpret_retain_sweep.py` — retain block-start sweep (source vs retain blocks L..31)
- `tools/interpret_layer_probe.py` — per-layer target-probe attention grid (32 layers at one scale)

Both tools work on either the **montage images** (when you only have the figure) or on real
**run directories / arrays** from the server.

---

## Experiment 1 — retain block-start sweep

### What the figure shows

Columns:

```text
source | retain blocks 0-31 | 4-31 | 7-31 | 10-31 | 14-31 | 20-31
```

Rows: target prompts (`sitting`, `jumping`, `breakdancing`, `laying down`, `yawning`), retain fixed
at **scale >= 6**. Each column changes only the **first block** where soft source retain is active.

### What it tells us

- `L0` (blocks 0–31): image stays almost identical to source (retain from block 0 suppresses pose edit).
- Moving the start block right (`0 → 4 → 7 → 10 → 14 → 20`) increases pose/edit freedom, while
  identity/colour similarity usually decreases.
- The transition is gradual around **block 7–14**. Starting too late (20) gives pose freedom but
  weaker identity/artifacts; starting too early (0–4) keeps source pose.

Example tool output on the experiment image (change = mean |edit − source| / 255, colour_sim =
RGB histogram cosine vs source):

| retain start block | change vs source (%) | colour similarity |
|---:|---:|---:|
| L0 | 3.17 | 0.9932 |
| L4 | 4.06 | 0.9873 |
| L7 | 5.06 | 0.9862 |
| L10 | 5.85 | 0.9853 |
| L14 | 6.18 | 0.9846 |
| L20 | 6.67 | 0.9819 |

Onset (25% of change range): block 4 · knee (60%): **block 10** · saturation (80%): block 14.
Tool recommendation: `RETAIN_START_LAYER_FRAC = 10 / 32 = 0.3125`.

### How to use it for edit1

- This sweep controls **`RETAIN_START_LAYER_FRAC`** (block / depth), not retain start scale:
  ```text
  edit1 default: RETAIN_START_LAYER_FRAC = 0.45  -> block 14 (blocks 14..31)
  earlier start: RETAIN_START_LAYER_FRAC = 0.3125 -> block 10
                 RETAIN_START_LAYER_FRAC = 0.22   -> block 7
  ```
- If pose is good but identity is weak, test an earlier start (block 10 or 7). If pose is
  suppressed, start later (block 14+).
- **Caveat**: `colour_sim` is only a cheap proxy on the montage; for run directories use
  `tools/score_edits.py` (`gain`, `dino_id`, `bg_out`) and inspect artifacts.
- Keep retain **scale** and retain **start block** separate: this experiment fixes scale ≥ 6.

### Run the interpretation tool

```bash
# from the montage figure (columns must match --col_labels)
python tools/interpret_retain_sweep.py \
  --image /path/to/retain_blocks_grid.png --rows 5 --cols 7 \
  --col_labels 0,4,7,10,14,20 \
  --row_labels sitting,jumping,breakdancing,laying_down,yawning \
  --out_dir outputs/interpret/retain_sweep

# from actual run directories (one per block start)
python tools/interpret_retain_sweep.py \
  --runs out/L0 out/L4 out/L7 out/L10 out/L14 out/L20 \
  --col_labels 0,4,7,10,14,20 \
  --out_dir outputs/interpret/retain_sweep
```

Outputs: `retain_sweep_summary.md`, `retain_sweep_metrics.json`, `retain_sweep_profile.png`.

---

## Experiment 2 — per-layer target-probe attention

### What the figure shows

32 layers (`Layer 00`..`Layer 31`) of a target-probe attention map at **scale 13 (64×64)**,
grayscale normalized to the 99.5th percentile. A clean layer should show one coherent object
silhouette on a dark background; noisy layers show speckle/texture all over.

Observed:

- **Layers ~03–13** cleanly localize the object (smooth, single silhouette).
- **Layers ~14–22** become noisy/diffuse/speckled (worst around 15–22).
- **Layer 26** recovers a fairly clean silhouette (isolated high score).
- **Layers 27–30** noisy; **layer 31** is an edge/halo-like map (object as dark region with bright
  outline); layer 00–02 are very blurry/early attention.

The unsupervised clarity score in `tools/interpret_layer_probe.py` combines Otsu separability,
largest connected component fraction, gradient/blur gate, foreground-spread gate and solidity.
On this figure it gives:

- primary contiguous reliable band: **layers 03–13**
- isolated high-score layers: **26, 31**
- target metric scores: clean layers 03–13 ≈ 0.63–0.79; noisy 14–22 mostly 0.0–0.59;
  27–30 ≈ 0.10–0.19.

### How to use it for edit1

Current defaults use fixed uniform ranges:

| Mechanism | Current config | Mapped blocks | Audit vs probe |
|---|---|---|---|
| Mask refinement cue `C` | `REFINE_LAYER_START_FRAC=0.25`, `REFINE_LAYER_END_FRAC=0.75`, all heads, scales 4–6 | 8–23 | Includes clean 8–13 (6 blocks) and noisy 14–23 (10 blocks = **62% noisy**) |
| Soft source retain | `RETAIN_START_LAYER_FRAC=0.45` | 14–31 | Includes only isolated high 26,31; **89% noisy** by this probe |

What to change/test:

1. **Mask refinement cue `C`**: average only reliable layers, e.g. primary band 03–13:
   ```bash
   REFINE_LAYER_START_FRAC=0.0938 REFINE_LAYER_END_FRAC=0.4375 \
   VARIANTS=refine OUT_DIR=outputs/edit1_masklayers bash scripts/edit1_aredit.sh
   ```
   or keep the current lower bound and end at the clean band:
   ```bash
   REFINE_LAYER_END_FRAC=0.4375 ...   # blocks 8..13
   ```
   Finer per-(block, head) selection is supported via `REFINE_CA_SELECT=<json>` produced by
   `tools/ca_probe.py`.
2. **Soft retain**: source K/V is injected in blocks 14–31 uniformly. If the probe profile holds
   for self-attention at the target scales, injecting in noisy blocks 14–25 / 27–30 likely dilutes
   identity; ideally restrict retain to a reliable band (e.g. 03–13 or 26 only). Current code only
   exposes a retain **start** (`RETAIN_START_LAYER_FRAC`, runs to the last block), so layer-band
   retain requires adding a retain start/end (or layer-list) option in `cpam_editor.py`.
3. **Caveats before applying**:
   - This probe figure is at **scale 13**, but mask `T` is collected at **scales 4–6**; run the
     probe at those scales to verify the clean band.
   - Target-probe attention is **cross-attention localisation**; retain is **self-attention**
     source-KV injection, so this figure is a strong hint for mask layers and only indirect
     evidence for retain layers. Use a self-attention probe for definitive retain layers.

### Run the interpretation tool

```bash
# from the layer-grid image
python tools/interpret_layer_probe.py \
  --image /path/to/target_probe_scalemap.png --rows 4 --cols 8 \
  --out_dir outputs/interpret/layer_probe

# from arrays [N,H,W], with optional object mask for AUROC per layer
python tools/interpret_layer_probe.py \
  --maps maps.npy --mask target_mask.png \
  --out_dir outputs/interpret/layer_probe
```

Outputs: `layer_probe_summary.md`, `layer_probe_metrics.json`, `layer_probe_profile.png`
(profile marks current mask/retain ranges and detected reliable bands).

---

## One-line mental model

- **Experiment 1 (retain blocks)** answers: *how deep should source-KV retain start?* Earlier = more
  identity, less pose; later = more pose, less identity.
- **Experiment 2 (layer probe)** answers: *which depth layers actually localize the object cleanly?*
  Those layers should be trusted for the mask cue and for source-KV injection; noisy layers should
  not be averaged/used uniformly.

---

## Running the two experiments in code (5 different objects)

Both experiments use the same default 5-object record set, one record per source image:

```text
dog2_standing (dog) · cat_3 (cat) · bird (bird) · giraffe (giraffe) · teddy_1 (teddy bear)
```

Selection is `NAMES=dog2_standing,cat_3,bird,giraffe,teddy_1 RETAIN_FILTER=true OBJECT_FILTER=foreground PER_IMAGE=1`
(one record per source image stem; `PER_IMAGE` is a new option in `tools/run_cpam_edit.py`).

New retain schedule options in the editor:

- `RETAIN_LAYER_BANDS`: inclusive block/layer bands, indices `0..31`, e.g. `3-13` or `3-13,23-26`;
  overrides `RETAIN_START_LAYER_FRAC`.
- `RETAIN_SCALE_BANDS`: inclusive **1-based** scale bands, e.g. `6-8` or `6-6,11-13`;
  runner converts to zero-based scales; overrides `RETAIN_START_SCALE`.

### Experiment 2 — per-layer attention maps (source image + target prompt)

The probe teacher-forces the **source image bit tokens** through Infinity while conditioning on the
**target prompt**, and records cross-attention from source visual tokens to target prompt object
tokens at all 32 layers for selected scales. It does not probe the edit stream or generated image.

```bash
# scales 4,5,6 (mask refinement) + 13 (final detail reference), default 5 objects
bash scripts/exp2_layer_probe.sh

# only mask scales, or only scale 13
PROBE_SCALES=4,5,6 bash scripts/exp2_layer_probe.sh
PROBE_SCALES=13 bash scripts/exp2_layer_probe.sh
```

Outputs per record/scale under `outputs/exp2_layer_probe/<idx>_<stem>/`:

- `layer_probe_s<scale>.png`: 4×8 grid of `Layer 00..31` target-probe attention maps
- `layer_probe_s<scale>.npz`: raw maps `[32, h, w]`
- `edited.png` (reference only), `meta.json`, `records.jsonl`

Then feed the grids to `tools/interpret_layer_probe.py`:

```bash
python tools/interpret_layer_probe.py \
  --image outputs/exp2_layer_probe/000_dog2_standing/layer_probe_s13.png \
  --rows 4 --cols 8 --out_dir outputs/interpret/layer_probe_s13_dog
```

### Experiment 1 — retain schedule sweep

**1B: layer-position schedules at retain scales 6–13 (1-based `RETAIN_SCALE_BANDS=6-13`)**

```bash
PART=1B bash scripts/exp1_retain_schedules.sh
```

Runs under `outputs/exp1_retain_schedules/1B/<schedule>/`:
`none`, `all_0_31`, `early_0_7`, `early_mid_8_15`, `mid_late_16_23`, `late_24_31`,
`clean_3_13`, `noisy_14_22`, `clean_iso_3_13_23_26`, `monotonic_14_31`.

**1C: scale-position schedules on the best layer band from 1B**

```bash
BEST_LAYER_BANDS=3-13 PART=1C bash scripts/exp1_retain_schedules.sh
```

(Replace `3-13` with the best layer schedule from 1B.)
Runs under `outputs/exp1_retain_schedules/1C/<schedule>/`:
`s5_6`, `s6_6`, `s6_8`, `s7_8`, `s9_10`, `s11_13`, `s6_13`.

Score each part:

```bash
source scripts/env.sh
python3 tools/score_edits.py --out outputs/exp1_retain_schedules/1B/scores.csv \
  outputs/exp1_retain_schedules/1B/*/
python3 tools/score_edits.py --out outputs/exp1_retain_schedules/1C/scores.csv \
  outputs/exp1_retain_schedules/1C/*/
```

Schedule-to-directory maps are written to `outputs/exp1_retain_schedules/<part>/schedules.tsv`.

### Estimating the Table-6 layer-range table from Experiment 2

`tools/estimate_layer_range_table.py` builds an estimated Table-6-style ablation
(`IoU / estimated PSNR / estimated LPIPS`) from the per-layer probe `.npz` files:

```bash
# 5 cases at scale 13 (default has Early/Middle/Late variants incl. 3-13, 4-13, 8-15, 3-15, 3-21, 22-31, all)
python tools/estimate_layer_range_table.py \
  --probe_dir outputs/exp2_layer_probe \
  --data_root data/CPAM/datasets/final_dataset_IMBA \
  --scales 13 \
  --out_dir outputs/exp2_layer_probe/layer_range_table

# multi-scale average over scales 4-6 and 13
python tools/estimate_layer_range_table.py \
  --probe_dir outputs/exp2_layer_probe --scales 4,5,6,13 \
  --out_dir outputs/exp2_layer_probe/layer_range_table_all
```

What each column means:
- **IoU (%)**: measured proxy — average per-layer normalized attention maps within the layer range,
  thresholded at the top `100 - 0.quantile` percent (`--quantile 80`, matching the paper's q=80),
  compared with the source object mask `M0` resized to that scale grid; averaged over available
  probe records.
- **Est. PSNR / Est. LPIPS**: linear calibration fitted to the published Table-6 reference points
  `(IoU, PSNR, LPIPS) = (41,28.6,0.151), (63,29.7,0.118), (52,29.2,0.134), (61,29.6,0.123)`.
  These are estimates, not measured image metrics; pass `--calibration your.csv` to use another
  reference, or measure real PSNR/LPIPS from generated layers separately.
- Outputs: `layer_range_table_estimate.md` and `layer_range_table_estimate.json`.
- Custom ranges can be passed explicitly, e.g.
  `--ranges "4-13:4-13,4-15:4-15,16-21:16-21,22-31:22-31"`.

### Current retain-band test default in `scripts/edit1_aredit.sh`

The edit1 runner now defaults to the clean Experiment-2 layer band with no scale >= 6 restriction:

```bash
RETAIN_LAYER_BANDS=3-15
RETAIN_SCALE_BANDS=1-13
```

To compare against the previous schedule (blocks 14-31, scales 6-13):

```bash
RETAIN_LAYER_BANDS=14-31 RETAIN_SCALE_BANDS=6-13 VARIANTS=refine OUT_DIR=outputs/edit1_5cases_retain_old bash scripts/edit1_aredit.sh
```

To keep the new layer band but restrict retain to scales 6-13 again:

```bash
RETAIN_LAYER_BANDS=3-15 RETAIN_SCALE_BANDS=6-13 VARIANTS=refine OUT_DIR=outputs/edit1_5cases_retain_3_15_s6 bash scripts/edit1_aredit.sh
```

### Merged scale 3–4 test version (current `scripts/edit1_aredit.sh` defaults)

Current experiment defaults unify scales 3 and 4 as a source-dominant coarse stage while target mask `T`
is derived from clean layers 3–15 cross-attention + AREdit token drop score:

```text
SCALE3_KEEP_SOURCE=1, SCALE3_CHANGE_BUDGET=1.0, SCALE3_FLIP_MAX_PROB=0.5
SCALE4_SOURCE_DOMINANT=1, SCALE4_CHANGE_BUDGET=1.0, SCALE4_FLIP_MAX_PROB=0.5
REFINE_BOUND=0.3   # wider bound so target mask T can follow large pose changes
REFINE_OBSERVE_START=2, REFINE_APPLY_START=2   # zero-based -> scale 3 forms first T
REFINE_END_SCALE=6                              # refine scales 3-6, frozen scale 7+
REFINE_LAYER_START_FRAC=0.0938, REFINE_LAYER_END_FRAC=0.5   # blocks 3-15
REFINE_AREDIT_WEIGHT=0.5                        # E = 0.5*E_CA/D + 0.5*ARedit token score
```

At scale 3 (`si=2`), refinement runs after blocks and before sampling, producing T3; source-dominant
AREdit reassembly is gated to T3 when available (else loose bound). At scale 4 (`si=3`), T4 is refined
and source-dominant reassembly uses T4. Scales 5–6 refine `T`; scales 7–13 only do prompt detail
generation with frozen mask `M = M0 ∪ T`.

Run:

```bash
VARIANTS=refine OUT_DIR=outputs/edit1_merged_s34 bash scripts/edit1_aredit.sh
# optional stable retain schedule:
RETAIN_LAYER_BANDS=3-15 RETAIN_SCALE_BANDS=6-13 VARIANTS=refine \
OUT_DIR=outputs/edit1_merged_s34_retain6_13 bash scripts/edit1_aredit.sh
```

### Source retain: scales 6–13 with all transformer blocks

Current `scripts/edit1_aredit.sh` default retain schedule:

```bash
RETAIN_LAYER_BANDS=0-31      # all 32 transformer blocks
RETAIN_SCALE_BANDS=6-13      # scales 6-13 (1-based)
RETAIN_SRC_MIN_SCALE=0       # source K/V keys from all source scales
```

Run:

```bash
VARIANTS=refine OUT_DIR=outputs/edit1_retain_allblocks_s6_13 \
  bash scripts/edit1_aredit.sh
```
