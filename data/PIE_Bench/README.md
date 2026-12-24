# PIE-Bench dataset (original, 700 cases)

This folder contains the original **PIE-Bench** benchmark used by EditInfinity and
other image-editing papers, copied from the official PIE-Bench archive
(`PIE_bench_dataset.zip`) mirrored by CAICT AI Hub for `cure-lab/PIE-Bench`.

## Contents

```text
data/PIE_Bench/
  mapping_file.json                  # original annotations (source/target prompts, RLE masks)
  mapping_file_ti2i_benchmark.json   # TI2I benchmark annotations (55 cases)
  annotation_images/                 # 700 PIE-Bench images (+ ti2i_benchmark images)
    <editing_type_folder>/...
  masks/                             # decoded binary masks, 512x512 PNG, one per PIE-Bench case
    <case_id>.png
  index.csv                          # flat table of all 700 PIE-Bench cases
```

## PIE-Bench layout

| Type id | Category | Cases |
|---:|---|---:|
| 0 | Random | 140 |
| 1 | Change object | 80 |
| 2 | Add object | 80 |
| 3 | Delete object | 80 |
| 4 | Change content | 40 |
| 5 | Change pose | 40 |
| 6 | Change color | 40 |
| 7 | Change material | 40 |
| 8 | Change background | 80 |
| 9 | Change style | 80 |
| | **Total** | **700** |

All images are 512×512 RGB JPEG.

## Mask semantics

- `mapping_file.json['<id>']['mask']`: original human-annotated **RLE** list of
  `(start_index, run_length)` pairs over the 512×512 image, flattened in row-major
  order.
- Masks were manually annotated by 2 annotators + 1 auditor as the anticipated
  editing region.
- `1` = region to edit, `0` = region to preserve.
- `556` cases have a local edit mask; `144` cases have a full-image mask.
  Background-preservation metrics are normally averaged over the 556 local-mask
  cases; text-alignment metrics can use all 700.
- The PNGs in `masks/` are decoded directly from the RLE annotations (`1` = white =
  edit region). No border forcing is applied; apply any border/dilation you need in
  your loader.

Each entry of `mapping_file.json` has fields:

```text
image_path, original_prompt, editing_prompt, editing_instruction,
editing_type_id, blended_word, mask
```

`editing_prompt` marks changed words with square brackets, e.g.
`a cartoon dog [with tail down] [jumping] on the ground`. `index.csv` repeats the
fields in a flat table with a `mask_png` path for convenience.

## Source / attribution

- Original benchmark: PIE-Bench, introduced in *PnP Inversion: Boosting
  Diffusion-based Editing with 3 Lines of Code* (Ju et al., ICLR 2024),
  https://github.com/cure-lab/PnPInversion .
- Archive used here: `PIE_bench_dataset.zip` from the CAICT AI Hub mirror of the
  original PIE-Bench dataset (mirror metadata lists Apache License 2.0).
- Check the original PIE-Bench project/README for any usage terms before
  redistribution or publication.


## Retain-object labels (`retain_object.json`, `retain_object.csv`)

Each of the 700 cases is labeled with a boolean `retain_object` flag using the
CPAM/IMBA convention:

- `true`: the target keeps the source object/subject identity; the edit may change
  pose/action, expression, state, color, material, shape, size, or a local content
  attribute of the same object.
- `false`: the edit replaces an object with a different identity, adds a new
  object, deletes an object, or performs a background / scene / lighting / weather /
  global style transformation.

`index.csv` also contains the `retain_object` and `retain_reason` columns.
Re-generate with `python3 tools/label_pie_retain_object.py`.


## Semantic group splits (`groups.json`, `groups.csv`)

The 700 cases are grouped into related edit types by `tools/group_pie_cases.py`.

Fine groups (7):

| Group | Cases | PIE types |
|---|---:|---|
| `object_existence` | 240 | change_object (1), add_object (2), delete_object (3) |
| `pose_action` | 40 | change_pose (5) |
| `attribute_appearance` | 80 | change_color (6), change_material (7) |
| `local_content` | 40 | change_content (4) |
| `background_scene` | 80 | change_background (8) |
| `global_style` | 80 | change_style (9) |
| `random_mixed` | 140 | random (0) |

Macro groups (7; structural_edit split into its 4 PIE categories):

| Group | Cases | PIE types |
|---|---:|---|
| `change_object` | 80 | change_object (1) |
| `add_object` | 80 | add_object (2) |
| `delete_object` | 80 | delete_object (3) |
| `pose_edit` | 40 | change_pose (5) |
| `attribute_edit` | 120 | change_content + change_color + change_material |
| `global_edit` | 160 | change_background + change_style |
| `random_mixed` | 140 | random |
