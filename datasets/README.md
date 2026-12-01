# IMBA benchmark subset

`final_dataset_IMBA/` is copied from the [official CPAM repository](https://github.com/vdkhoi20/CPAM/tree/fac0cc3f553bccea0470fa7f8a77cdb04d76fa5c/datasets/final_dataset_IMBA) at commit `fac0cc3f553bccea0470fa7f8a77cdb04d76fa5c`.

The release contains `data.json` (104 edit records), `images/` (46 files), and `masks/` (62 files). Records include `img_name`, `target_text`, `object`, `retain_object`, `object_prompt`, and optional `alter_mask`. The same source image can appear in multiple edit records.

The CPAM repository's GPLv3 license is reproduced in [CPAM-LICENSE](CPAM-LICENSE); the LE-VAR root license does not replace this upstream notice. CPAM describes IMBA as an extension of TEdBench. Check the original source and image rights before redistributing this benchmark elsewhere.

Reference: Vo et al., [*CPAM: Context-Preserving Adaptive Manipulation for Zero-Shot Real Image Editing*](https://arxiv.org/abs/2506.18438).
