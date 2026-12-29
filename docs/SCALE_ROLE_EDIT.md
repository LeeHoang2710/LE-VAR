# Scale-role editing

Code: `infinity/models/scale_role_editor.py`. Runner: `tools/run_imba_scale_role.py`.
SPACE-VAR is unchanged; this is a separate editor.

**Inputs:** source image, edit mask `M`, source prompt, target prompt, `retain_object`, and the words
that name the edited object (IMBA `object_prompt`; if none match the target prompt, all its content
words). Target images from other tools are never read by the editor.

Three passes per scale: **T** (target prompt, edited image), **N** (empty prompt, edited image, for
guidance) and **S** (source prompt, source image). Scales are counted 1–13 (Infinity-2B).

## Step 1. Scene (scales 1–3)

Copy the source bits. They fix the size and place of the object. For colour edits use `source_scales=0`: colour is decided from scale 1.

## Step 2. Find the regions (scales 4–8, before each scale is written)

1. Take pass T's cross-attention to the object words (blocks 4–16, mean over heads).
2. Rescale it: 0 = median outside the canvas, 1 = 95th percentile inside. The canvas is `M` grown by
   15 % of the image width. Smooth over scales (0.4 old + 0.6 new).
3. `Object` = attention > 0.45, inside the canvas, connected to `M`.

| Region | Cells | Treatment |
|---|---|---|
| Object | attention outline | draw the target; read the source object |
| Uncovered | `M` without Object | draw background; read the source background from scale 6 |
| Background | the rest | return to the source |

The editable area is `M ∪ Object` with a 2 % rim. It is frozen after scale 8.

## Step 3. Write the bits

- **Editable, scales 4–7:** `Q = sigmoid(guided logits)`, `A = 0.8 / 0.2` for source bit 1 / 0,
  `g = min(1, max(0, P_S(r) − P_T(r)) / 0.05)`, `bits = A + g (Q − A)`. A source bit stays while the
  target prompt agrees with it. Object cells outside `M` use `g = 1`: they hold only background bits.
- **Editable, scales 8–13:** sample from `Q`.
- **Background, every scale:** `bits = sign(shrink(F_source − F_edited))`, the tokenizer's own residual
  coding. Any drift is repaired at the next scale.

## Step 4. Source look (from scale 4, inside self-attention)

`out = softmax([q·K_edited ; q·K_source + log w]) [V_edited ; V_source]`: edited cells and source cells
compete in one softmax, so the model chooses. Source cells come from all scales so far and keep their
position encoding. T and N read the same source cells.

- Scales 4–5: the whole editable area reads source cells inside `M`.
- From scale 6: Object cells read cells inside `M`; Uncovered cells read cells outside `M`.
- `w = look = 1`. `retain_object=false`: no source object.

## Step 5. Finish

`F = F_source + Area (F_edited − F_source)`, decode, then take pixels outside the area from the decoded
source. Background scores outside the area equal the decoder's limit by construction; do not report
them as a gain. Background edits (`object=background`) redraw exactly the mask and skip steps 2 and 4.

## What the trials showed

One image (IMBA 0, standing dog to sitting dog), one seed, judged by eye. Not a benchmark.

| Change | Result |
|---|---|
| Open canvas, area = whatever changed (first version) | redrawn grass counts as change; 58 % of the image stays editable |
| Area = mask ∪ attention outline | background kept |
| Source look without position encoding, fixed mix | noise |
| Joint attention, `look=1` | source fur, new pose |
| `look=3` | the source pose wins |
| `source_scales=2` | dog too large, head cut off by the area |
| `source_scales=3` | right size, head present |
| `source_scales=4` | pose does not change |

Current settings on four IMBA cases, one seed, by eye (0 with all 13 scales, the rest scales 1–8):

| Case | Good | Still wrong |
|---|---|---|
| 0 sitting dog | body fur, size, background | crouches instead of sitting; face of another breed |
| 9 bird spreading wings | background | wings stay closed; plumage colours change |
| 13 cat with a hat | hat added, body unchanged | area spreads over the face and redraws it |
| 40 sleeping cat | eyes closed, same cat | body redrawn although only the eyes need to change |

## Run

```bash
bash scripts/imba_scale_role.sh                                   # all of IMBA, GPU
IDS=0,9,40 SET="look=0" OUT_DIR=outputs/no_look bash scripts/imba_scale_role.sh
SET="source_scales=0" IDS=33,49 bash scripts/imba_scale_role.sh   # colour edits
OUT_DIR=outputs/imba_scale_role METHOD_NAME="Scale-role" bash scripts/eval_imba_aredit.sh
python3 tools/check_scale_role_area.py outputs/imba_scale_role DIR_WITH_REFERENCE_TARGETS
python3 tools/test_scale_role.py                                  # no weights needed
```

Each case folder has `edited`, `recon`, `mask`, `area`, `roles` (green = object, blue = uncovered
background), `compare`, `maps.npz` and `meta.json`.

Ablations to report: `grow=0`, `look=0`, `look_background=0`, `source_scales=0`.
