# CPAM/C2F + MLN on Infinity (VAR) for PIE-Bench inputs

Goal: given source image `I_src`, given edit mask `M` (PIE-Bench RLE, 1 = edit),
source prompt `T_src` (optional but available in PIE-Bench) and target prompt
`T_tgt`, edit the masked region with a training-free coarse-to-fine VAR method.

## Division of labour

Use our working CPAM coarse-to-fine port (`METHOD=c2f`) as the backbone and add
MLN's source-prompt logit guidance as a per-bit layer on top. Do **not** use MLN's
CA-diff mask discovery as the main mask source: PIE-Bench already gives a
human-annotated edit mask.

| Component | From | Role |
|---|---|---|
| Target prompt on every token + CFG (`P`) | CPAM/C2F | Drives new pose/content at all scales |
| Background residual blend (`B`) | CPAM/C2F | Exact source preservation outside the mask at every scale |
| Given PIE mask `M` | PIE-Bench | Edit region; use directly, do not invert |
| Bounded growth / refinement (`R`) | CPAM/C2F + MLN drop/CA cues | Optional refinement within dilation of `M`; freeze at fine scales |
| Soft retain to source object K/V (`S`) | CPAM/C2F | Identity preservation for object edits (on/off by edit type) |
| Source prompt row `T_src` teacher-forced on source bits | MLN / PIE-Bench | Source distribution `p_src(r_src)` for drop / TV |
| Per-bit editability `g` / `E` | MLN + AREdit-style drop | Inside mask: high drop = free, low drop = source anchor |
| Logit nudging | MLN | Soft source anchor instead of extra hard gates |
| Source-prompt negative CFG / TV weight | MLN (optional) | Stronger target alignment / prompt-disagreement gating |

## Algorithm

For each editable scale `k` (1-based, Infinity 13 scales):

1. **Masks**: `M_k` is the PIE edit mask area-pooled/interpolated to scale `k`
   (keep `M_0` fixed; optional bounded growth only if refinement is enabled).
   `M_fine` at the finest VAE grid drives the CPAM background blend.
2. **Prompt rows**:
   - `E`: target prompt `T_tgt`, edited prefix (`z_tgt`); CFG with null `U`.
   - `S`: source prompt `T_src` teacher-forced on source bits, giving
     `p_src(r_src)`; if no source prompt, use null prompt.
3. **Per-bit drop/editability** inside `M_k`:
   ```text
   p_tgt = softmax(z_tgt)[r_src]
   d     = relu(p_src - p_tgt)
   g     = clip((d - p_lo) / (p_hi - p_lo), 0, 1)  # soft percentile norm per scale
   E     = M_k * g
   ```
   Without a source prompt, replace `d` by target confidence
   `u = 1 - p_tgt` (rank-normalized).
4. **MLN logit nudge** (after target CFG logits `z`):
   ```text
   delta = one_hot(r_src) - softmax(z)
   c     = w * [ beta * (1 - E) + alpha_k * E ]
   z'    = z + c * delta
   ```
   - Inside mask with high drop (`E≈1`): weak `alpha_k` -> free target edit.
   - Inside mask with low drop (`E≈0`): strong anchor -> preserve detail/identity.
   - Outside mask the CPAM blend already copies source exactly, so MLN nudging is
     mainly relevant inside the mask and for coarse-scale consistency.
   - `w = (1 - TV)^gamma` optionally, where TV is source/target prompt prediction
     disagreement; start with `w = 1`.
5. **CPAM background blend** at the finest grid:
   ```text
   u_edit = up(bits_sampled), u_src = up(source_bits)
   u'     = M_fine * u_edit + (1 - M_fine) * u_src
   ```
   Feed the blended running sum to the next scale. The next scale sees target
   content inside `M` and exact source outside `M`.
6. **Soft retain (`S`)**: for object edits at fine scales (scales 8-13, blocks
   >=14), object queries attend to own K/V + source object K/V.
7. Decode the final running sum as usual.

## Scale schedule (1-based)

| Scales | Role | CPAM | MLN add-on |
|---:|---|---|---|
| 1-4 (1x1..6x6) | Global layout / pose | Target prompt all tokens; background blend | Weak `alpha_k` inside mask, optional source-prompt negative CFG / TV; lets pose change while coarse context stays anchored |
| 5-7 (8x8..16x16) | Shape / content | Optional bounded mask growth | Drop map gates which bits are editable; mask freezes around scale 8 |
| 8-13 (20x20..64x64) | Detail / identity | Soft retain; exact source outside mask | Source anchor on low-drop bits inside mask; protect appearance without blocking edit |

## Per-type settings for PIE-Bench

- **Change pose / content / color / material**: C2F core; soft retain on (or
  strength sweep); MLN drop gate inside given mask; bounded refine optional.
- **Change object**: retain off or weak (same-region class change; retaining old
  object's K/V can fight the new class).
- **Add object / delete object**: retain off; CPAM blend works as inpainting inside
  mask; refine uses D cue only (no object-token CA cue for deletion).
- **Change background**: use PIE mask directly (background region = edit region);
  do not invert; retain off; refine off or D-only.
- **Style / full-image masks (144 cases)**: `M=1` everywhere means CPAM's blend
  discards source at all scales; not a CPAM/MLN local-edit case. Keep out of the
  first local-mask baseline/evaluation (PIE background metrics use the 556 local
  cases); handle separately later with full-inversion style preservation.
- **Random**: branch by mask coverage and changed words.

## Path example (case 514000000002)

Mask covers the path corridor (14.1% of image). `T_src` mentions `path`, `T_tgt`
mentions `curving path`; drop is high on path bits inside the mask, low on nearby
grass/flower bits, so MLN marks the path bits editable. CPAM blend keeps all trees
and flowers outside the mask exactly. Coarse scales can reshape the path inside
the masked corridor; fine scales add detail. The curve can only occupy the mask
plus the boundary/refinement band; a larger bend requires dilating the mask.

## Experiment order

1. PIE adapter + CPAM/C2F baseline on 5 local-mask cases (pose/path, color, object).
2. Add MLN drop gate inside mask (source prompt available in PIE).
3. Ablate source-prompt negative CFG and TV weight.
4. Run pose (40) + attribute categories; compare against EditInfinity references.
5. Only later address add/delete/background/style/full-mask cases.
