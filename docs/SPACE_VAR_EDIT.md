# SPACE-VAR (simple unified version) on Infinity / PIE-Bench

Training-free, inversion-free VAR image editing on Infinity-2B/8B. The same
pipeline is used for every PIE-Bench case. `retain_object` is **not** used by the
editing rule; the dataset flag is kept only for filtering/reporting.

## Inputs

- Source image `I_s`, source prompt `c_s`, target prompt `c_t` (brackets stripped)
- Given PIE-Bench edit mask `M` (`1 = edit`, `0 = preserve`)

## Fixed 1-based scale schedule

| Scales | Phase | What happens |
|---|---|---|
| `1–7` | Edit | Target-prompt CFG + prompt-contrast editability + mask gate |
| `8–13` | Refine | Target-prompt CFG sampling + residual gate |

No scale is copied from the source. All scales use the mask-gated residual gate
so the source residual is written outside the real mask.

## Unified edit rule (scales 1–7)

Four rows are run at each edit scale:

| Row | Prompt | Visual prefix |
|---|---|---|
| `E` | target prompt | current edited prefix |
| `U` | null prompt | current edited prefix |
| `C` | source prompt | current edited prefix |
| `S` | source prompt | teacher-forced source prefix (source K/V for CGMA) |

For each token bit at scale `k`:

```text
Q_t   = P(bit=1 | target prompt row E)
Q_s   = P(bit=1 | source prompt row C, same visual prefix)
Q_cfg = P(bit=1 | CFG(target row E, null row U))

e     = |Q_t - Q_s|                      # prompt contrast, in [0, 1]
A     = 0.80 if source_bit=1 else 0.20   # source-bit anchor
gate  = min(1, e / 0.05)                 # contrast gate (0 disables)
M_eff = 1 for scales 1–2 (1x1, 2x2 cannot spatially resolve the mask)
       = area-pooled mask M_k for scales 3–7

w      = clamp(M_eff * 0.5 * gate, 0, 1)
Q_edit = A + w * (Q_cfg - A)
```

- If target and source prompts agree on a bit (`e ≈ 0`), gate=0 → `Q_edit = A`
  (source anchor stays).
- If they disagree (`e` large) and the bit is inside the mask, gate=1 → `Q_edit`
  moves halfway from source anchor `A` toward target CFG probability `Q_cfg`.
- No retain branch, no confidence margin.
- CPAM/MasaCtrl source attention (CGMA) is applied as one unified rule:
  `Gamma_k(i) = lambda * (1 - M_eff(i) * d_{k-1}(i))` at scales >= 3 and late blocks,
  where `d = mean_bits |Q_cfg - A|` from the previous scale. Target-row E self-attention
  is mixed: `(1-Gamma)*Attn(q_E;K_E,V_E) + Gamma*Attn(q_E;K_S,V_S)`.
- Default soft edit state: `b_soft = 2*Q_edit - 1` → continuous BSQ code.
  With `USE_SOFT_EDIT=0`, hard decision `Q_edit > 0.5` is used.

## Residual gate (all scales)

At the final VAE latent grid with mask gate `G`:

```text
c_out_k = c_src_k + G * (up(c_edit_k) - up(c_src_k))
```

Outside the mask, `G=0`, so the accumulated residual is exactly the source. Inside
the mask the edit is written. Final latent = sum of all gated residuals → VAE decode.

## Refine phase (scales 8–13)

Target-prompt CFG sampling with `CFG=4`, `TAU=0.5`, `TOP_K=900`, `TOP_P=0.97`,
followed by the same residual gate.

## Retain-object labels

The 700 PIE-Bench retain labels remain in `data/PIE_Bench/retain_object.json`,
`retain_object.csv`, and `index.csv`. They are **not used** by the editor in this
unified version; they are used for the optional `RET=true/false` filter and for
labels on the contact sheet.

## Files

| File | Purpose |
|---|---|
| `infinity/models/space_var_editor.py` | simple unified editor (`SpaceVarConfig`, `space_var_edit`) |
| `tools/run_pie_space_var.py` | PIE-Bench runner + contact sheet |
| `scripts/pie_space_var.sh` | shell wrapper / env settings |
| `tools/test_pie_space_var.py` | CPU mock test |
| `docs/SPACE_VAR_RUNBOOK.md` | setup and run commands |

## Run

```bash
CASES=5 OUT_DIR=outputs/space_var_5 bash scripts/pie_space_var.sh
CASES=20 RET=true OUT_DIR=outputs/space_var_ret20 bash scripts/pie_space_var.sh
CASES=all OUT_DIR=outputs/space_var_all bash scripts/pie_space_var.sh
```

Options:

| Env | Default | Meaning |
|---|---|---|
| `CASES` | `all` | number of cases or `all` |
| `RET` | `all` | `all`, `true`, `false` (dataset filter only) |
| `OUT_DIR` | `outputs/pie_space_var` | output directory |
| `SOURCE_RHO` | `0.80` | source-bit anchor probability |
| `EDIT_STRENGTH` | `0.5` | blend strength toward target CFG |
| `CONTRAST_GATE` | `0.05` | per-bit prompt-contrast gate scale (`0` disables) |
| `USE_SOFT_EDIT` | `1` | continuous expected-bit edit state; `0` = hard threshold |
| `USE_RESIDUAL_GATE` | `1` | source residual outside mask |
| `GATE_DILATE/BLUR` | `0/0` | optional mask dilation / box blur |
| `USE_CGMA` | `1` | CPAM/MasaCtrl source attention (same for all cases) |
| `CGMA_LAMBDA` | `0.25` | source-attention mixing strength |
| `CGMA_START_SCALE` | `3` | first 1-based scale with CGMA |
| `CGMA_LAYER_START/END` | `14/-1` | 0-based block range |
| `CFG`, `TAU`, `TOP_K`, `TOP_P`, `SEED` | `4/0.5/900/0.97/0` (2B) | sampling |
| `SHEET_COLS` | `2` | columns in contact sheet (`0` disables) |
| `SHEET_CELL_WIDTH` | `900` | width of one compare cell |
| `SHEET_MAX_CASES` | `40` | max cases per contact-sheet image |

Outputs per case: `edited.png`, `compare.png`, `meta.json`; plus
`OUT_DIR/compare_sheet.png` (or split sheets for larger runs).
