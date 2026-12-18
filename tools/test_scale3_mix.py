"""
Self-test for scale3_mix (docs/EDIT1_SCALE3_MIX.md). No model weights needed; runs in seconds on CPU or GPU.

    python3 tools/test_scale3_mix.py

Checks:
  1. match_bit_fractions (option 1): fractions inside O3 hit the rounded goal, nothing outside O3 changes, flips are
     the least confident candidates, alpha=0 is a no-op
  2. scale3_object_tokens: 'area' picks |M_0| highest-CA tokens inside the canvas; 'otsu' stays inside the canvas
  3. source_stat_affine: 'adain' matches mean and std, 'mean' only the mean, the std ratio is clamped
  4. apply_feat_adain (option 2): E - U becomes A (E - U) on the object tokens, row S and other tokens untouched,
     rows='e' leaves U untouched, alpha=0 is a no-op
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from infinity.models.cpam_editor import (EditConfig, ROW_E, ROW_S, ROW_U,                 # noqa: E402
                                         _FEAT_MAX_RATIO, apply_feat_adain, match_bit_fractions,
                                         scale3_object_tokens, source_stat_affine)

torch.manual_seed(0)
ok = True


def check(name, cond):
    global ok
    print(f'[{"ok" if cond else "FAIL"}] {name}')
    ok &= bool(cond)


# 1. bit-fraction matching ------------------------------------------------------------------------------------------
L, d = 16, 32
bits = torch.randint(0, 2, (L, d))
obj = torch.zeros(L, dtype=torch.bool)
obj[[1, 2, 5, 6, 9, 10, 13]] = True
n = int(obj.sum())
target = torch.rand(d)
conf = torch.rand(L, d) * 0.5 + 0.5
new, flips = match_bit_fractions(bits, obj, target, conf, alpha=1.0)
goal = (target * n).round() / n
check('stats: fractions in O3 == rounded source fractions', torch.allclose(new[obj].float().mean(0), goal))
check('stats: tokens outside O3 unchanged', torch.equal(new[~obj], bits[~obj]))
check('stats: flip count == number of changed bits', flips == int((new != bits).sum()))
least = True
for c in range(d):
    changed = (new[obj, c] != bits[obj, c])
    if changed.any():
        moved_from = bits[obj, c][changed][0]                                   # all flips in a channel go one way
        cand = bits[obj, c] == moved_from
        least &= bool(conf[obj, c][changed].max() <= conf[obj, c][cand & ~changed].min()) if (cand & ~changed).any() \
            else True
check('stats: flipped bits are the least confident candidates', least)
same, f0 = match_bit_fractions(bits, obj, target, conf, alpha=0.0)
check('stats: alpha=0 is a no-op', torch.equal(same, bits) and f0 == 0)
half, _ = match_bit_fractions(bits, obj, target, conf, alpha=0.5)
goal_h = ((0.5 * target * n + 0.5 * bits[obj].sum(0).float()).round()) / n
check('stats: alpha=0.5 hits the halfway goal', torch.allclose(half[obj].float().mean(0), goal_h))
none, f1 = match_bit_fractions(bits, torch.zeros(L, dtype=torch.bool), target, conf)
check('stats: empty O3 is a no-op', torch.equal(none, bits) and f1 == 0)

# 2. O3 from CA ------------------------------------------------------------------------------------------------------
ca = torch.rand(L)
gate = torch.zeros(L, dtype=torch.bool)
gate[[0, 1, 2, 4, 5, 6, 8, 9, 10]] = True
o = scale3_object_tokens(ca, gate, n_src=4, mode='area')
top = gate.nonzero().flatten()[ca[gate].topk(4).indices]
check('O3 area: |O3| == |M_0| tokens, inside the canvas', int(o.sum()) == 4 and not (o & ~gate).any())
check('O3 area: the highest-CA canvas tokens', set(o.nonzero().flatten().tolist()) == set(top.tolist()))
ca2 = torch.zeros(L)
ca2[[1, 2, 5]] = 1.0
o2 = scale3_object_tokens(ca2, gate, n_src=4, mode='otsu')
check('O3 otsu: picks the bright tokens, inside the canvas',
      set(o2.nonzero().flatten().tolist()) == {1, 2, 5})
check('O3: empty canvas -> empty', not scale3_object_tokens(ca, torch.zeros(L, dtype=torch.bool), 4).any())

# 3. per-channel affine ---------------------------------------------------------------------------------------------
C = 64
x_ref = torch.randn(9, C) * 2 + 1
x_src = torch.randn(7, C) * 1.5 - 0.5
a, b = source_stat_affine(x_ref, x_src, 'adain')
y = x_ref * a + b
check('affine adain: mean matched', torch.allclose(y.mean(0), x_src.mean(0), atol=1e-4))
inside = ((x_src.std(0, unbiased=False) / x_ref.std(0, unbiased=False)) < _FEAT_MAX_RATIO) & \
         ((x_src.std(0, unbiased=False) / x_ref.std(0, unbiased=False)) > 1 / _FEAT_MAX_RATIO)
check('affine adain: std matched (unclamped channels)',
      torch.allclose(y.std(0, unbiased=False)[inside], x_src.std(0, unbiased=False)[inside], atol=1e-3))
am, bm = source_stat_affine(x_ref, x_src, 'mean')
ym = x_ref * am + bm
check('affine mean: mean matched, std unchanged', torch.allclose(ym.mean(0), x_src.mean(0), atol=1e-4)
      and torch.allclose(ym.std(0), x_ref.std(0), atol=1e-5))
flat_ref = torch.randn(9, C) * 1e-4
ac, _ = source_stat_affine(flat_ref, x_src, 'adain')
check('affine adain: ratio clamped', float(ac.max()) <= _FEAT_MAX_RATIO + 1e-6)

# 4. feature AdaIN on rows ------------------------------------------------------------------------------------------
Lf = 36
x = torch.randn(3, Lf, C)
obj_i = torch.tensor([7, 8, 13, 14, 20])
src_i = torch.tensor([0, 1, 6, 12])
feat = dict(obj=obj_i, src=src_i)
cfg = EditConfig(scale3_mix='feat', scale3_feat_mode='adain', scale3_feat_rows='eu', scale3_feat_alpha=1.0)
y = apply_feat_adain(x, feat, cfg)
a, b = source_stat_affine(x[ROW_U, obj_i], x[ROW_S, src_i], 'adain')
check('feat eu: E - U becomes A (E - U) on O',
      torch.allclose(y[ROW_E, obj_i] - y[ROW_U, obj_i], a * (x[ROW_E, obj_i] - x[ROW_U, obj_i]), atol=1e-4))
check('feat eu: row U stats on O == row S stats on M_0',
      torch.allclose(y[ROW_U, obj_i].mean(0), x[ROW_S, src_i].mean(0), atol=1e-4))
rest = torch.ones(Lf, dtype=torch.bool)
rest[obj_i] = False
check('feat: row S and non-object tokens untouched',
      torch.equal(y[ROW_S], x[ROW_S]) and torch.equal(y[:, rest], x[:, rest]))
check('feat: input tensor not modified in place', not torch.equal(y, x))
ye = apply_feat_adain(x, dict(obj=obj_i, src=src_i), EditConfig(scale3_mix='feat', scale3_feat_rows='e'))
check("feat rows='e': U untouched, E mapped", torch.equal(ye[ROW_U], x[ROW_U])
      and torch.allclose(ye[ROW_E, obj_i], x[ROW_E, obj_i] * a + b, atol=1e-4))
y0 = apply_feat_adain(x, dict(obj=obj_i, src=src_i), EditConfig(scale3_mix='feat', scale3_feat_alpha=0.0))
check('feat: alpha=0 is a no-op', torch.allclose(y0, x))
check('feat: shift logged', feat.get('calls') == 1 and feat.get('shift', 0) > 0)
check('feat: needs the source row', EditConfig(scale3_mix='feat').needs_source_row
      and not EditConfig(scale3_mix='stats').needs_source_row)

print('\nALL OK' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
