"""
CPU self-test of the coarse guide (infinity/models/edit4_guide.py). No model weights needed; seconds on CPU.

    python3 tools/test_edit4_guide.py

Checks:
  1. scale_weights and the command-line options of the runner and of the probe
  2. warp_box: equal boxes = identity; an object moves from its old box to the new one
  3. guide_region: keeps a part just outside the new object (ears), drops the old outline far from it
  4. guide_bits: the quantiser's own bits when the whole image is guided; layout [1, 1, h, w, d]
  5. a few fully guided scales bring the object to the guide and leave the rest untouched
  6. mix_guide and bit_disagreement on simple cases
It does not cover the guided loop inside baseline_edit, which needs the model.
"""
import math
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from infinity.models.edit4_guide import (Guide, bit_disagreement, guide_bits, guide_region, mix_guide,       # noqa: E402
                                         paste, scale_weights, warp_box)

torch.manual_seed(0)
ok = True


def check(name, cond):
    global ok
    print(f'[{"ok" if cond else "FAIL"}] {name}')
    ok = ok and bool(cond)


def to_codes(bits):
    """What lfq.indices_to_codes(bits, label_type='bit_label') returns: [1, 1, h, w, d] -> [1, d, 1, h, w]."""
    return ((bits.float() * 2 - 1) / math.sqrt(bits.shape[-1])).permute(0, 4, 1, 2, 3)


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


# 1
check('one weight per scale', scale_weights([(2, 4)], [0.5, 0.4, 0.3]) == {2: 0.5, 3: 0.4, 4: 0.3})
check('one weight for all scales', scale_weights([(2, 3), (5, 5)], [0.5]) == {2: 0.5, 3: 0.5, 5: 0.5})
check('wrong number of weights is refused', raises(lambda: scale_weights([(2, 5)], [0.5, 0.4])))
from probe_match import add_probe_args                                                                      # noqa: E402
from run_edit3_baseline import build_parser                                                                 # noqa: E402
base = ['--pn', '1M', '--model_path', 'x']
a = build_parser().parse_args(base + ['--guide', 'box', '--only_idx', '0,3'])
check('runner options', a.guide == 'box' and a.guide_scales == '3-6' and a.only_idx == '0,3')
check('probe options', add_probe_args(build_parser()).parse_args(base).self_match == 1)

# 2: rows 8-23, columns 4-11 -> rows 16-31, columns 16-31 (twice as wide)
x = torch.randn(1, 3, 32, 32)
box = (0.25, 0.125, 0.75, 0.375)
check('warp_box with equal boxes is the identity', torch.allclose(warp_box(x, box, box), x, atol=1e-4))
old = torch.zeros(32, 32)
old[8:24, 4:12] = 1
moved = warp_box(old[None, None], box, (0.5, 0.5, 1.0, 1.0), padding='zeros')[0, 0]
want = torch.zeros(32, 32)
want[16:32, 16:32] = 1
check('warp_box moves an object to the new box', torch.equal((moved > 0.5).float(), want))
check('paste', torch.equal(paste(x, 0 * x, want), x * want))

# 3: the new object is rows 32-63; an ear at rows 26-31 stays, the old back at rows 0-9 goes
new, obj = torch.zeros(64, 64), torch.zeros(64, 64)
new[32:64, 16:48] = 1
obj[26:64, 16:48] = 1
obj[0:10, 16:48] = 1
v = guide_region(obj, new, (64, 64), pad=0.4)
check('guide_region keeps the ear', float(v[26:64, 16:48].min()) == 1)
check('guide_region drops the old outline', float(v[0:10].max()) == 0)
check('guide_region stays inside the source object', float((v * (1 - obj)).max()) == 0)

# 4
d, g = 8, 16
latent = torch.randn(1, d, 1, g, g)
edit = torch.randn(1, d, 1, g, g)
full = Guide(latent, torch.ones(g, g), {2: 1.0})
b = guide_bits(full, edit, (1, 4, 4))
q = F.interpolate(latent - edit, size=(1, 4, 4), mode='area') > 0
check('guide_bits layout', tuple(b.shape) == (1, 1, 4, 4, d))
check("guide_bits are the quantiser's bits", torch.equal(b[0, 0].permute(2, 0, 1), q[0, :, 0].long()))

# 5: the guide is 3 code steps away on every channel; V = the left part, not aligned with the coarse cells
sign = torch.where(torch.randn(1, d, 1, 1, 1) > 0, 1.0, -1.0)
v = torch.zeros(g, g)
v[:, :7] = 1
guide = Guide((3 / math.sqrt(d) * sign).expand(1, d, 1, g, g).clone(), v, {2: 1.0, 3: 1.0, 4: 1.0})
E = torch.zeros(1, d, 1, g, g)
for si, k in ((2, 4), (3, 6), (4, 8)):
    code = F.interpolate(to_codes(guide_bits(guide, E, (1, k, k))), size=(1, g, g), mode='trilinear')
    E = E + mix_guide(torch.zeros_like(E), torch.zeros_like(E), code, guide, si)
check('guided scales reach the guide inside V', torch.allclose(E[..., :7], guide.latent[..., :7], atol=1e-4))
check('nothing changes outside V', float(E[..., 7:].abs().max()) == 0)

# 6
p, s, t = (torch.full((1, d, 1, g, g), c) for c in (1.0, 2.0, 4.0))
m = mix_guide(p, s, t, Guide(latent, v, {2: 0.25}), 2)
check('mix_guide inside V', torch.allclose(m[..., :7], torch.tensor(2.5)))
check('mix_guide outside V', torch.allclose(m[..., 7:], torch.tensor(1.0)))
z = torch.zeros(1, 1, g, g, d).long()
y = z.clone()
y[:, :, :, 7:] = 1
check('bit_disagreement ignores cells outside V', bit_disagreement(z, y, guide) == 0)
check('bit_disagreement inside V', abs(bit_disagreement(z, 1 - z, guide) - 1) < 1e-6)

print('all ok' if ok else 'FAILED')
sys.exit(0 if ok else 1)
