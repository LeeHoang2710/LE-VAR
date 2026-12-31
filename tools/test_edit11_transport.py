"""CPU self-test of the smooth map (infinity/models/edit11_transport.py); no weights needed.
    python3 tools/test_edit11_transport.py"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from infinity.models.edit4_match import centres                                                    # noqa: E402
from infinity.models.edit11_transport import latent_target, match, warp_image                                    # noqa: E402

torch.manual_seed(0)
ok = True


def check(name, cond):
    global ok
    print(f'[{"ok" if cond else "FAIL"}] {name}')
    ok = ok and bool(cond)


g = (32, 32)
p = centres(*g)
src = ((p[:, 0] - .5).abs() < .25) & ((p[:, 1] - .5).abs() < .25)
cells = src.nonzero(as_tuple=True)[0]
box = (.25, .25, .75, .75)
low = F.interpolate(torch.randn(1, 64, 8, 8), size=g, mode='bicubic')[0].flatten(1).T
f_src = F.normalize(low, dim=-1)

pos, sim, cyc = match(f_src, f_src, cells, cells, g, box, box)
check('an object matched to itself stays in place', float((pos - p[cells]).norm(dim=-1).max()) < 1 / 32)

# the new object is the source bent sideways: the row y moves by 0.12 * sin(...), which no box map can describe
bend = 0.12 * torch.sin((p[:, 0] - .25) * 2 * torch.pi)
want = torch.stack((p[:, 0], p[:, 1] - bend), -1)
f_new = F.grid_sample(low.T.view(1, 64, *g), (want.view(1, *g, 2).flip(-1) * 2 - 1), align_corners=False)
f_new = F.normalize(f_new[0].flatten(1).T, dim=-1)
t = (((want - .5).abs() < .25).all(-1)).nonzero(as_tuple=True)[0]
new_box = tuple(float(v) for v in torch.cat((p[t].min(0).values - 1 / 64, p[t].max(0).values + 1 / 64)))
pos, _, _ = match(f_new, f_src, t, cells, g, box, new_box)
err = (pos - want[t]).norm(dim=-1).mean()
aff = (p[t] - torch.tensor(new_box[:2])) / (torch.tensor(new_box[2:]) - torch.tensor(new_box[:2])) * .5 + .25
err_box = (aff - want[t]).norm(dim=-1).mean()
check(f'a bent object is followed ({float(err):.3f}, box map {float(err_box):.3f})', err < 0.35 * err_box)

im = torch.rand(1, 3, 128, 128)
d = (warp_image(im, p, torch.arange(1024), g) - im).abs()
check('warp_image with the identity map', float(d.max()) < 1e-3)
# latent target, under the autocast of the runner
a, b = torch.randn(1, 8, 1, *g), torch.randn(1, 8, 1, *g)
b = b + 3
core = src.view(g).float()
with torch.autocast('cpu', dtype=torch.bfloat16):
    pos2, _, _ = match(f_new, f_src, t, cells, g, box, new_box)
    tone = latent_target(a, b, p[cells], cells, g, core, 2.0)
    full = latent_target(a, b, p[cells], cells, g, core, 2.0, torch.ones(g))
check('match is the same under autocast', torch.allclose(pos, pos2, atol=1e-5))
check('conf = 1 gives the source latent', torch.allclose(full, b, atol=1e-3))
m = core > 0
check('tone moves the mean to the source', abs(float((tone - b)[..., m].mean())) < 0.15)
hp = lambda x: x[..., m] - x[..., m].mean(-1, keepdim=True)
cos = lambda x, y: float(F.cosine_similarity(hp(x).flatten(), hp(y).flatten(), 0))
check(f'tone keeps the structure of the pose ({cos(tone, a):.2f} against {cos(tone, b):.2f})', cos(tone, a) > .9)
# the head: a mirrored, turned and moved part is found again
from infinity.models.edit11_transport import fit_part, part_region, part_target                    # noqa: E402
g2 = (64, 64)
x = centres(*g2) * 64
fs2 = F.normalize(F.interpolate(torch.randn(1, 64, 20, 20), size=g2, mode='bicubic')[0].flatten(1).T, dim=-1)
th = torch.tensor(-.6)
R = 1.1 * torch.stack((torch.stack((th.cos(), th.sin())), torch.stack((-th.sin(), th.cos()))))
true = ((x * torch.tensor([1., -1.]) - torch.tensor([30., -44.])) @ R + torch.tensor([20., 18.])) / 64
fe2 = F.grid_sample(fs2.T.view(1, 64, *g2), true.view(1, *g2, 2).flip(-1) * 2 - 1, align_corners=False)
fe2 = F.normalize(fe2[0].flatten(1).T, dim=-1)
disc = lambda c, y, x0, r0: ((c - torch.tensor([y, x0])).norm(dim=-1) < r0).nonzero(as_tuple=True)[0]
box2 = lambda y0, y1, a0, a1: ((x[:, 0] > y0) & (x[:, 0] < y1) & (x[:, 1] > a0) & (x[:, 1] < a1)).nonzero(as_tuple=True)[0]
field, info = fit_part(fe2, fs2, disc(x, 30., 44., 6.), disc(x, 20., 18., 7.), box2(24, 60, 10, 50), box2(14, 50, 12, 52), g2)
err = (field - true)[disc(x, 30., 44., 9.)].norm(dim=-1).max() * 64
check(f'fit_part finds a mirrored head (largest error {float(err):.2f} cells, {info["mirror"]})', info['mirror'] and err < 1)
maps = torch.zeros(3, *g)
maps[0, 8:14, 8:14], maps[1, 12:24, 8:24], maps[2, 20:24, 8:24] = 1, .5, .5
reg = part_region(maps, cells, g).view(*g)
check('part_region finds the head and only it', bool(reg[9:12, 9:13].all()) and not bool(reg[16:].any()))
none = torch.zeros(32 * 32, dtype=torch.bool)
hd = none.clone()
hd[(torch.arange(9, 13)[:, None] * 32 + torch.arange(9, 13)[None]).flatten()] = True
lat, rg, zone, placed = part_target(a, b, 0 * a, src.view(1, 1, *g).float(), p, hd, hd, core, g)
z = zone > .99
check('part_target: the source inside the head, the rest untouched',
      bool(z.any()) and torch.allclose(lat[0, :, 0][:, z & (core > 0)], b[0, :, 0][:, z & (core > 0)], atol=1e-3)
      and torch.allclose(lat[0, :, 0][:, zone == 0], a[0, :, 0][:, zone == 0]))
# the cells around the placed head: the source's own surroundings where the new object is not, the body kept
tip = none.clone()
tip[(torch.arange(9, 13)[:, None] * 32 + torch.arange(9, 13)[None]).flatten()] = True
still = centres(*g)
only = tip.view(1, 1, *g).float()                                  # the source object is this 4x4 square, not moved
body = torch.zeros(*g)
body[13:, :] = 1
lat, _, zone, _ = part_target(a, b, 0 * a, only, still, tip, tip, body, g, rim=2)
same = lambda t, r: torch.allclose(lat[0, :, 0][(slice(None), *r)], t[0, :, 0][(slice(None), *r)], atol=1e-3)
check('part_target: the rim comes with the head, not over the body',
      same(b, (slice(7, 9), slice(9, 13))) and same(a, (slice(13, 15), slice(9, 13))))
from infinity.models.edit4_guide import veto_bits                                                 # noqa: E402
z = torch.tensor([[[[[-5., -1., 5., 1.]]]]])
gb, eb = torch.tensor([[[[[1, 1, 0, 1]]]]]), torch.tensor([[[[[0, 0, 1, 0]]]]])
check('veto keeps the own bit only where strongly opposed', veto_bits(gb, eb, z, 2.0).flatten().tolist() == [0, 1, 1, 1])
tr = torch.tensor([[1., 0.], [0., 0.]])
gb, eb, z = torch.ones(1, 1, 2, 2, 1).long(), torch.zeros(1, 1, 2, 2, 1).long(), torch.full((1, 1, 2, 2, 1), -9.)
check('no veto in trusted cells', veto_bits(gb, eb, z, 1.0, tr).flatten().tolist() == [1, 0, 0, 0])
print('all ok' if ok else 'FAILED')
sys.exit(0 if ok else 1)
