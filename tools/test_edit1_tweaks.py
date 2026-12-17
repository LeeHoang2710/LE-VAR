"""
Self-test for the edit1 tweak flags (docs/EDIT1_TWEAKS.md). No model weights needed; runs in seconds on CPU or GPU.

    python3 tools/test_edit1_tweaks.py

Checks:
  1. _rotate_rope at identity rope rows == apply_rotary_emb (so retain_src_pos='bbox' with T = M_0 is a no-op)
  2. MaskPyramid 'bbox' indices: identity before T exists; source object keys land inside bbox(T) after
  3. retain_src_exclude: SOS never hidden; the source key at the query's own position is hidden
  4. _soft_source_attn: no bias == old path; hiding every source key but SOS == attention to own keys + SOS
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from infinity.models.basic import apply_rotary_emb                                      # noqa: E402
from infinity.models.cpam_editor import (EditConfig, MaskPyramid, _rotate_rope,          # noqa: E402
                                         _soft_source_attn, EDIT_ROWS, ROW_S)

torch.manual_seed(0)
SCHED = [(1, 1, 1), (1, 2, 2), (1, 4, 4), (1, 6, 6), (1, 8, 8)]
N_ALL = sum(h * w for _, h, w in SCHED)
H, C = 2, 8
ok = True


def check(name, cond):
    global ok
    print(f'[{"ok" if cond else "FAIL"}] {name}')
    ok &= bool(cond)


# 1. rotation equivalence -------------------------------------------------------------------------------------------
ang = torch.rand(N_ALL, C // 2) * 6.28
rope = torch.stack((ang.cos(), ang.sin()))[:, None, None, None]                         # [2, 1, 1, 1, N, c/2]
grid = {str(tuple(SCHED)): rope}
si = 3
start = sum(h * w for _, h, w in SCHED[:si])
L = SCHED[si][1] * SCHED[si][2]
q = torch.randn(1, H, L, C)
k = torch.randn(1, H, L, C)
_, k_ref = apply_rotary_emb(q, k, SCHED, grid, 1, 2, si)
k_mine = _rotate_rope(k, rope[:, 0, 0, 0][:, start:start + L])
check('rotate_rope == apply_rotary_emb at identity rows', torch.allclose(k_ref, k_mine, atol=1e-5))

# 2. bbox indices ---------------------------------------------------------------------------------------------------
Hp = Wp = 64
m0 = torch.zeros(Hp, Wp)
m0[8:32, 8:32] = 1                                                                      # source object, top-left
mt = torch.zeros(Hp, Wp)
mt[32:60, 32:60] = 1                                                                    # target box, bottom-right
cfg = EditConfig(retain_object=True, retain_src_pos='bbox', retain_src_min_scale=0)
mp = MaskPyramid(m0, SCHED, SCHED, cfg)
for s in range(3):
    mp.prepare(s)
n_cached = sum(h * w for _, h, w in SCHED[:3])
check('bbox: identity rows before T exists', torch.equal(mp.src_rope_idx, torch.arange(n_cached)))
mp.obj = mt
mp.base = torch.maximum(m0, mt)
mp.prepare(3)
idx = mp.src_rope_idx
pos = mp.tok_pos
obj_keys = mp.key_obj.nonzero().flatten()
obj_keys = obj_keys[obj_keys > 0]                                                       # skip SOS
mapped = pos[idx[obj_keys]]
inside = ((mapped[:, 0] >= 0.5 - 0.13) & (mapped[:, 1] >= 0.5 - 0.13)).float().mean().item()
check(f'bbox: source object keys mapped into bbox(T) ({inside:.0%})', inside > 0.95)
check('bbox: SOS row unchanged', idx[0].item() == 0)

# 3. exclusion ------------------------------------------------------------------------------------------------------
cfg = EditConfig(retain_object=True, retain_src_exclude=0.2, retain_src_min_scale=0)
mp = MaskPyramid(m0, SCHED, SCHED, cfg)
for s in range(5):
    mp.prepare(s)
ex = mp.src_exclude
check('exclude: shape [n_q, n_src_obj]', ex.shape == (mp.q_fg_idx.numel(), int(mp.key_obj.sum())))
check('exclude: SOS never hidden', not ex[:, 0].any())
# the source key at the same position and scale as each query is hidden
n_cached = sum(h * w for _, h, w in SCHED)
start4 = sum(h * w for _, h, w in SCHED[:4])
key_ids = mp.key_obj.nonzero().flatten()
same = [(key_ids == start4 + qi).nonzero() for qi in mp.q_fg_idx.tolist()]
hits = [bool(ex[j, s[0, 0]]) for j, s in enumerate(same) if s.numel()]
check('exclude: same-position source key hidden', len(hits) > 0 and all(hits))

# 4. attention ------------------------------------------------------------------------------------------------------
Nk = 20
qa = torch.randn(3, H, 6, C)
ka = torch.randn(3, H, Nk, C)
va = torch.randn(3, H, Nk, C)
q_idx = torch.tensor([0, 2, 5])
key_mask = torch.zeros(Nk, dtype=torch.bool)
key_mask[[0, 3, 4, 7]] = True
r0 = _soft_source_attn(qa, ka, va, q_idx, key_mask, 0.3)
qs = qa[EDIT_ROWS][:, :, q_idx]
ks = torch.cat((ka[EDIT_ROWS], ka[ROW_S:ROW_S + 1][:, :, key_mask].expand(2, -1, -1, -1)), 2)
vs = torch.cat((va[EDIT_ROWS], va[ROW_S:ROW_S + 1][:, :, key_mask].expand(2, -1, -1, -1)), 2)
ref = torch.nn.functional.scaled_dot_product_attention(qs, ks, vs, scale=0.3)
check('soft attn, no bias == plain concatenation', torch.allclose(r0, ref, atol=1e-5))
ex = torch.ones(3, 4, dtype=torch.bool)
ex[:, 0] = False                                                                        # keep SOS only
r1 = _soft_source_attn(qa, ka, va, q_idx, key_mask, 0.3, src_exclude=ex)
keep = torch.cat((torch.ones(Nk, dtype=torch.bool), torch.tensor([True, False, False, False])))
ref1 = torch.nn.functional.scaled_dot_product_attention(qs, ks[:, :, keep], vs[:, :, keep], scale=0.3)
check('soft attn, exclusion == dropping the hidden keys', torch.allclose(r1, ref1, atol=1e-5))

print('\nALL OK' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
