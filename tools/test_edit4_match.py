"""
Self-test for the likelihood matching (docs/EDIT4_MATCH.md). No model weights needed; seconds on CPU.

    python3 tools/test_edit4_match.py

Checks:
  1. sinkhorn: the plan has uniform marginals
  2. pair_scores: when the predicted bits are those of a permuted source, both matches recover the permutation
  3. one attractive source token: the nearest match collapses onto it, the balanced match does not
  4. cell_index / scale_tokens: grid mapping, and the same bit layout as the sampled labels (8B patchify)
  5. likelihood_match end to end on two synthetic scales: a shifted object is matched back
  6. box_match with equal boxes is the identity; match_stats is perfect for a perfect match
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from infinity.models.edit4_match import (box_match, cell_index, centres, likelihood_match, match_stats,   # noqa: E402
                                         pair_scores, scale_tokens, sinkhorn, standardise)

torch.manual_seed(0)
ok = True


def check(name, cond):
    global ok
    print(f'[{"ok" if cond else "FAIL"}] {name}')
    ok = ok and bool(cond)


# 1
p = sinkhorn(torch.randn(30, 40), eps=0.5)
check('sinkhorn row marginals', torch.allclose(p.sum(1), torch.full((30,), 1 / 30), atol=1e-5))
check('sinkhorn column marginals', torch.allclose(p.sum(0), torch.full((40,), 1 / 40), atol=1e-3))

# 2
n, d = 60, 32
src, edit, perm = torch.randn(n, d), 0.3 * torch.randn(n, d), torch.randperm(n)
z = 3 * torch.where(src[perm] - edit > 0, 1.0, -1.0) + torch.randn(n, d)
s = pair_scores(z, edit, src)
check('nearest match recovers a permutation', (s.argmax(1) == perm).float().mean() > 0.95)
check('balanced match recovers a permutation', (sinkhorn(standardise(s)).argmax(1) == perm).float().mean() > 0.95)

# 3
s = 0.2 * torch.randn(n, n)
s[torch.arange(n), perm] += 2.0
s[:, 0] += 4.0
check('nearest match collapses onto an attractive token', s.argmax(1).unique().numel() < 5)
check('balanced match does not', (sinkhorn(standardise(s)).argmax(1) == perm).float().mean() > 0.95)

# 4
pos = centres(8, 8)
check('cell_index is the identity on its own grid', torch.equal(cell_index(pos, 8, 8), torch.arange(64)))
check('cell_index to a coarser grid', int(cell_index(pos, 4, 4)[9]) == 0 and int(cell_index(pos, 4, 4)[63]) == 15)
tok = torch.randn(1, 6, 5, 4 * 3)                                      # [1, h, w, 4d] as sampled
lat = F.pixel_shuffle(tok.permute(0, 3, 1, 2), 2).unsqueeze(2)         # [1, d, 1, 2h, 2w]
check('scale_tokens has the layout of the sampled bits', torch.equal(scale_tokens(lat, (6, 5), True), tok[0].flatten(0, 1)))

# 5: the object (left half) moves 8 of 16 cells to the right
g = 16
F_src = F.interpolate(torch.randn(1, d, g, g), scale_factor=4, mode='nearest').unsqueeze(2)
moved = torch.roll(F_src, 32, dims=-1)
grid_x = centres(g, g)[:, 1]
s_cells, t_cells = (grid_x < 0.5).nonzero()[:, 0], (grid_x > 0.5).nonzero()[:, 0]
recs = []
for si, k in ((6, 16), (7, 32)):
    E = 0.2 * torch.randn_like(F_src)
    want = scale_tokens(moved, (k, k), False) - scale_tokens(E, (k, k), False)
    recs.append(dict(si=si, hw=(k, k), z_tgt=2 * torch.where(want > 0, 1.0, -1.0), z_null=torch.zeros_like(want),
                     cfg=4.0, sum=E))
out = likelihood_match(recs, F_src, t_cells, s_cells, (g, g), patchify=False)
truth = torch.arange(len(t_cells))                                     # both halves are listed in the same order
check('likelihood_match (nearest) follows the moved object', (out['nearest'] == truth).float().mean() > 0.95)
check('likelihood_match (balanced) follows the moved object', (out['balanced'] == truth).float().mean() > 0.95)

# 6
P = centres(g, g)
check('box_match with equal boxes is the identity',
      torch.equal(box_match(P[s_cells], P[s_cells], (0, 0, 1, 0.5), (0, 0, 1, 0.5)), truth))
st = match_stats(out['balanced'], P[s_cells], t_cells, (g, g), ref=truth)
check('match_stats of a perfect match', st['used'] > 0.95 and abs(st['jump'] - 1) < 1e-3 and st['hit'] > 0.95)

print('all ok' if ok else 'FAILED')
sys.exit(0 if ok else 1)
