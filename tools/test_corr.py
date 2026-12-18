"""
Self-test for the two-pass correspondence bias (docs/EDIT1_SCALE3_MIX.md). No model weights; seconds on CPU or GPU.

    python3 tools/test_corr.py

Checks cpam_editor.corr_token_map on synthetic matches:
  1. identity matches -> every active token maps to itself, at 4x4 / 6x6 / 12x12;
  2. a match shifted by a quarter of the width -> tokens map one column to the left at 4x4;
  3. confidence weight: sim at the middle of [lo, hi] -> 0.5; below lo -> inactive;
  4. tokens outside the first pass's object (valid) are inactive;
  5. EditConfig defaults keep the bias off (corr_lambda = 0).
"""
import os.path as osp
import sys

import torch

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..'))
from infinity.models.cpam_editor import EditConfig, corr_token_map  # noqa: E402

fails = 0


def check(name, ok):
    global fails
    print(('ok    ' if ok else 'FAIL  ') + name)
    fails += 0 if ok else 1


gh = gw = 32
yy, xx = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing='ij')
coords = torch.stack([(yy + .5) / gh, (xx + .5) / gw], -1)
valid = torch.zeros(gh, gw, dtype=torch.bool)
valid[8:24, 8:24] = True
full = torch.full((gh, gw), 0.75)

for h in (4, 6, 12):
    idx, w = corr_token_map(dict(coords=coords, sims=full, valid=valid), h, h, 0.55, 0.75)
    act = w > 0
    check(f'identity {h}x{h}: active tokens map to themselves',
          bool(act.any()) and bool((idx[act] == torch.arange(h * h)[act]).all()))

shift = coords.clone()
shift[..., 1] = (shift[..., 1] - 0.25).clamp(0, 1)
idx, w = corr_token_map(dict(coords=shift, sims=full, valid=valid), 4, 4, 0.55, 0.75)
check('shift 1/4 width: 4x4 object tokens map one column left',
      torch.equal(torch.where(w > 0, idx, -1).view(4, 4)[1:3, 1:3], torch.tensor([[4, 5], [8, 9]])))

_, w = corr_token_map(dict(coords=coords, sims=torch.full((gh, gw), 0.65), valid=valid), 6, 6, 0.55, 0.75)
check('weight at mid sim = 0.5', torch.allclose(w[w > 0], torch.tensor(0.5)))
_, w = corr_token_map(dict(coords=coords, sims=torch.full((gh, gw), 0.40), valid=valid), 6, 6, 0.55, 0.75)
check('sim below lo -> inactive', not bool((w > 0).any()))

_, w = corr_token_map(dict(coords=coords, sims=full, valid=valid), 4, 4, 0.55, 0.75)
check('outside the object -> inactive', not bool(w.view(4, 4)[0].any()) and not bool(w.view(4, 4)[:, 0].any()))

check('EditConfig: bias off by default', EditConfig().corr_lambda == 0.0)

print('ALL OK' if not fails else f'{fails} FAILED')
sys.exit(1 if fails else 0)
