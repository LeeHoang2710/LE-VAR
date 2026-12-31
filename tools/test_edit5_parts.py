"""
CPU self-test of the part probe (infinity/models/edit5_parts.py, tools/probe_parts.py). No weights; seconds.

    python3 tools/test_edit5_parts.py

Checks:
  1. word_token_ids finds one- and two-token words and refuses a missing one
  2. PartProbe: a word lights up the tokens that match it, per row; other blocks and scales are ignored
  3. part_labels, part_centres, map_overlap, move_points on simple cases
  4. the drawing functions keep the image size
It does not cover the hook inside baseline_edit, which needs the model.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from infinity.models.edit3_baseline import _centres                                                 # noqa: E402
from infinity.models.edit5_parts import (PartProbe, map_overlap, move_points, part_centres, part_labels,    # noqa: E402
                                         word_token_ids)
from probe_parts import draw_heat, draw_parts, tile                                                 # noqa: E402

torch.manual_seed(0)
ok = True


def check(name, cond):
    global ok
    print(f'[{"ok" if cond else "FAIL"}] {name}')
    ok = ok and bool(cond)


# 1
VOCAB = dict(a=[5], dog=[6], head=[7], wings=[8, 9])


def toy_tokenizer(text, add_special_tokens=True):
    out = [t for w in text.split() for t in VOCAB.get(w, [3])]
    return SimpleNamespace(input_ids=out + [1] * add_special_tokens)


check('one-token word', word_token_ids(toy_tokenizer, 'a dog head wings', 'head') == [2])
check('two-token word', word_token_ids(toy_tokenizer, 'a dog head wings', 'wings') == [3, 4])
try:
    word_token_ids(toy_tokenizer, 'a dog', 'head')
    check('missing word raises', False)
except ValueError:
    check('missing word raises', True)

# 2: text token i has key e_i in both heads; an image token equal to it attends to it
D, H = 8, 2
kv = torch.cat((torch.eye(4), torch.eye(4)), 1)                                                    # [4, 8]
ca = SimpleNamespace(embed_dim=D, num_heads=H, head_dim=D // H, scale=6.0,
                     mat_q=SimpleNamespace(weight=torch.eye(D), bias=torch.zeros(D)),
                     mat_kv=SimpleNamespace(weight=torch.cat((torch.eye(D), torch.zeros(D, D)))))
blk = SimpleNamespace(ca=ca)
schedule = [(1, 2, 2), (1, 4, 4)]
top = (_centres(4, 4, 'cpu')[:, 0] < 0.5)                                                          # upper half
x = torch.zeros(3, 16, D)
x[0, top], x[0, ~top] = kv[1], kv[2]                                                              # edit: word 1 above
x[2, top], x[2, ~top] = kv[2], kv[1]                                                              # source: word 1 below
probe = PartProbe(kv, dict(head=[1], legs=[2]), [(0, 1), (2, 3)], (1, 1))
probe(1, 0, blk, x)
probe(1, 2, blk, x.flip(1))
probe(0, 0, blk, x[:, :4])                                                                         # scale not probed
probe(1, 9, blk, x)                                                                                # block not probed
check('only the probed rows, bands, words and scales are kept', len(probe.sum) == 2 * 2 * 2)
edit, source = (probe.maps(r, 0, schedule, (4, 4)) for r in ('edit', 'source'))
check('edit row: head above, legs below', bool((edit[0].flatten() > 0.5).eq(top).all())
      and bool((edit[1].flatten() > 0.5).eq(~top).all()))
check('source row is read separately', torch.allclose(source[0], edit[1], atol=1e-4))
check('block bands are kept apart', torch.allclose(probe.maps('edit', 1, schedule, (4, 4))[0], edit[1], atol=1e-4))

# 3
cells, pos = torch.arange(16), _centres(4, 4, 'cpu')
check('labels follow the winning word', torch.equal(part_labels(edit, cells), (~top).long()))
c = part_centres(edit, cells, pos, top=0.5)
check('part centres', torch.allclose(c, torch.tensor([[0.25, 0.5], [0.75, 0.5]]), atol=1e-4))
check('opposite maps: overlap -1', abs(map_overlap(edit, cells) + 1) < 1e-3)
check('same maps: overlap 1', abs(map_overlap(edit[:1].repeat(3, 1, 1), cells) - 1) < 1e-3)
check('move_points: equal boxes = identity', torch.allclose(move_points(c, (0, 0, 1, 1), (0, 0, 1, 1)), c))
check('move_points: corner to corner', torch.allclose(
    move_points(torch.tensor([[0.2, 0.4]]), (0.2, 0.4, 0.6, 0.8), (0.1, 0.0, 0.5, 1.0)), torch.tensor([[0.1, 0.0]])))

# 4
im = np.full((60, 40, 3), 128, np.uint8)
check('draw_heat', draw_heat(im, edit[0].numpy()).shape == im.shape)
lab = part_labels(edit, cells).numpy()
check('draw_parts', draw_parts(im, (4, 4), cells.numpy(), lab, c.numpy(), c.numpy()).shape == im.shape)
check('tile', tile(im, 'x').shape == (76, 40, 3))

print('all ok' if ok else 'FAILED')
sys.exit(0 if ok else 1)
