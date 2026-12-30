#!/usr/bin/env python3
"""CPU tests of the scale-role editor on a tiny random model (no weights)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tools')]
from test_pie_space_var import _install_stubs

_install_stubs()
from dataclasses import replace
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from infinity.models.basic import AdaLNBeforeHead, CrossAttnBlock
from infinity.models.scale_role_editor import (ScaleRoleConfig, _touching, find_object, match_flow,
                                               scale_role_edit)
from infinity.models.object_place import match_colour
from infinity.models.scale_role_pipeline import edit_image, edit_kind, recipe

C, T5, NB = 16, 8, 4
SCHED = [(1, s, s) for s in (1, 2, 4, 6, 8, 12, 16, 20, 24)]


class Ada(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(C, 6 * C)

    def forward(self, c):
        return self.lin(c).view(c.shape[0], 1, 6, -1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        blk = lambda: CrossAttnBlock(
            embed_dim=C, kv_dim=C, cross_attn_layer_scale=0.1, cond_dim=C, act=False, shared_aln=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), num_heads=2, mlp_ratio=4., drop=0., drop_path=0.,
            tau=1., cos_attn=False, swiglu=False, customized_flash_attn=False, fused_mlp=False,
            fused_norm_func=None, checkpointing_sa_only=False, use_flex_attn=False, batch_size=4,
            pad_to_multiplier=1, apply_rope2d=False, rope2d_normalized_by_hw=0)
        self.blocks = nn.ModuleList([blk(), blk()])
        self.unregistered_blocks, self.num_block_chunks = list(self.blocks), 1
        self.pos_start = nn.Parameter(torch.randn(1, 1, C))
        self.shared_ada_lin = Ada()
        self.cfg_uncond = nn.Parameter(torch.randn(64, T5), requires_grad=False)
        self.head_nm = AdaLNBeforeHead(C, C, False, partial(nn.LayerNorm, eps=1e-6))
        self.head, self.sos, self.cap = nn.Linear(C, 2 * NB), nn.Linear(T5, C), nn.Linear(T5, C)
        self.norm0_ve, self.word_embed = nn.Identity(), nn.Linear(NB, C)
        total = sum(h * w for _, h, w in SCHED)
        self.rope2d_freqs_grid = {str(tuple(SCHED)): torch.stack(
            [torch.ones(1, 1, 1, total, 4), torch.zeros(1, 1, 1, total, 4)])}
        self.apply_spatial_patchify, self.add_lvl_embeding_only_first_block = 0, True

    text_norm = lambda self, x: x
    text_proj_for_sos = lambda self, t: self.sos(t[0].mean(0, keepdim=True))
    text_proj_for_ca = lambda self, t: self.cap(t)
    get_logits = lambda self, h, c: self.head(self.head_nm(h.float(), c.float()))
    add_lvl_embeding = lambda self, x, *a, **k: x


class LFQ:
    def indices_to_codes(self, bits, label_type='bit_label'):
        return F.normalize(bits.float() * 2 - 1, dim=-1).permute(0, 4, 1, 2, 3)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.quantizer = type('Q', (), dict(lfq=LFQ(), z_interplote_up='trilinear',
                                            z_interplote_down='area'))()

    def decode(self, z):
        return F.interpolate(z[:, :3], size=(96, 96), mode='nearest').clamp(-1, 1)


def encode(z):
    """Same residual loop as the tokenizer."""
    rest, bits, lfq = z, [], LFQ()
    for s in SCHED:
        b = (F.interpolate(rest, size=s, mode='area').permute(0, 2, 3, 4, 1) > 0).float()
        bits.append(b)
        rest = rest - F.interpolate(lfq.indices_to_codes(b), size=SCHED[-1], mode='trilinear')
    return bits


class Encoder(VAE):
    """Tiny tokenizer that can also encode an image."""
    def encode(self, x, scale_schedule):
        z = F.interpolate(x, size=(24, 24), mode='area')
        return None, None, None, encode(torch.cat([z, z[:, :1]], 1)[:, :, None])


def box_cutout(image, *args, **kwargs):
    m = torch.zeros(96, 96)
    m[30:70, 30:66] = 1
    return m


def pipeline_test(model, vae, src, tgt):
    cases = [('standing dog', 'sitting dog', 'dog', True, 'move'),
             ('tennis ball', 'tomato', 'tomato', False, 'replace'),
             ('a cat', 'a cat with a hat', 'hat', False, 'add')]
    image = torch.rand(3, 96, 96) * 2 - 1
    mask = torch.zeros(96, 96)
    mask[36:60, 36:60] = 1
    assert edit_kind('a', 'b', '', True, background=True) == 'background'
    for s, t, o, retain, kind in cases:
        assert edit_kind(s, t, o, retain) == kind
        cfg = replace(recipe(kind), attn_blocks=(0, 1), look_blocks=(0, 1), match_blocks=(0, 1), top_k=0)
        r = edit_image(model, Encoder(), SCHED, image, src, tgt, mask, kind=kind, object_words=[1, 2],
                       cutout=box_cutout, seeds=(0, 1), config=cfg)
        assert r['edited'].shape == (96, 96, 3) and len(r['drafts']) == (0 if kind == 'add' else 2)
    grey = torch.full((96, 96, 3), 60.)
    red = torch.zeros(96, 96, 3) + torch.tensor([200., 40., 40.])
    got = match_colour(grey, mask, red, mask, 1.0)
    assert (got[48, 48] - red[0, 0]).abs().max() < 1 and (got[0, 0] == grey[0, 0]).all()


def twin_test(model, src, tgt):
    from infinity.models.twin_edit import (TwinConfig, align, cut_off, iou, part_size, seen_share,
                                           stay_shift, twin_edit)
    # align finds the size and shift between two outlines
    a, b = torch.zeros(256, 256), torch.zeros(256, 256)
    a[60:180, 40:200] = a[180:220, 40:70] = 1
    b[100:160, 90:170] = b[160:180, 90:105] = 1
    f, dy, dx = align(a, b)
    assert abs(f - 0.5) < 0.03 and abs(dy - 70) < 5 and abs(dx - 70) < 5, (f, dy, dx)
    assert align(a, a, overlap=True) > 0.99 and iou(a, a) == 1

    # match_flow recovers a shift by (2, 3) cells and does not trust one wrong match
    n = 12
    obj, old = torch.zeros(n, n), torch.zeros(n, n)
    obj[2:8, 2:8] = old[4:10, 5:11] = 1
    att = torch.full((n * n, n * n), 1e-4)
    for y in range(2, 8):
        for x in range(2, 8):
            att[y * n + x, (y + 2) * n + x + 3] = 1
    att[4 * n + 4] = 1e-4
    att[4 * n + 4, 9 * n + 10] = 1
    pos, conf = match_flow(att, n, n, obj, old, sigma=0.1)
    assert (pos[4, 4] - torch.tensor([6., 7.])).abs().max() < 0.3 and conf[5, 5] > 0.6 and conf[0, 0] == 0

    # parts drawn 1.25x too large around the column 0.5, then moved 0.1 to the right
    yx = torch.stack(torch.meshgrid((torch.arange(24) + 0.5) / 24, (torch.arange(24) + 0.5) / 24, indexing='ij'), -1)
    sure = torch.zeros(24, 24)
    sure[6:18, 6:18] = 1
    big = (yx - 0.5) / 1.25 + 0.5
    assert abs(part_size(big, sure) - 1.25) < 0.02 and part_size(yx, sure * 0) == 1.0
    assert abs(stay_shift(big - torch.tensor([0., 0.1]), sure, 0.5, 1.25) + 0.1) < 0.02
    m1, m2 = torch.zeros(96, 96), torch.zeros(96, 96)
    m1[24:72, 24:72] = m2[24:72, 60:] = 1
    assert cut_off(m2, m1) and not cut_off(m2, m2) and not cut_off(m1, m2)
    assert seen_share(yx, sure, m1) > 0.95 and seen_share(yx, sure * (yx[..., 1] < 0.4), m1) < 0.5

    # the filled hole meets a smooth background without a seam
    from infinity.models.clean_plate import clean_plate
    slope = (torch.linspace(-0.5, 0.5, 96)[None, None] + torch.linspace(-0.2, 0.2, 96)[None, :, None]).expand(3, 96, 96)
    dirty, hole = slope.clone(), torch.zeros(96, 96)
    hole[30:66, 30:66] = 1
    dirty[:, 30:66, 30:66] = 1
    rim = torch.zeros(96, 96)
    rim[28:68, 28:68] = 1
    rim[32:64, 32:64] = 0
    assert (clean_plate(dirty, hole) - slope).abs()[0][rim > 0].mean() < 0.025     # 0.032 without the correction

    image = torch.rand(3, 96, 96) * 2 - 1
    mask = torch.zeros(96, 96)
    mask[36:60, 36:60] = 1
    small = dict(attn_blocks=(0, 1), look_blocks=(0, 1), match_blocks=(0, 1), top_k=0)
    go = lambda kind, cutout=box_cutout, **k: twin_edit(
        model, Encoder(), SCHED, image, (src, [1, 2]), (tgt, [1, 2]), mask, kind=kind, cutout=cutout,
        cfg=TwinConfig(seeds=(0, 1), extra=small, **k))
    for kind in ('move', 'replace', 'add', 'change', 'background'):
        r = go(kind)
        assert r['edited'].shape == (96, 96, 3) and r['log']['kind'] == kind
        assert ('twin' in r.get('shots', {})) == (kind == 'move')
    r = go('move')
    assert r['log']['depth'] == 2 and set(r['log']['change']) == {1, 2}      # same outline: nothing is blocked
    assert (r['edited'] == go('move')['edited']).all(), 'not repeatable'
    assert (r['edited'] != go('move', carry=0.)['edited']).any(), 'carry has no effect'
    assert go('move', unlock=-9.)['log']['depth'] == 1
    assert go('move', cutout=lambda *a, **k: None)['log']['placed'] is False  # falls back to a plain run


def main():
    torch.manual_seed(0)
    model, vae = Model().eval(), VAE()
    bits = encode(torch.randn(1, NB, 1, 24, 24))
    src, tgt = (torch.randn(5, T5), [5], None, 5), (torch.randn(6, T5), [6], None, 6)
    mask = torch.zeros(96, 96)
    mask[36:60, 36:60] = 1
    kw = dict(attn_blocks=(0, 1), top_k=0)
    run = lambda m=mask, retain=True, bg=False, **k: scale_role_edit(
        model, vae, SCHED, SCHED, bits, src, tgt, m, ScaleRoleConfig(**{**kw, **k}),
        retain_object=retain, object_words=[1, 2], background_edit=bg)

    a = run()
    assert [s['job'] for s in a['scales']] == ["scene"] * 3 + ["shape"] * 4 + ['detail'] * 2
    assert set(a['maps']) == {4, 5, 6, 7, 8}
    keep = a['area'] == 0
    assert keep.any() and (a['edited'][keep] == a['recon'][keep]).all(), 'background changed'
    canvas = np.zeros((96, 96), bool)
    canvas[18:78, 18:78] = True                                  # mask + 15 % + rim and rounding
    assert not (a['area'] > 0)[~canvas].any(), 'area left the canvas'
    b = run()
    assert (a['edited'] == b['edited']).all(), 'not repeatable'
    assert (run(retain=False)['edited'] != a['edited']).any(), 'retain_object has no effect'
    assert (run(look=0.)['edited'] ==
            run(retain=False)['edited']).all(), 'look 0 must equal retain_object=false'

    # Growth off: everything outside the given mask cells is the source.
    z = run(grow=0.)
    m = mask.numpy() > 0
    out = ~(F.max_pool2d(mask[None, None], 9, 1, 4)[0, 0].numpy() > 0)
    assert (z['edited'][out] == z['recon'][out]).all() and m.any()

    # Background edit: the object (outside the mask) is never touched, no source attention.
    g = run(m=1 - mask, bg=True)
    assert (g['edited'][m] == g['recon'][m]).all() and not g['maps']
    assert len(run(stop_scale=6)['scales']) == 6
    assert run(source_scales=0)['scales'][0]['job'] == 'shape'
    assert run(retain=False, look_background=0.)['scales'][-1]['job'] == 'detail'   # S pass dropped

    pipeline_test(model, vae, src, tgt)
    twin_test(model, src, tgt)

    t = torch.zeros(8, 8)
    t[0, 0] = t[4, 4] = t[4, 5] = 1
    c = torch.zeros(8, 8)
    c[4, 4] = 1
    assert float(_touching(t, c).sum()) == 2
    # A strong response away from the mask or outside the canvas is not the object.
    att, cv = torch.zeros(8, 8), torch.ones(8, 8)
    att[4, 4:8] = att[0, 0] = 1
    cv[:, 7] = 0
    assert float(find_object(att, cv, c, .45).sum()) == 3
    print('scale-role CPU tests passed')


if __name__ == '__main__':
    main()
