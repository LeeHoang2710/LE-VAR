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
    from infinity.models.object_cutout import fill_gaps, whole as no_loose
    from infinity.models.scale_role_editor import prompt_fit
    from infinity.models.twin_edit import (TwinConfig, align, cut_off, edit_gain, iou, likely, no_double, part_size,
                                           recolour, stay_shift, twin_edit)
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

    # still the same object? lost parts and invented parts both count against it
    from infinity.models.twin_edit import recognised
    body = torch.zeros(96, 96)
    body[24:72, 24:72] = 1                                       # the same cells as `sure`
    longer, half = body.clone(), sure.clone()
    longer[72:96, 24:72] = 1                                     # half as much again, without a counterpart
    half[12:] = 0                                                # the lower half of the source object is not found
    assert recognised(yx, sure, body, body) == 1.0 and recognised(yx, sure * 0, body, body) == 0.0
    assert abs(recognised(yx, sure, longer, body) - 2 / 3) < 0.01 and recognised(yx, half, body, body) < 0.35
    assert abs(stay_shift(big - torch.tensor([0., 0.1]), sure, 0.5, 1.25) + 0.1) < 0.02
    m1, m2 = torch.zeros(96, 96), torch.zeros(96, 96)
    m1[24:72, 24:72] = m2[24:72, 60:] = 1
    assert cut_off(m2, m1) and not cut_off(m2, m2) and not cut_off(m1, m2)

    # a mirrored part is not trusted
    mirror = torch.full((n * n, n * n), 1e-4)
    for y in range(2, 8):
        for x in range(2, 8):
            mirror[y * n + x, (y + 2) * n + 13 - x - 1] = 1
    old2 = torch.zeros(n, n)
    old2[4:10, 5:11] = 1
    assert match_flow(mirror, n, n, obj, old2, sigma=0.1)[1].max() < 0.05

    # a gap between two parts of a cutout is closed where the draft differs from the empty background
    empty = torch.full((96, 96, 3), 100.)
    drawn = empty.clone()
    drawn[20:80, 30:60] = 200
    torn = torch.zeros(96, 96)
    torn[20:48, 30:60] = torn[51:80, 30:60] = 1
    whole = fill_gaps(torn, drawn, empty, torch.ones(12, 12))
    assert whole[48:51, 32:58].min() == 1 and whole[:, :28].max() == 0
    assert fill_gaps(torn, empty, empty, torch.ones(12, 12))[48:51].max() == 0

    # a loose piece is dropped if the source object is one piece, and kept if it has two
    two = torch.zeros(96, 96)
    two[10:60, 10:60] = two[70:85, 70:85] = 1
    assert no_loose(two, m1).sum() == 2500 and no_loose(two, two).sum() == two.sum()

    # scores: a strong change in a small part of the region counts, a picture equal to the source gains nothing
    src_maps = torch.zeros(2, 64, 64)
    edit_maps = src_maps.clone()
    edit_maps[0, 20:30, 20:30] = 0.1
    region = torch.ones(96, 96)
    assert edit_gain(src_maps, src_maps, region) == 0 and 5 < edit_gain(edit_maps, src_maps, region) < 100
    assert likely(edit_maps, region) > likely(src_maps, region)
    grey, red = torch.zeros(3, 96, 96), torch.zeros(3, 96, 96) + torch.tensor([.6, -.4, -.4])[:, None, None]
    new = recolour(grey, red, m1)
    assert (new[:, 48, 48] - red[:, 0, 0]).abs().max() < 1e-3 and new[:, 2, 2].abs().max() == 0
    # a redrawn object that sticks out behind the real one is filled with scene
    scene, obj, drawn = torch.full((128, 128, 3), 200.), torch.zeros(128, 128), torch.zeros(128, 128)
    obj[50:90, 50:80], drawn[42:90, 44:80] = 1, 1
    scene[drawn > 0] = 20.
    clean = no_double(scene, obj, lambda *a: drawn)
    assert (clean[(drawn > 0) & (obj == 0)] - 200).abs().max() < 12, (clean[(drawn > 0) & (obj == 0)] - 200).abs().max()
    assert (clean[:30] == 200).all() and no_double(scene, obj, lambda *a: None) is scene
    # local colours: a draft that is red on the left and grey on the right colours only the left side
    half = red.clone()
    half[:, :, 48:] = 0
    new = recolour(grey, half, torch.ones(96, 96), 0.1)
    assert new[0, 48, 4] > 0.55 and new[0, 48, 91] < 0.05, (new[0, 48, 4], new[0, 48, 91])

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
    go = lambda kind, cutout=box_cutout, extra={}, **k: twin_edit(
        model, Encoder(), SCHED, image, (src, [1, 2]), (tgt, [1, 2]), mask, kind=kind, cutout=cutout,
        cfg=TwinConfig(**{**dict(seeds=(0, 1), smallest=0.0, larger=1e9), **k}, extra={**small, **extra}))
    fits = prompt_fit(model, Encoder(), SCHED, Encoder().encode(image[None], None)[3], [tgt, src])
    assert fits.shape == (2, 64, 64) and (fits < 0).all()
    from infinity.models.twin_edit import edit_gain, edited_part
    whole, spot, none = torch.zeros(96, 96), torch.zeros(2, 64, 64), torch.zeros(2, 64, 64)
    whole[24:72, 24:72] = 1
    spot[0, 24:32, 24:32] = 0.1                                  # the target prompt likes one small part of the mask
    part, covers = edited_part(spot, none, whole, 0.25, 0.7)
    assert covers < 0.3 and part[42, 42] > 0.9 and part[66, 66] < 0.01 and part[5, 5] < 0.01, covers
    assert 60 < edit_gain(spot, none, whole) <= 100.1 and abs(edit_gain(none, none, whole)) < 1e-4
    for flat in (none, -spot):                                   # no evidence at all: the whole mask, never an empty part
        part, covers = edited_part(flat, none, whole, 0.25, 0.7)
        assert covers == 1.0 and part[whole > 0].min() > 0.5 and part[5, 5] < 0.01
    # a smaller new object goes on the empty scene: the ghost of the old one disappears, unless the cutout is incomplete
    from infinity.models.twin_edit import on_clean_scene
    grey, drawn, new = torch.zeros(3, 96, 96), torch.full((96, 96, 3), 127.5), torch.zeros(96, 96)
    drawn[24:72, 24:72] = 200                                    # ghost in the whole mask
    drawn[36:60, 36:60] = 20                                     # the new object
    new[36:60, 36:60] = 1
    spot = torch.zeros(2, 64, 64)
    spot[0, 26:38, 26:38] = 0.1
    clean, lost = on_clean_scene(drawn, grey, whole, spot, none, lambda *a: new)
    assert lost < 0.25 and abs(float(clean[28, 28, 0]) - 127.5) < 3 and float(clean[48, 48, 0]) == 20, (lost, clean[28, 28])
    clean, _ = on_clean_scene(drawn, grey, whole, spot, none, lambda *a: new, drop=0.5)     # it stands on the old base
    base = int((whole > 0.5).any(-1).nonzero()[-1])
    assert float(clean[base, 48, 0]) == 20 and float(clean[37, 48, 0]) == 20 and abs(float(clean[28, 48, 0]) - 127.5) < 3, base
    half = new.clone()
    half[48:] = 0
    kept, lost = on_clean_scene(drawn, grey, whole, spot, none, lambda *a: half)
    assert lost > 0.25 and (kept == drawn).all()
    assert (on_clean_scene(drawn, grey, whole, spot, none, lambda *a: None)[0] == drawn).all()
    strong = drawn.clone()                                       # what would go is stronger than the object: a missing part
    strong[24:34, 24:72] = 255
    strong[60:72, 24:72] = 0
    strong[36:60, 36:60] = 110
    assert (on_clean_scene(strong, grey, whole, spot, none, lambda *a: new)[0] == strong).all()
    # small gaps of the mask are closed, large ones stay; right outside the mask the source comes back
    from infinity.models.twin_edit import snug
    big = torch.zeros(500, 500)
    big[100:300, 100:300] = 1
    big[150:160, 100:300] = 0                                    # 10 px wide: closed
    big[200:240, 100:300] = 0                                    # 40 px wide: stays open
    area = snug(big)
    assert area[155, 200] == 1 and area[220, 200] == 0 and area[250, 250] == 1
    assert area[250, 301] == 1 and 0 < area[250, 303] < 1 and area[250, 307] == 0 and snug(big * 0).max() == 0
    # the first copy depth is always drawn; fewer scales are copied only while the edit does not show
    first = dict(move={'4'}, change={'4'}, add={'3'}, replace={'3', '3c', '2'}, background={'4', '4c', '3', '3c'})
    more = dict(change={'3', '2', '1'}, add={'2', '1'}, replace={'1'})
    steps = first
    seen = go('change', visible=-1e9)
    assert set(seen['steps']) == {'4', 'joined'} and seen['log']['step'] == '4'            # visible at once
    seen = go('change', visible=1e9, shows=1e9)                  # never visible: the most faithful picture is kept
    assert set(seen['steps']) == {'4', '3', '2', '1', 'joined'}
    assert seen['log']['still']['step'] == '4' and seen['log']['placed'] is False
    assert go('add', visible=1e9, shows=-1e9, same=1e9)['log']['placed'] in (True, False)       # both ways are compared
    source = ((image + 1) * 127.5).permute(1, 2, 0).round().clamp(0, 255)
    for kind in steps:
        r = go(kind, **(dict(visible=-1e9) if kind == 'move' else {}))
        assert r['edited'].shape == (96, 96, 3) and r['log']['kind'] == kind
        assert first[kind] <= set(r['steps']) <= first[kind] | more.get(kind, set()) | {'joined'}, (kind, r['steps'].keys())
        assert kind != 'move' or 'twin' in r['shots']
        assert kind not in ('replace', 'background') or 'shots' not in r
        if kind == 'background':                                 # mask = background: the object is untouched
            inner = mask.numpy() == 0
            inner = -F.max_pool2d(-torch.from_numpy(inner).float()[None, None], 17, 1, 8)[0, 0].numpy() > 0  # soft rim
            assert inner.mean() > 0.3
            assert np.abs(r['edited'][inner].astype(int) - source.numpy()[inner]).max() <= 1
    r = go('move')
    assert r['log']['depth'] == 2 and set(r['log']['change']) == {1, 2}      # same outline: nothing is blocked
    assert (r['edited'] == go('move')['edited']).all(), 'not repeatable'
    # carrying: with sure matches (every place comes from itself) the source object must come through
    import infinity.models.scale_role_editor as E
    import infinity.models.twin_edit as T
    real_flow, real_place = E.match_flow, T.edit_in_place
    E.match_flow = lambda att, h, w, obj, old, **k: (
        torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij'), -1).float(), obj * 1.0)
    T.edit_in_place = lambda *a, **k: dict(real_place(*a, **k), gain=-1e9)    # never stay
    try:
        with_coat, without = (go('move', visible=-1e9, shows=-1e9, worse=1e9, extra=dict(same_colour=1e9)),
                              go('move', visible=-1e9, shows=-1e9, carry=0.))
        assert with_coat['log']['placed'] and with_coat['log']['carried']
        assert (with_coat['edited'] != without['edited']).any(), 'carry has no effect'
        assert go('move', visible=-1e9, worse=-1e9)['log']['carried'] is False              # dropped when it costs the edit
    finally:
        E.match_flow, T.edit_in_place = real_flow, real_place
    assert go('move', shows=1e9)['log']['placed'] is False                     # the new pose never shows
    assert go('move', unlock=-9.)['log']['depth'] == 1
    bodies = lambda r: {q['body'] for q in r['log']['tries']}                  # the body is freed only when no draft shows
    r = go('move', visible=1e9)                                               # still none: the object stays as it is
    assert bodies(r) == {4, 2} and r['log']['placed'] is False and bodies(go('move', visible=-1e9)) == {4}
    assert go('move', cutout=lambda *a, **k: None)['log']['placed'] is False  # stays in place
    for rule in (dict(smallest=9.0), dict(larger=0.0)):                       # every draft shows another view
        r = go('move', **rule)
        assert r['log']['placed'] is False and r['edited'].shape == (96, 96, 3) and not r['tries']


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
