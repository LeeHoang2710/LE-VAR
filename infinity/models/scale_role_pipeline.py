"""Draft, place, refine: the full scale-role edit of one image.

1. clean plate   fill the old object with patches of the same image
2. drafts        scales 1-8, a few random seeds; cut the drawn object out (SAM 2, optional)
3. place         bring the object to the source object's size and position, on the clean plate
4. refine        copy the placed draft up to scale 7, draw scales 8-13 again on top

See docs/SCALE_ROLE_EDIT.md. Target images are never an input.
"""
import re
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from infinity.models.clean_plate import clean_plate
from infinity.models.object_place import box_of, match_colour, place, scale_from_matches
from infinity.models.pie_mask_utils import DEFAULT_STOPWORDS
from infinity.models.scale_role_editor import ScaleRoleConfig, scale_role_edit

# Blocks (0-based) whose attention matches the same body part after a pose change; see the docs.
CONTENT_BLOCKS = (5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18)


def _words(text):
    out = [w for w in re.findall(r'[a-z]+', (text or '').lower()) if w not in DEFAULT_STOPWORDS]
    return [w[:-1] if w.endswith('s') and len(w) > 3 else w for w in out]


def edit_kind(source, target, object_prompt, retain_object, background=False):
    """'background', 'move' (same object), 'add', 'replace' or 'change', from the prompts alone."""
    if background:
        return 'background'
    if retain_object:
        return 'move'
    src, tgt = _words(source), _words(target)
    if any(w not in tgt and not w.endswith('ing') for w in src):
        return 'replace'
    return 'change' if set(_words(object_prompt)) & set(src) else 'add'


def recipe(kind, small_change=False):
    """Settings per edit kind. small_change: keep the pose (e.g. only the eyes close)."""
    common = dict(look_blocks=CONTENT_BLOCKS, look_position=0.4, look_position_late=0.4)
    if kind == 'background':
        return ScaleRoleConfig(source_scales=2, **common)
    if kind == 'move':
        c = ScaleRoleConfig(source_scales=2, inner_scales=4, object_start=5, look=5.0, look_start=6,
                            look_background=0.0, sampled=(3, 4, 5), **common)
        if small_change:
            c = replace(c, source_scales=3, inner_scales=0, object_start=3, sampled=(4, 5))
        return c
    c = ScaleRoleConfig(source_scales=2, grow_added=0.0, look=0.0, look_background=0.0,
                        sampled=() if kind == 'add' else (3, 4, 5), **common)
    return replace(c, source_scales=1, away=2.0, grow_added=0.04) if kind == 'replace' else c


def where_to(kind, extra, mask, size=1.0):
    """Resize factor, bottom row and middle column for the drawn object. size: manual correction."""
    y0, x0, y1, x1 = box_of(extra['sharp'])
    s0, t0, s1, t1 = box_of(mask)
    if kind in ('replace', 'change'):                            # take the old object's place
        f = float(np.clip(min((s1 - s0) / (y1 - y0), (t1 - t0) / (x1 - x0)), 0.6, 1.8)) * size
        return f, s1, (t0 + t1) / 2, dict(factor=f)
    h, w = extra['grid']
    g = lambda z: (F.adaptive_avg_pool2d(z.float()[None, None], (h, w))[0, 0] > 0.5).float().cpu()
    mag, pairs = scale_from_matches(extra['match'].cpu(), g(extra['sharp']), g(mask))
    f = 1.0 if mag is None else float(np.clip(1 / mag, 0.5, 1.3))
    f = (1.0 if abs(f - 1) < 0.1 else f) * size
    note = dict(factor=f, magnification=mag, pairs=pairs)
    return f, (min(y1, s1) if f < 1 else y1), ((t0 + t1) / 2 if f != 1 else (x0 + x1) / 2), note


@torch.no_grad()
def edit_image(model, vae, sched, image, src_text, tgt_text, mask, *, kind, object_words,
               cutout=None, seeds=(0,), pick=None, config=None, colour=0.8,
               size=1.0, lift=0.0, drafts_only=False):
    """image [3,H,W] in [-1,1]; mask [H,W]. `pick(drafts) -> index` chooses a draft (default: first
    draft with a clean cutout). colour: 0..1, how far a moved object takes the source object's colour
    statistics before the refine step. size: extra resize factor set by hand;
    lift: height above the ground set by hand (jumps), share of the image height.
    Returns dict(edited, drafts, ...), images uint8 [H,W,3]."""
    dev = image.device
    cfg = config or recipe(kind)
    encode = lambda x: vae.encode(x[None].to(dev), scale_schedule=sched)[3]
    bits = encode(image)
    run = lambda c, **k: scale_role_edit(
        model, vae, sched, sched, bits, src_text, tgt_text, mask, c, retain_object=kind == 'move',
        object_words=object_words, background_edit=kind == 'background', **k)
    if kind in ('background', 'add') or cutout is None:
        # Added objects return to the source, not to a plate: the plate would erase what they sit on.
        plate = encode(clean_plate(image, mask)) if kind not in ('background', 'add') else None
        r = run(replace(cfg, seed=int(seeds[0])), plate_bits=plate)
        return dict(r, kind=kind, drafts=[], note={})

    plate = clean_plate(image, mask)
    plate_bits = encode(plate)
    recon = back = None
    drafts = []
    for seed in seeds:
        r = run(replace(cfg, seed=int(seed), stop_scale=cfg.object_end), plate_bits=plate_bits,
                cutout=cutout, recon=recon, back_image=back)
        recon = torch.from_numpy(r['recon'])
        x = r['extra']
        d = dict(seed=int(seed), draft=r['edited'], maps=r['maps'], note=dict(factor=None))
        if x['sharp'] is not None:
            if back is None:
                back = ((plate.permute(1, 2, 0) + 1) * 127.5).float()
            f, foot, centre, d['note'] = where_to(kind, x, mask, size)
            drawn = torch.from_numpy(r['edited']).float()
            if kind == 'move' and colour > 0:
                drawn = match_colour(drawn, x['sharp'].float().cpu(),
                                     ((image + 1) * 127.5).permute(1, 2, 0).float().cpu(),
                                     mask.float().cpu(), colour)
            comp, m, sh = place(drawn, x['sharp'].float().cpu(),
                                x['shade'].float().cpu(), back.cpu(), f, foot, centre, lift * mask.shape[0])
            d.update(placed=comp.clamp(0, 255).byte().numpy(), image=comp, mask=m, shade=sh)
        drafts.append(d)
    if drafts_only:
        return dict(r, kind=kind, drafts=drafts, note={})
    good = [i for i, d in enumerate(drafts) if 'mask' in d]
    if not good:                                                 # no clean cutout: one plain full run
        r = run(replace(cfg, seed=int(seeds[0])), plate_bits=plate_bits, recon=recon)
        return dict(r, kind=kind, drafts=drafts, note=dict(factor=None))
    k = int(pick(drafts)) if pick is not None else good[0]
    d = drafts[k] if k in good else drafts[good[0]]
    placed = encode((d['image'].to(dev) / 127.5 - 1).permute(2, 0, 1).clamp(-1, 1))
    r = run(replace(cfg, seed=d['seed'], tone=0.0, away=0.0, sampled=(), stop_scale=0),
            plate_bits=placed, back_image=back.cpu() * d['shade'][..., None], recon=recon,
            draft_bits=placed, draft_mask=d['mask'])
    return dict(r, kind=kind, drafts=drafts, maps=d['maps'], note=dict(d['note'], seed=d['seed']))
