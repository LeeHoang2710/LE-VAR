"""Twin drafts: image editing with a next-scale model and nothing trained.

Two quick drafts are drawn from the same noise: the target prompt gives the edit, the source prompt
gives its twin.
  twin against the real source    = what the model gets wrong (size, place) -> undo it
  target draft against the twin   = what the edit changes -> keep it
The corrected draft is put on the source background and only the fine scales are drawn again.

See docs/TWIN_EDIT.md. Target images are never an input.
"""
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from infinity.models.clean_plate import clean_plate
from infinity.models.object_place import box_of, match_colour, place
from infinity.models.scale_role_editor import ScaleRoleConfig, scale_role_edit

CONTENT_BLOCKS = (5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18)


@dataclass
class TwinConfig:
    unlock: float = 0.14                # copy 1 scale, not 2, if that changes the shape this much more
    seeds: Sequence[int] = (0, 1, 2)    # noise used to measure the change; the first one is refined
    colour: float = 0.8                 # strength of the colour correction
    carry: float = 1.0                  # move the real source object into the new pose (same object only)
    draft_end: int = 8                  # last scale of a draft
    extra: dict = field(default_factory=dict)   # changes to the pass settings, for ablations


def draft_config(kind, depth, seed, end, extra=()):
    return replace(_config(kind, depth, seed, end), **dict(extra))


def _config(kind, depth, seed, end):
    c = ScaleRoleConfig(look_blocks=CONTENT_BLOCKS, look_position=0.4, look_position_late=0.4,
                        look_background=0.0, seed=int(seed), stop_scale=end)
    if kind == 'move':                                           # same object: copy its body up to scale 4
        return replace(c, source_scales=depth, inner_scales=4, object_start=5, look=0.0, look_start=6,
                       sampled=(3, 4, 5))
    if kind == 'replace':                                        # new object: only the first scale
        return replace(c, source_scales=1, look=0.0, sampled=(3, 4, 5))
    if kind == 'add':
        return replace(c, source_scales=2, grow_added=0.0, look=0.0)
    return replace(c, source_scales=2)                           # background


def _small(m, n):
    return (F.adaptive_avg_pool2d(m[None, None].float(), (n, n))[0, 0] > 0.5).float()


def iou(a, b):
    a, b = a > 0.5, b > 0.5
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


def align(twin, mask, n=256, overlap=False):
    """Scale f and shift (y, x) that put the twin on the real source object: p -> f p + shift.
    Starts from area and centre, then climbs on the overlap (IoU), which is returned if `overlap`."""
    H, W = mask.shape
    a, b = _small(twin, n), _small(mask, n)
    if a.sum() < 20 or b.sum() < 20:
        return 0.0 if overlap else (1.0, 0.0, 0.0)
    yx = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij'), -1).float() + 0.5
    ca, cb = yx[a > 0].mean(0), yx[b > 0].mean(0)

    def score(f, dy, dx):
        t = (yx - cb - torch.tensor([dy, dx])) / f + ca
        g = (t / n * 2 - 1).flip(-1)[None]
        return iou(F.grid_sample(a[None, None], g, align_corners=False)[0, 0], b)

    best = [float((b.sum() / a.sum()).sqrt().clamp(0.4, 2.0)), 0.0, 0.0]
    top, step = score(*best), [0.08, 8.0, 8.0]
    while step[1] >= 0.5:
        moved = False
        for k in range(3):
            for sign in (-1, 1):
                t = list(best)
                t[k] += sign * step[k]
                if 0.4 <= t[0] <= 2.0 and (s := score(*t)) > top:
                    best, top, moved = t, s, True
        if not moved:
            step = [s / 2 for s in step]
    f, dy, dx = best
    if overlap:
        return top
    shift = cb + torch.tensor([dy, dx]) - f * ca
    return f, float(shift[0]) * H / n, float(shift[1]) * W / n


@torch.no_grad()
def twin_edit(model, vae, sched, image, source, target, mask, *, kind, cutout, cfg=TwinConfig(),
              drafts_only=False):
    """image [3,H,W] in [-1,1]; mask [H,W]. source, target: (text features, object word positions).
    kind: 'move' (same object), 'replace', 'add' or 'background'. Returns dict(edited, ...)."""
    dev = image.device
    encode = lambda x: vae.encode(x[None].to(dev), scale_schedule=sched)[3]
    bits, cache = encode(image), {}

    def run(text, words, c, **k):
        r = scale_role_edit(model, vae, sched, sched, bits, source[0], text, mask, c,
                            retain_object=kind == 'move', object_words=words,
                            background_edit=kind == 'background', recon=cache.get('recon'), **k)
        cache.setdefault('recon', torch.from_numpy(r['recon']))
        return r

    if kind in ('add', 'background'):                            # nothing to remove or to put back
        return dict(run(target[0], target[1], draft_config(kind, 2, cfg.seeds[0], 0, cfg.extra)), log=dict(kind=kind))

    plate = clean_plate(image, mask)
    plate_bits, back = encode(plate), ((plate.permute(1, 2, 0) + 1) * 127.5).float().cpu()
    real, m = ((image + 1) * 127.5).permute(1, 2, 0).float().cpu(), mask.float().cpu()

    def draft(which, depth, seed):
        text, words = target if which == 'target' else source
        r = run(text, words, draft_config(kind, depth, seed, cfg.draft_end, cfg.extra), plate_bits=plate_bits,
                cutout=cutout, back_image=back)
        x = r['extra']
        return None if x['sharp'] is None else dict(
            image=torch.from_numpy(r['edited']).float(), mask=x['sharp'].float().cpu(),
            shade=x['shade'].float().cpu())

    # 1. How many source scales to copy? Two keep the object best. One is needed when two block the edit:
    #    then the target draft leaves the old outline much more than its twin does.
    log, pairs, depth = dict(kind=kind), {}, 1
    if kind == 'move':
        left = {}
        for d in (2, 1):
            pairs[d] = [(draft('target', d, k), draft('source', d, k)) for k in cfg.seeds]
            v = [align(b['mask'], m, overlap=True) - align(a['mask'], m, overlap=True)
                 for a, b in pairs[d] if a and b]
            left[d] = float(np.mean(v)) if v else 0.0
        depth = 1 if left[1] - left[2] > cfg.unlock else 2
        log['change'] = {d: round(v, 3) for d, v in left.items()}
    else:
        pairs[1] = [(draft('target', 1, k), None) for k in cfg.seeds[:2]]   # no twin: nothing to compare
    log['depth'] = depth
    pair = next(((t, s, k) for (t, s), k in zip(pairs[depth], cfg.seeds)
                 if t and (s or kind == 'replace')), None)
    if pair is None:                                             # no clean cutout: one plain run
        r = run(target[0], target[1], draft_config(kind, depth, cfg.seeds[0], 0, cfg.extra), plate_bits=plate_bits)
        return dict(r, log=dict(log, placed=False))
    t, s, seed = pair

    # 2. Undo what the model got wrong, measured on the twin. A new object takes the old one's place.
    f, sy, sx = align(s['mask'] if kind == 'move' else t['mask'], m)
    drawn = t['image']
    if kind == 'move' and cfg.colour > 0:
        drawn = match_colour(drawn, t['mask'], real, m, cfg.colour)
    y0, x0, y1, x1 = box_of(t['mask'])
    comp, pm, sh = place(drawn, t['mask'], t['shade'], back, f, f * y1 + sy, f * (x0 + x1) / 2 + sx)
    log.update(seed=int(seed), scale=round(f, 3), shift=[round(sy), round(sx)], placed=True)
    shots = dict(target=t['image'], placed=comp, plate=back, **(dict(twin=s['image']) if s else {}))
    shots = {k: v.clamp(0, 255).byte().numpy() for k, v in shots.items()}
    if drafts_only:
        return dict(log=log, shots=shots, mask=pm)

    # 3. Draw the fine scales again on top of the placed draft.
    bits_p = encode((comp / 127.5 - 1).permute(2, 0, 1).clamp(-1, 1))
    c = replace(draft_config(kind, depth, seed, 0, cfg.extra), sampled=(), carry=cfg.carry if kind == 'move' else 0.0)
    r = run(target[0], target[1], c, plate_bits=bits_p, back_image=back * sh[..., None], draft_bits=bits_p,
            draft_mask=pm,
            images=(image, (comp / 127.5 - 1).permute(2, 0, 1).clamp(-1, 1)))
    return dict(r, log=log, shots=shots)
