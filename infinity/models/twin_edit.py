"""Twin drafts: image editing with a next-scale model and nothing trained.

Two quick drafts are drawn from the same noise: the target prompt gives the edit, the source prompt
gives its twin.
  twin against the real source    = what the model gets wrong (size, place) -> undo it
  target draft against the twin   = what the edit changes -> keep it
Attention then matches the parts of the placed draft to the real object: the same parts must have the same size,
and the seed that shows most of the object is kept.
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
    unlock: float = 0.18                # copy 1 scale, not 2, if that changes the shape this much more
    seeds: Sequence[int] = (0, 1, 2)    # noise of the drafts: measure the change, then the best is refined
    colour: float = 0.8                 # strength of the colour correction
    carry: float = 1.0                  # move the real source object into the new pose (same object only)
    draft_end: int = 8                  # last scale of a draft
    parts: bool = True                  # correct the size again with the matched parts
    choose: bool = True                 # refine the seed that keeps most of the source object, not the first
    stand: bool = True                  # stand on the old ground line, or above it after a new pose
    stay: bool = True                   # parts that did not move stay in their column
    trim: float = 0.003                 # taken off the rim of a cutout (it is a little loose), share of width
    depth: int = 0                      # force the number of copied scales; 0 = measure it
    extra: dict = field(default_factory=dict)   # changes to the pass settings, for ablations
    final: dict = field(default_factory=dict)   # the same, last step only


def draft_config(kind, depth, seed, end, extra=()):
    return replace(_config(kind, depth, seed, end), **dict(extra))


def _config(kind, depth, seed, end):
    c = ScaleRoleConfig(look_blocks=CONTENT_BLOCKS, look_position=0.4, look_position_late=0.4,
                        look_background=0.0, seed=int(seed), stop_scale=end,
                        grow=0.35, grow_added=0.35)   # a draft can be 1.3x too large: leave room for all of it
    if kind == 'move':                                           # same object: copy its body up to scale 4
        return replace(c, source_scales=depth, inner_scales=4, object_start=5, look=0.0, look_start=6,
                       sampled=(3, 4, 5))
    if kind == 'replace':                                        # new object: only the first scale
        return replace(c, source_scales=1, look=0.0, sampled=(3, 4, 5))
    if kind in ('add', 'change'):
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


def part_size(field, conf, sure=0.5, near=(0.08, 0.35)):
    """Size of the parts in the edited picture relative to the source: median over pairs of matched cells of
    (distance in the edit) / (distance in the source). A bent joint changes a few pairs, not the median."""
    h, w = conf.shape
    yx = torch.stack(torch.meshgrid((torch.arange(h) + 0.5) / h, (torch.arange(w) + 0.5) / w, indexing='ij'), -1)
    ok = conf > sure
    e, s = yx[ok], field[ok]
    if e.shape[0] < 8:
        return 1.0
    de, ds = torch.cdist(e, e), torch.cdist(s, s)
    use = (de > near[0]) & (de < near[1]) & (ds > 0.02)
    return float((de[use] / ds[use]).median()) if int(use.sum()) > 20 else 1.0


def stay_shift(field, conf, centre, size, sure=0.5):
    """Sideways move that brings most matched parts back to their own column, after the resize."""
    h, w = conf.shape
    x = ((torch.arange(w) + 0.5) / w)[None].expand(h, w)
    ok = conf > sure
    if int(ok.sum()) < 8:
        return 0.0
    return float((field[..., 1] - (centre + (x - centre) / size))[ok].median())


def cut_off(mask, source_mask, edge=4):
    """True if the image border cuts the object, on a side where it did not cut the source object."""
    sides = lambda z: [bool((q > 0.5).sum() > 0.01 * z.shape[0])
                       for q in (z[:edge].amax(0), z[-edge:].amax(0), z[:, :edge].amax(1), z[:, -edge:].amax(1))]
    return any(a and not b for a, b in zip(sides(mask), sides(source_mask)))


def seen_share(field, conf, mask, n=24, sure=0.5):
    """Share of the source object that is found again in the edited picture."""
    src = _small(mask, n) > 0.5
    hit = torch.zeros(n, n)
    for y, x in (field[conf > sure] * n).long().clamp(0, n - 1).tolist():
        hit[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = 1
    return float((hit > 0)[src].float().mean()) if bool(src.any()) else 0.0


@torch.no_grad()
def twin_edit(model, vae, sched, image, source, target, mask, *, kind, cutout, cfg=TwinConfig(),
              drafts_only=False):
    """image [3,H,W] in [-1,1]; mask [H,W]. source, target: (text features, object word positions).
    kind: 'move' (same object), 'replace', 'add', 'change' (same object, new look) or 'background'. Returns dict(edited, ...)."""
    dev = image.device
    encode = lambda x: vae.encode(x[None].to(dev), scale_schedule=sched)[3]
    signed = lambda x: (x / 127.5 - 1).permute(2, 0, 1).clamp(-1, 1)
    bits, cache = encode(image), {}
    move = kind == 'move'

    def run(text, words, c, **k):
        r = scale_role_edit(model, vae, sched, sched, bits, source[0], text, mask, c,
                            retain_object=move, object_words=words,
                            background_edit=kind == 'background', recon=cache.get('recon'), **k)
        cache.setdefault('recon', torch.from_numpy(r['recon']))
        return r

    if kind in ('add', 'change', 'background'):                            # nothing to remove or to put back
        c = draft_config(kind, 2, cfg.seeds[0], 0, {**cfg.extra, **cfg.final})
        return dict(run(target[0], target[1], c), log=dict(kind=kind))

    # Step 1: the picture without the object.
    plate = clean_plate(image, mask)
    plate_bits, back = encode(plate), ((plate.permute(1, 2, 0) + 1) * 127.5).float().cpu()
    real, m = ((image + 1) * 127.5).permute(1, 2, 0).float().cpu(), mask.float().cpu()
    ground, (H, W) = box_of(m)[2], m.shape

    # Step 2: drafts, scales 1-8.
    def draft(which, depth, seed):
        if (which, depth, seed) not in cache:
            text, words = target if which == 'target' else source
            r = run(text, words, draft_config(kind, depth, seed, cfg.draft_end, cfg.extra), plate_bits=plate_bits,
                    cutout=cutout, back_image=back)
            x = r['extra']
            cache[which, depth, seed] = None if x['sharp'] is None else dict(
                image=torch.from_numpy(r['edited']).float(), mask=x['sharp'].float().cpu(),
                shade=x['shade'].float().cpu())
        return cache[which, depth, seed]

    # Step 3: how many source scales to copy? Two keep the object best. One is needed when two block the
    # edit: then the target draft leaves the old outline much more than its twin does.
    def choose_depth():
        left = {}
        for d in (2, 1):
            v = [align(b['mask'], m, overlap=True) - align(a['mask'], m, overlap=True)
                 for k in cfg.seeds if (a := draft('target', d, k)) and (b := draft('source', d, k))]
            left[d] = float(np.mean(v)) if v else 0.0
        log['change'] = {d: round(v, 3) for d, v in left.items()}
        return 1 if left[1] - left[2] > cfg.unlock else 2

    # Step 4: undo what the model got wrong, measured on the twin. A new object takes the old one's place.
    def correct(seed, size=1.0, match=None):
        t, s = draft('target', depth, seed), draft('source', depth, seed) if move else None
        if t is None or (move and s is None):
            return None
        f, sy, sx = align(s['mask'] if move else t['mask'], m)
        y0, x0, y1, x1 = box_of(t['mask'])
        foot, centre, f = f * y1 + sy, f * (x0 + x1) / 2 + sx, f * size
        if match is not None and cfg.stay:
            centre += W * stay_shift(*match, centre / W, 1 / size)
        if cfg.stand:                                            # nothing sinks below the old ground line
            foot = min(foot, ground) if move else ground + 0.01 * H
        drawn = match_colour(t['image'], t['mask'], real, m, cfg.colour) if move and cfg.colour > 0 else t['image']
        comp, pm, sh = place(drawn, t['mask'], t['shade'], back, f, foot, centre, trim=round(cfg.trim * W))
        return dict(seed=seed, image=comp, mask=pm, shade=sh, scale=f, shift=[round(sy), round(sx)],
                    draft=t['image'], twin=s['image'] if s else None)

    # Steps 4b and 5: scales 1-7 of the placed draft, then the model draws again (`end` = 0: all scales).
    def redraw(p, end=0):
        b = encode(signed(p['image']))
        c = replace(draft_config(kind, depth, p['seed'], end, {**cfg.extra, **cfg.final}), sampled=(),
                    carry=(1.0 if end else cfg.carry) if move else 0.0)
        return run(target[0], target[1], c, plate_bits=b, back_image=back * p['shade'][..., None], draft_bits=b,
                   draft_mask=p['mask'], images=(image, signed(p['image'])))

    def find_parts(p):
        """Size of the parts, and how much of the source object is there."""
        x = redraw(p, 9)['extra']
        return x['field'][0].float().cpu(), x['field'][1][..., 0].float().cpu()

    log, depth = dict(kind=kind), 1
    if move:
        depth = cfg.depth or choose_depth()
    log['depth'] = depth
    tries = []
    for seed in cfg.seeds:
        p = correct(seed)
        if p is None:
            continue
        if move and cfg.parts:
            match = find_parts(p)
            size = part_size(*match)
            p = correct(seed, 1 / min(max(size, 1.0), 1.5), match)
            match = find_parts(p)
            p.update(size=size, left=part_size(*match), seen=seen_share(*match, m), cut=cut_off(p['mask'], m))
        tries.append(p)
        if not (move and cfg.parts and cfg.choose):
            break
    if not tries:                                                # no clean cutout: one plain run
        r = run(target[0], target[1], draft_config(kind, depth, cfg.seeds[0], 0, cfg.extra), plate_bits=plate_bits)
        return dict(r, log=dict(log, placed=False))
    p = max(tries, key=lambda q: (not q.get('cut', False), q.get('seen', 0.0)))
    log['tries'] = [{k: round(float(q[k]), 3) for k in ('seed', 'scale', 'size', 'left', 'seen', 'cut') if k in q}
                    for q in tries]
    log.update(seed=int(p['seed']), scale=round(p['scale'], 3), shift=p['shift'], placed=True)
    shots = dict(target=p['draft'], placed=p['image'], plate=back, **({} if p['twin'] is None else dict(twin=p['twin'])))
    shots = {k: v.clamp(0, 255).byte().numpy() for k, v in shots.items()}
    if drafts_only:
        return dict(log=log, shots=shots, mask=p['mask'], tries=tries)
    return dict(redraw(p), log=log, shots=shots, tries=tries, redraw=redraw)
