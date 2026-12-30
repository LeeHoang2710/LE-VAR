"""Copy as much of the source as the edit allows: image editing with a next-scale model, nothing trained.

One question decides every edit: how many of the 13 scales can be copied from the source?
  in place   copy 4, 3 or 2 scales and draw the rest from the target prompt. The model scores its own pictures with
             both prompts, and the one with the most copied scales that shows enough of the edit is kept.
  by moving  only for a new pose that does not show in place. Two quick drafts from the same noise, one per prompt:
             the source-prompt twin shows what the model gets wrong (size, place), so it can be undone. The placed
             draft is refined and wears the coat of the real object.

See docs/TWIN_EDIT.md. Target images are never an input.
"""
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from infinity.models.clean_plate import clean_plate
from infinity.models.object_cutout import whole
from infinity.models.object_place import box_of, match_colour, place
from infinity.models.scale_role_editor import ScaleRoleConfig, prompt_fit, scale_role_edit

CONTENT_BLOCKS = (5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18)


@dataclass
class TwinConfig:
    enough: float = 0.5                 # new object: keep the most faithful picture with this share of the edit
    enough_same: float = 0.3            # the same where the object must stay itself (change, add)
    reach: float = 0.2                  # new colours are averaged over this share of the image width; 0 = all
    repaint: float = 20.0               # the source in its new colour must be this much more likely to be used
    away: float = 2.0                   # push away from the source prompt, for edits in place
    carry: float = 1.0                  # the same object wears its real coat
    worse: float = 15.0                 # not if that costs more of the edit than this
    # moving the object into a new pose
    stay: float = 0.75                  # not needed if the picture in place shows this share of the edit
    unlock: float = 0.18                # copy 1 scale, not 2, if that changes the shape this much more
    seeds: Sequence[int] = (0, 1, 2, 3, 4, 5)   # noise of the drafts: the best placed draft is refined
    colour: float = 0.8                 # strength of the colour correction
    draft_end: int = 8                  # last scale of a draft
    smallest: float = 0.65              # a draft shows another view (only the head) and is not used, if its twin must
    larger: float = 2.0                 # shrink below `smallest`, or if its object covers `larger` times the old area
    trim: float = 0.003                 # taken off the rim of a cutout (it is a little loose), share of width
    depth: int = 0                      # force the number of copied scales of the drafts; 0 = measure it
    extra: dict = field(default_factory=dict)   # changes to the pass settings, for ablations


# Edits in place: how many source scales are copied, most faithful first. Fewer scales allow more change, but
# below 4 the same object starts to look like another one, and below 2 the scene tears.
# c: the source is copied in its new colour (new colour, old shape), so only where the copied scales hold the shape.
STEPS = dict(move=('4',), change=('4', '3'), add=('3', '2'), replace=('3', '3c', '2'),
             background=('4', '4c', '3', '3c'))
NEW = ('replace', 'background')             # kinds that do not have to keep their object


def draft_config(depth, seed, end, extra):
    """Pose drafts: the body is copied up to scale 4, its surroundings only up to `depth`."""
    c = ScaleRoleConfig(look_blocks=CONTENT_BLOCKS, look_position=0.4, look_position_late=0.4,
                        look_background=0.0, look=0.0, look_start=6, seed=int(seed), stop_scale=end,
                        source_scales=depth, inner_scales=4, object_start=5, sampled=(3, 4, 5),
                        grow=0.35, grow_added=0.35)   # a draft can be 1.3x too large: leave room for all of it
    return replace(c, **dict(extra))


def edit_gain(maps, before, region, top=0.25):
    """How much of the edit does a picture show? log P(target prompt) - log P(source prompt), minus the same for the
    source picture, averaged over the strongest quarter of the region: a small new object must count.
    maps, before: [target, source; places] from `prompt_fit`. Per bit, x1000."""
    inside = F.adaptive_avg_pool2d(region[None, None].float().cpu(), maps.shape[-2:])[0, 0] > 0.5
    d = ((maps[0] - maps[1]) - (before[0] - before[1]))[inside]
    return 1000 * float(d.sort(descending=True)[0][:max(4, int(top * d.numel()))].mean()) if d.numel() else 0.0


def likely(maps, region):
    """How good is a picture of the target prompt? log P(target) + (log P(target) - log P(source))."""
    inside = F.adaptive_avg_pool2d(region[None, None].float().cpu(), maps.shape[-2:])[0, 0] > 0.5
    return 1000 * float((2 * maps[0] - maps[1])[inside].mean()) if bool(inside.any()) else 0.0


def signed(picture):
    """[H,W,3] in 0..255 -> [3,H,W] in -1..1"""
    return (picture / 127.5 - 1).permute(2, 0, 1).clamp(-1, 1)


def recolour(image, draft, mask, reach=0.0):
    """The source in the colours of the draft: new colour, old shape. image, draft: [3,H,W].
    reach: colours are averaged over this share of the image width (0 = one mean colour for the whole mask)."""
    m = mask.to(image).float()[None]
    if reach > 0:
        n = 64                                                   # a wide blur, done small
        small = lambda z: F.adaptive_avg_pool2d(z[None], n)[0]
        t = torch.arange(-n, n + 1).to(image).float()
        g = torch.exp(-t ** 2 / (2 * (reach * n) ** 2))
        blur = lambda z: F.conv2d(F.conv2d(z[:, None], g[None, None, :, None], padding=(n, 0)),
                                  g[None, None, None], padding=(0, n))[:, 0]
        shift = blur(small((draft - image) * m)) / blur(small(m)).clamp_min(1e-6)
        shift = F.interpolate(shift[None], size=image.shape[1:], mode='bilinear', align_corners=False)[0]
    else:
        shift = (((draft - image) * m).sum((1, 2)) / m.sum().clamp_min(1))[:, None, None]
    soft = F.avg_pool2d(m[None], 9, 1, 4, count_include_pad=False)[0]
    return (image + soft * shift).clamp(-1, 1)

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


def found(field, conf, mask, sure=0.3, near=1.5):
    """Share of the source object whose parts are found again in the edited picture."""
    h, w = conf.shape
    yx = torch.stack(torch.meshgrid((torch.arange(h) + 0.5) / h, (torch.arange(w) + 0.5) / w, indexing='ij'), -1)
    m, ok = F.adaptive_avg_pool2d(mask[None, None], (h, w))[0, 0] > 0.5, conf > sure
    if not bool(ok.any()) or not bool(m.any()):
        return 0.0
    return float((torch.cdist(yx[m], field[ok]).amin(1) < near / w).float().mean())


def cut_off(mask, source_mask, edge=4):
    """True if the image border cuts the object, on a side where it did not cut the source object."""
    sides = lambda z: [bool((q > 0.5).sum() > 0.01 * z.shape[0])
                       for q in (z[:edge].amax(0), z[-edge:].amax(0), z[:, :edge].amax(1), z[:, -edge:].amax(1))]
    return any(a and not b for a, b in zip(sides(mask), sides(source_mask)))


def no_double(scene, obj, cutout, grow=0.01, most=0.5):
    """A new scene is drawn with its own copy of the object, never exactly where the real one stands. Fill what
    would stick out behind the real object with scene. scene [H,W,3] 0..255; obj [H,W] 0/1, the real object."""
    W = obj.shape[1]
    wide = lambda z, share: F.max_pool2d(z[None, None], 2 * (r := max(3, round(share * W))) + 1, 1, r)[0, 0]
    seen = cutout(scene.round().to(torch.uint8).cpu().numpy(), wide(obj, 0.04).cpu(), obj.cpu())
    if seen is None:
        return scene
    seen = seen.to(obj)
    out = seen * (1 - obj)
    if not 0 < float(out.sum()) < most * float(obj.sum()):       # nothing, or not this object
        return scene
    fill = clean_plate(signed(scene).to(obj), torch.maximum(seen, obj))
    fill = ((fill.permute(1, 2, 0) + 1) * 127.5).to(scene)
    soft = F.avg_pool2d(wide(out, grow)[None, None], 5, 1, 2, count_include_pad=False)[0, 0].to(scene)[..., None]
    return scene * (1 - soft) + fill * soft


def edit_in_place(model, vae, sched, image, bits, source, target, mask, kind, cfg, encode, fit, cutout=None):
    """The object stays where it is. Copy as many source scales as the edit allows: the picture with the most copied
    scales that still shows `enough` of the edit wins. At each depth the source is copied as it is, or in the colour
    of a free draft (new colour, old shape) if the model finds that clearly more likely."""
    m = mask.to(image).float()
    real = ((image + 1) * 127.5).permute(1, 2, 0).float()
    c = ScaleRoleConfig(look_blocks=CONTENT_BLOCKS, look=0.0, look_background=0.0, grow_added=0.03,
                        object_start=99, away=cfg.away, seed=int(cfg.seeds[0]))
    recon, before = {}, fit(real)
    keep = None
    if kind == 'background':                                     # the object goes back on top, untouched
        keep = -F.max_pool2d((m - 1)[None, None], 5, 1, 2)
        for _ in range(2):                                       # masks are often coarse: no steps along the rim
            keep = F.avg_pool2d(keep, 7, 1, 3, count_include_pad=False)
        keep = keep[0, 0][..., None]

    def put_back(scene):
        x = torch.as_tensor(scene).to(real) * (1 - keep) + real * keep
        return x.round().clamp(0, 255).to(torch.uint8).cpu().numpy()

    def draw(b, scales):
        r = scale_role_edit(model, vae, sched, sched, b, source[0], target[0], m,
                            replace(c, **{**cfg.extra, 'source_scales': scales}), retain_object=False,
                            object_words=target[1], recon=recon.get('source'))
        recon.setdefault('source', torch.from_numpy(r['recon']))
        if keep is not None:
            r['scene'], r['edited'] = r['edited'], put_back(r['edited'])
        r['maps'] = fit(r['edited'])
        r['likely'], r['gain'] = likely(r['maps'], m), edit_gain(r['maps'], before, m)
        return r

    painted = None
    if any(n.endswith('c') for n in STEPS[kind]):
        free = signed(torch.from_numpy(draw(bits, 1)['edited']).to(image))
        painted = encode(recolour(image, free, m, cfg.reach))
    draws = {n: draw(painted if n.endswith('c') else bits, int(n[0])) for n in STEPS[kind]}
    margin = 0.0 if kind == 'background' else cfg.repaint         # a background has no look of its own to keep
    best = [max((n for n in draws if n[0] == depth), key=lambda n: draws[n]['likely'] - margin * n.endswith('c'))
            for depth in sorted({n[0] for n in draws}, reverse=True)]
    share = cfg.enough if kind in NEW else cfg.enough_same
    most = max(draws[n]['gain'] for n in best)
    step = next(n for n in best if draws[n]['gain'] >= min(share * most, most))
    log = dict(kind=kind, step=step, gain={n: round(r['gain']) for n, r in draws.items()},
               likely={n: round(r['likely']) for n, r in draws.items()})
    last, steps = draws[step], {n: r['edited'] for n, r in draws.items()}
    if keep is not None and cutout is not None:
        scene = torch.from_numpy(last['scene']).to(real)
        last = dict(last, edited=put_back(no_double(scene, (m < 0.5).float(), cutout)))
    if kind not in NEW and cfg.carry > 0:                 # the same object: bring its real coat back
        picture = torch.from_numpy(last['edited']).float()
        x = signed(picture)
        b = encode(x)
        worn = scale_role_edit(model, vae, sched, sched, bits, source[0], target[0], m,
                               replace(c, **{**dict(source_scales=int(step), away=0.0, carry=cfg.carry, keep_edit=1.5,
                                                    same_colour=25.0), **cfg.extra}),
                               retain_object=True, object_words=target[1], recon=recon['source'], plate_bits=b,
                               back_image=picture, draft_bits=b, draft_mask=m, images=(image, x))
        maps = fit(worn['edited'])
        gain = edit_gain(maps, before, m)
        log.update(lost=round(last['gain'] - gain), carried=last['gain'] - gain < cfg.worse)
        if log['carried']:
            last = dict(worn, gain=gain, likely=likely(maps, m))
    return dict(last, log=log, steps=steps)


@torch.no_grad()
def twin_edit(model, vae, sched, image, source, target, mask, *, kind, cutout, cfg=TwinConfig()):
    """image [3,H,W] in [-1,1]; mask [H,W]. source, target: (text features, object word positions).
    kind: 'move' (same object, new pose), 'change' (same object, new look), 'add', 'replace' or 'background'.
    Returns dict(edited, log, ...)."""
    encode = lambda x: vae.encode(x[None].to(image.device), scale_schedule=sched)[3]

    def fit(picture):
        """How likely is each place of a finished picture (0..255, [H,W,3]) under the target and the source prompt?"""
        x = signed(torch.as_tensor(picture).float()).to(image.device)
        return prompt_fit(model, vae, sched, encode(x), [target[0], source[0]]).cpu()

    bits = encode(image)
    still = edit_in_place(model, vae, sched, image, bits, source, target, mask, kind, cfg, encode, fit, cutout)
    if kind != 'move':
        return still
    moved = edit_by_moving(model, vae, sched, image, bits, source, target, mask, cutout, cfg, encode, fit)
    # Was it needed to move the object at all? A small change (closed eyes) already shows in place.
    stay = moved['edited'] is None or still['gain'] >= min(cfg.stay * moved['gain'], moved['gain'])
    log = dict(moved['log'], kind=kind, placed=not stay, gain_still=round(still['gain']),
               likely=round(moved.get('likely', 0)), likely_still=round(still['likely']))
    return dict(still if stay else moved, log=log, steps=still['steps'], shots=moved['shots'], tries=moved['tries'])


def edit_by_moving(model, vae, sched, image, bits, source, target, mask, cutout, cfg, encode, fit):
    """New pose of the same object: draft it, undo what the model gets wrong, refine, carry the real coat over."""
    cache, log = {}, {}

    def run(text, words, c, **k):
        r = scale_role_edit(model, vae, sched, sched, bits, source[0], text, mask, c, retain_object=True,
                            object_words=words, recon=cache.get('recon'), **k)
        cache.setdefault('recon', torch.from_numpy(r['recon']))
        return r

    # Step 1: the picture without the object.
    plate = clean_plate(image, mask)
    plate_bits, back = encode(plate), ((plate.permute(1, 2, 0) + 1) * 127.5).float().cpu()
    real, m = ((image + 1) * 127.5).permute(1, 2, 0).float().cpu(), mask.float().cpu()
    ground, W = box_of(m)[2], m.shape[1]

    # Step 2: drafts, scales 1-8.
    def draft(which, depth, seed):
        if (which, depth, seed) not in cache:
            text, words = target if which == 'target' else source
            r = run(text, words, draft_config(depth, seed, cfg.draft_end, cfg.extra), plate_bits=plate_bits,
                    cutout=cutout, back_image=back)
            x = r['extra']
            cache[which, depth, seed] = None if x['sharp'] is None else dict(
                image=torch.from_numpy(r['edited']).float(), mask=whole(x['sharp'].float().cpu(), m),
                shade=x['shade'].float().cpu())
        return cache[which, depth, seed]

    # Step 3: how many source scales to copy? Two keep the object best. One is needed when two block the
    # edit: then the target draft leaves the old outline much more than its twin does.
    def choose_depth():
        left = {}
        for d in (2, 1):
            v = [align(b['mask'], m, overlap=True) - align(a['mask'], m, overlap=True)
                 for k in cfg.seeds[:3] if (a := draft('target', d, k)) and (b := draft('source', d, k))]
            left[d] = float(np.mean(v)) if v else 0.0
        log['change'] = {d: round(v, 3) for d, v in left.items()}
        return 1 if left[1] - left[2] > cfg.unlock else 2

    # Step 4: undo what the model got wrong, measured on the twin.
    def correct(seed, size=1.0, match=None):
        t, s = draft('target', depth, seed), draft('source', depth, seed)
        if t is None or s is None:
            return None
        f, sy, sx = align(s['mask'], m)
        if f < cfg.smallest:
            return None
        y0, x0, y1, x1 = box_of(t['mask'])
        foot, centre, f = f * y1 + sy, f * (x0 + x1) / 2 + sx, f * size
        if match is not None:
            centre += W * stay_shift(*match, centre / W, 1 / size)
        foot = min(foot, ground)                                 # nothing sinks below the old ground line
        drawn = match_colour(t['image'], t['mask'], real, m, cfg.colour)
        comp, pm, sh = place(drawn, t['mask'], t['shade'], back, f, foot, centre, trim=round(cfg.trim * W))
        return dict(seed=seed, image=comp, mask=pm, shade=sh, scale=f, shift=[round(sy), round(sx)],
                    draft=t['image'], twin=s['image'])

    # Scales 1-7 of the placed draft, then the model draws again (`end` = 0: all scales).
    def redraw(p, end=0, carry=0.0):
        b = encode(signed(p['image']))
        c = replace(draft_config(depth, p['seed'], end, cfg.extra), sampled=(), carry=carry)
        return run(target[0], target[1], c, plate_bits=b, back_image=back * p['shade'][..., None], draft_bits=b,
                   draft_mask=p['mask'], images=(image, signed(p['image'])))

    def find_parts(p):
        x = redraw(p, 9, carry=1.0)['extra']
        return x['field'][0].float().cpu(), x['field'][1][..., 0].float().cpu()

    # Step 5: the same parts must have the same size as in the source, and stay where they were.
    depth = log['depth'] = cfg.depth or choose_depth()
    tries = []
    for seed in cfg.seeds:
        if (p := correct(seed)) is None:
            continue
        match = find_parts(p)
        size = part_size(*match)
        p = correct(seed, 1 / min(max(size, 1.0), 1.5), match)
        p.update(size=size, cut=cut_off(p['mask'], m) or cut_off(draft('target', depth, seed)['mask'], m))
        p.update(region=torch.maximum(m, p['mask']), found=found(*match, m),
                 area=float(p['mask'].sum() / m.sum()))
        p.update(likely=likely(fit(p['image'].clamp(0, 255)), p['region']))
        if p['area'] < cfg.larger:                               # else a close-up
            tries.append(p)
    if not tries:                                                # no clean cutout
        return dict(edited=None, gain=0.0, log=log, shots={}, tries=[])
    # Step 6: of all placed drafts, the model keeps the one it finds most likely.
    p = max(tries, key=lambda q: (not q['cut'], q['likely']))
    log['tries'] = [{k: round(float(q[k]), 3) for k in ('seed', 'scale', 'size', 'area', 'found', 'cut', 'likely')}
                    for q in tries]

    # Step 7: refine it, plain and with the real coat. The coat goes if the edit suffers from it.
    before, last = fit(real), redraw(p)
    maps = fit(last['edited'])
    gain, sure = edit_gain(maps, before, p['region']), likely(maps, p['region'])
    if cfg.carry > 0:
        worn = redraw(p, carry=cfg.carry)
        lost = gain - edit_gain(fit(worn['edited']), before, p['region'])
        log.update(lost=round(lost), carried=lost < cfg.worse)
        last = worn if lost < cfg.worse else last
    log.update(seed=int(p['seed']), scale=round(p['scale'], 3), shift=p['shift'], gain=round(gain))
    shots = {k: v.clamp(0, 255).byte().numpy()
             for k, v in dict(target=p['draft'], twin=p['twin'], placed=p['image'], plate=back).items()}
    return dict(last, gain=gain, likely=sure, log=log, shots=shots, tries=tries)
