"""Copy as much of the source as the edit allows: image editing with a next-scale model, nothing trained.

One question decides every edit: how many of the 13 scales can be copied from the source?
  in place   copy 4 scales and draw the rest from the target prompt. The model scores its own picture with both
             prompts. If the edit is not clearly visible, copy 3, then 2, then 1. The score also says where the edit
             is: only that part is used, everything else keeps the pixels of the source.
  anew       only if the object must stay the same one and the edit does not show in place with 3 or more scales.
             Two quick drafts from the same noise, one per prompt: the source-prompt twin shows what the model gets
             wrong (size, place), so it can be undone. The draft that fits the prompt and still shows the same object
             is kept and wears the coat of the real one.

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
    visible: float = 32.0               # an edit with this gain is clearly visible: no need to copy fewer scales
    kept: float = 0.75                  # the finished picture must keep this share of it
    enough: float = 0.5                 # new object: keep the most faithful picture with this share of the edit
    where: float = 0.25                 # the edit is where the evidence reaches this share of its strongest places
    cover: float = 0.7                  # an edit that covers more of the mask than this is a new object: use all of it
    missed: float = 0.25                # a cutout of a new object that misses more of the evidence is not complete
    stand: float = 0.15                 # stretch a new object down to where the old one stood, by at most this share
    reach: float = 0.2                  # new colours are averaged over this share of the image width; 0 = all
    repaint: float = 20.0               # the source in its new colour must be this much more likely to be used
    away: float = 2.0                   # push away from the source prompt, for edits in place
    carry: float = 1.0                  # the same object wears its real coat
    worse: float = 20.0                 # not if that costs more of the edit than this
    # moving the object into a new pose
    shows: float = 10.0                 # below this gain a new pose does not show at all: the picture in place is kept
    stay: float = 0.75                  # not needed if the picture in place shows this share of the edit
    unlock: float = 0.18                # copy 1 scale, not 2, if that changes the shape this much more
    seeds: Sequence[int] = (0, 1, 2, 3, 4, 5)   # noise of the drafts: the best refined one is kept
    colour: float = 0.8                 # strength of the colour correction
    draft_end: int = 8                  # last scale of a draft
    smallest: float = 0.65              # a draft shows another view (only the head) and is not used, if its twin must
    larger: float = 2.0                 # shrink below `smallest`, or if its object covers `larger` times the old area
    same: float = 100.0                 # weight of "still the same object" (0..1) next to `likely` in the pick
    trim: float = 0.003                 # taken off the rim of a cutout (it is a little loose), share of width
    depth: int = 0                      # force the number of copied scales of the drafts; 0 = measure it
    extra: dict = field(default_factory=dict)   # changes to the pass settings, for ablations


# Edits in place: how many source scales are copied, most faithful first. Fewer scales allow more change, but
# below 4 the same object starts to look like another one, and below 2 the scene tears.
DEPTHS = dict(move=(4,), change=(4, 3, 2, 1), add=(3, 2, 1), replace=(3, 2, 1), background=(4, 3))
# Here the source is also copied in its new colour (new colour, old shape): only where the copied scales hold the shape.
PAINTED = dict(replace=(3,), background=(4, 3))
NEW = ('replace', 'background')             # kinds that do not have to keep their object


def draft_config(depth, seed, end, extra, body=4):
    """Pose drafts: the body is copied up to scale `body`, its surroundings only up to `depth`."""
    c = ScaleRoleConfig(look_blocks=CONTENT_BLOCKS, look_position=0.4, look_position_late=0.4,
                        look_background=0.0, look=0.0, look_start=6, seed=int(seed), stop_scale=end,
                        source_scales=depth, inner_scales=body, object_start=5, sampled=(3, 4, 5),
                        grow=0.35, grow_added=0.35)   # a draft can be 1.3x too large: leave room for all of it
    return replace(c, **dict(extra))


def evidence(maps, before):
    """Where is the edit? log P(target prompt) - log P(source prompt) at every place, minus the same for the source
    picture, smoothed. maps, before: [target, source; places] from `prompt_fit`. Per bit, x1000."""
    d = (maps[0] - maps[1]) - (before[0] - before[1])
    return 1000 * F.avg_pool2d(d[None, None].float(), 5, 1, 2, count_include_pad=False)[0, 0]


def edit_gain(maps, before, region, top=0.05):
    """How visible is the edit? Mean evidence of the strongest places of the region: a small new object must count."""
    inside = F.adaptive_avg_pool2d(region[None, None].float().cpu(), maps.shape[-2:])[0, 0] > 0.5
    d = evidence(maps, before)[inside]
    return float(d.sort(descending=True)[0][:max(4, int(top * d.numel()))].mean()) if d.numel() else 0.0


def snug(mask, gap=0.02, rim=0.008):
    """The given mask with small gaps closed and a soft edge just outside it: 1 inside, 0 beyond 1.5 `rim`."""
    from scipy.ndimage import distance_transform_edt as distance
    g, r = round(gap * mask.shape[-1]), max(1, round(rim * mask.shape[-1]))
    x = np.pad(mask.cpu().numpy() > 0.5, g + 1, mode='edge')
    if not x.any():
        return torch.zeros(mask.shape)
    x = distance(distance(~x) <= g) > g                          # grow by the gap, shrink by the gap
    away = distance(~x)[g + 1:-g - 1, g + 1:-g - 1]
    return torch.from_numpy(np.clip(1.5 - away / r, 0, 1)).float()


def edited_part(maps, before, mask, share, cover):
    """Soft map [H,W] of the part of the picture that is used, and how much of the mask the edit covers.
    If it covers most of the mask, the object is new and the whole mask is used."""
    e = evidence(maps, before)[None, None]
    m = F.adaptive_avg_pool2d(mask[None, None].float().cpu(), e.shape[-2:])
    v, area = e[m > 0.5].sort(descending=True)[0], snug(mask)
    top = v[:max(4, v.numel() // 4)].mean() if v.numel() else 0
    if top <= 0:                                                 # nothing speaks for the edit: no part to choose
        return area, 1.0
    on = F.max_pool2d((e > share * top).float(), 3, 1, 1)
    on = F.interpolate(on, size=mask.shape, mode='bilinear')
    covers = float((on[0, 0] * mask.cpu()).sum() / mask.sum())
    r = max(1, mask.shape[1] // 128)
    for _ in range(2):
        on = F.avg_pool2d(on, 2 * r + 1, 1, r, count_include_pad=False)
    return (area if covers > cover else area * on[0, 0]), covers


def rows_of(area):
    """First and last row of an object [H,W], without single stray pixels."""
    rows = ((area > 0.5).sum(-1) >= max(1, area.shape[-1] // 200)).nonzero()
    return (int(rows[0]), int(rows[-1])) if len(rows) else (0, -1)


def on_clean_scene(drawn, image, mask, maps, before, cutout, most=0.25, drop=0.0):
    """A new object is often smaller than the old one, and the drawing leaves a pale ghost of the old one beside it.
    Cut the new object out, guided by the evidence, and put it on the empty scene. drawn [H,W,3] 0..255.
    The drawing is kept as it is if the cutout misses more than `most` of the evidence, or if the part that would go
    differs from the empty scene more than the object does: then it is no ghost, but a missing part.
    The new object stands where the old one stood: a gap below it of up to `drop` of the old height is closed by
    stretching the object a little; its top stays, because it may touch something there."""
    grid = F.adaptive_avg_pool2d(mask[None, None].float().cpu(), maps.shape[-2:])[0, 0]
    e = evidence(maps, before).clamp(min=0) * (grid > 0.5)
    if not float(e.max()) > 0:
        return drawn, None
    seen = cutout(drawn.round().to(torch.uint8).cpu().numpy(), mask.cpu(), e / e.max())
    if seen is None:
        return drawn, None
    seen = seen.to(drawn).float()
    near = F.adaptive_max_pool2d(seen[None, None], e.shape)[0, 0].cpu()
    lost = float((e * (1 - near)).sum() / e.sum())
    if lost > most:
        return drawn, lost
    empty = ((clean_plate(image, mask).permute(1, 2, 0) + 1) * 127.5).to(drawn)
    rim = lambda x: F.avg_pool2d(F.max_pool2d(x[None, None], 7, 1, 3), 7, 1, 3, count_include_pad=False)[0, 0]
    kept, differs = rim(seen) > 0.5, (drawn - empty).abs().mean(-1)
    gone = (mask.to(drawn) > 0.5) & ~kept
    if bool(gone.any()) and float(differs[gone].mean()) > float(differs[kept].mean()):
        return drawn, lost
    (top, base), (first, last) = rows_of(mask), rows_of(seen)
    if 0 < base - last <= drop * (base - top + 1):
        both = torch.cat([drawn, seen[..., None]], -1).permute(2, 0, 1)
        long = F.interpolate(both[None, :, first:last + 1], size=(base - first + 1, both.shape[-1]), mode='bilinear')[0]
        both = torch.cat([both[:, :first], long, both[:, base + 1:]], 1).permute(1, 2, 0)
        drawn, seen = both[..., :3], (both[..., 3] > 0.5).to(drawn)
    soft = rim(seen)[..., None]
    return drawn * soft + empty * (1 - soft), lost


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


def recognised(field, conf, mask, source_mask, sure=0.3):
    """0..1: is it still the same object? (share of the source object that is found again) x (share of the edited
    object that has a sure counterpart in the source). Lost parts lower the first, invented parts the second."""
    m = F.adaptive_avg_pool2d(mask[None, None].float(), conf.shape)[0, 0] > 0.5
    return found(field, conf, source_mask, sure) * float((conf[m] > sure).float().mean()) if bool(m.any()) else 0.0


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
    """The object stays where it is. Copy as many source scales as the edit allows. Same object: stop at the first
    picture in which the edit is visible. New object: the most copied scales with `enough` of the best gain. There the
    source is copied as it is, or in the colour of a free draft (new colour, old shape) if that is clearly more likely.
    Then only the edited part is used, on the pixels of the source, and scales 8-13 are drawn again over both."""
    m = mask.to(image).float()
    real = ((image + 1) * 127.5).permute(1, 2, 0).float()
    c = ScaleRoleConfig(look_blocks=CONTENT_BLOCKS, look=0.0, look_background=0.0, grow_added=0.03,
                        object_start=99, away=cfg.away, seed=int(cfg.seeds[0]))
    recon, before, draws = {}, fit(real), {}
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

    def finish(step):
        """Only the edited part of the drawing goes on the source; then scales 8-13 are drawn again over both."""
        part, covers = edited_part(draws[step]['maps'], before, m, cfg.where, cfg.cover)
        w, drawn, lost = part.to(real)[..., None], torch.from_numpy(draws[step]['edited']).to(real), None
        if kind == 'replace' and cutout is not None:
            drawn, lost = on_clean_scene(drawn, image, m, draws[step]['maps'], before, cutout, cfg.missed,
                                         cfg.stand if covers >= cfg.cover else 0)
        joined = drawn * w + real * (1 - w)
        x = signed(joined)
        b = encode(x)

        def redraw(carry):
            r = scale_role_edit(model, vae, sched, sched, bits, source[0], target[0], m,
                                replace(c, **{**dict(source_scales=int(step[0]), away=0.0, carry=carry, keep_edit=1.5,
                                                     same_colour=25.0), **cfg.extra}),
                                retain_object=carry > 0, object_words=target[1], recon=recon['source'], plate_bits=b,
                                back_image=real, draft_bits=b, draft_mask=(part > 0.5).float(), images=(image, x))
            r['edited'] = (torch.from_numpy(r['edited']).to(real) * w + real * (1 - w)).round().byte().cpu().numpy()
            maps = fit(r['edited'])
            return dict(r, gain=edit_gain(maps, before, m), likely=likely(maps, m))

        done, notes = redraw(0.0), dict(covers=round(covers, 2))
        if kind == 'replace':
            notes.update(missed=None if lost is None else round(lost, 2))
        plain = done['likely']
        if kind not in NEW and cfg.carry > 0:                    # the same object: bring its real coat back
            worn = redraw(cfg.carry)
            notes.update(lost=round(done['gain'] - worn['gain']), carried=done['gain'] - worn['gain'] < cfg.worse)
            done = worn if notes['carried'] else done
        notes.update(final=round(done['gain']))
        done.update(likely=plain)                                # real texture is always a little unlikely: not counted
        return dict(done, notes=notes, joined=joined.round().clamp(0, 255).byte().cpu().numpy())

    if kind in PAINTED:
        free = signed(torch.from_numpy(draw(bits, 1)['edited']).to(image))
        painted = encode(recolour(image, free, m, cfg.reach))
    margin = 0.0 if kind == 'background' else cfg.repaint         # a background has no look of its own to keep
    best, done, tried = [], None, {}
    for depth in DEPTHS[kind]:
        if depth == 1 and kind in NEW and max(draws[n]['gain'] for n in best) >= cfg.visible:
            break                                                # the scene tears: only if nothing else shows the edit
        draws[f'{depth}'] = draw(bits, depth)
        if depth in PAINTED.get(kind, ()):
            draws[f'{depth}c'] = draw(painted, depth)
        best.append(max((n for n in draws if n[0] == f'{depth}'),
                        key=lambda n: draws[n]['likely'] - margin * n.endswith('c')))
        if kind not in NEW and draws[best[-1]]['gain'] >= cfg.visible:
            r = finish(best[-1])
            tried[best[-1]] = round(r['gain'])
            if r['gain'] >= cfg.kept * cfg.visible:              # finishing must not lose the edit again
                done, step = r, best[-1]
                break
    if kind in NEW:
        most = max(draws[n]['gain'] for n in best)
        step = next(n for n in best if draws[n]['gain'] >= min(cfg.enough * most, most))
    elif done is None:                                           # it never shows: do not destroy the picture for it
        step = best[0]
    log = dict(kind=kind, step=step, gain={n: round(r['gain']) for n, r in draws.items()},
               likely={n: round(r['likely']) for n, r in draws.items()})
    steps = {n: r['edited'] for n, r in draws.items()}
    if keep is not None:
        last = draws[step]
        if cutout is not None:
            scene = torch.from_numpy(last['scene']).to(real)
            last = dict(last, edited=put_back(no_double(scene, (m < 0.5).float(), cutout)))
        return dict(last, log=log, steps=steps)
    done = done or finish(step)
    log.update(done.pop('notes'), tried=tried)
    return dict(done, shown=step in tried and done['gain'] >= cfg.kept * cfg.visible, log=log,
                steps=dict(steps, joined=done['joined']))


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
    if kind in NEW or (kind != 'move' and still['shown'] and int(still['log']['step'][0]) >= 3):
        return still                                             # 3 or more copied scales: the same object for sure
    moved = edit_by_moving(model, vae, sched, image, bits, source, target, mask, kind, cutout, cfg, encode, fit)
    if moved['edited'] is None or moved['gain'] < cfg.shows or (kind != 'move' and moved['cut']):
        stay = True
    elif kind == 'move' or not still['shown']:                   # a small change (closed eyes) already shows in place
        stay = still['gain'] >= cfg.stay * moved['gain']
    else:                                                        # shown in place, but maybe by another object
        stay = still['likely'] >= moved['likely'] + cfg.same * moved['same']
    log = dict(moved['log'], kind=kind, placed=not stay, still=still['log'], gain_still=round(still['gain']),
               likely=round(moved.get('likely', 0)), likely_still=round(still['likely']))
    return dict(still if stay else moved, log=log, steps=still['steps'], shots=moved['shots'], tries=moved['tries'])


def edit_by_moving(model, vae, sched, image, bits, source, target, mask, kind, cutout, cfg, encode, fit):
    """The same object drawn anew: draft it, undo what the model gets wrong, refine, carry the real coat over."""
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
    def draft(which, depth, seed, body=4):
        if (which, depth, seed, body) not in cache:
            text, words = target if which == 'target' else source
            r = run(text, words, draft_config(depth, seed, cfg.draft_end, cfg.extra, body), plate_bits=plate_bits,
                    cutout=cutout, back_image=back)
            x = r['extra']
            cache[which, depth, seed, body] = None if x['sharp'] is None else dict(
                image=torch.from_numpy(r['edited']).float(), mask=whole(x['sharp'].float().cpu(), m),
                shade=x['shade'].float().cpu())
        return cache[which, depth, seed, body]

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
    def correct(depth, seed, body, size=1.0, match=None):
        t, s = draft('target', depth, seed, body), draft('source', depth, seed, body)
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
        return dict(depth=depth, seed=seed, body=body, image=comp, mask=pm, shade=sh, scale=f,
                    shift=[round(sy), round(sx)], draft=t['image'], twin=s['image'])

    # Scales 1-7 of the placed draft, then the model draws again (`end` = 0: all scales).
    def redraw(p, end=0, carry=0.0):
        b = encode(signed(p['image']))
        c = replace(draft_config(p['depth'], p['seed'], end, cfg.extra, p['body']), sampled=(), carry=carry)
        return run(target[0], target[1], c, plate_bits=b, back_image=back * p['shade'][..., None], draft_bits=b,
                   draft_mask=p['mask'], images=(image, signed(p['image'])))

    def find_parts(p):
        x = redraw(p, 9, carry=1.0)['extra']
        return x['field'][0].float().cpu(), x['field'][1][..., 0].float().cpu()

    # Step 5: the same parts must have the same size as in the source, and stay where they were.
    if kind == 'move':
        log['depth'] = cfg.depth or choose_depth()
        drafts = [(log['depth'], k) for k in cfg.seeds]
    else:                                                        # the outline says nothing about a crack or a rider
        drafts = [(d, k) for d in ((cfg.depth,) if cfg.depth else (2, 1)) for k in cfg.seeds[:3]]
    before = fit(real)

    def attempt(body):
        tries = []
        for depth, seed in drafts:
            if (p := correct(depth, seed, body)) is None:
                continue
            match = find_parts(p)
            size, same = part_size(*match), recognised(*match, p['mask'], m)
            p = correct(depth, seed, body, 1 / min(max(size, 1.0), 1.5), match)
            p.update(size=size, cut=cut_off(p['mask'], m) or cut_off(draft('target', depth, seed, body)['mask'], m))
            p.update(region=torch.maximum(m, p['mask']), same=same, area=float(p['mask'].sum() / m.sum()))
            if p['area'] >= cfg.larger:                          # a close-up
                continue
            # Step 6: refine every draft and score it.
            p['done'] = redraw(p)
            maps = fit(p['done']['edited'])
            p.update(gain=edit_gain(maps, before, p['region']), likely=likely(maps, p['region']))
            tries.append(p)
        return tries

    # If no draft shows the new pose, the copied body blocks it: copy 2 instead of 4 scales of the body, and use the
    # whole drafts that show it now. If there is still none, the object stays as it is.
    tries, clear = attempt(4), cfg.kept * cfg.visible
    pool = tries
    if kind == 'move' and not any(p['gain'] >= clear for p in tries):
        free = attempt(2)
        tries, pool = tries + free, [p for p in free if p['gain'] >= clear and not p['cut']]
    log['tries'] = [{k: round(float(q[k]), 3) for k in ('depth', 'seed', 'body', 'scale', 'size', 'area', 'same', 'cut',
                                                        'likely', 'gain')} for q in tries]
    if not pool:                                                 # no clean cutout, or the pose does not show
        return dict(edited=None, gain=0.0, log=log, shots={}, tries=tries)
    # The best picture fits the target prompt and still shows the same object.
    p = max(pool, key=lambda q: (not q['cut'], q['likely'] + cfg.same * q['same']))

    # Step 7: the real coat, unless the edit suffers from it.
    if cfg.carry > 0:
        worn = redraw(p, carry=cfg.carry)
        lost = p['gain'] - edit_gain(fit(worn['edited']), before, p['region'])
        log.update(lost=round(lost), carried=lost < cfg.worse)
        p['done'] = worn if lost < cfg.worse else p['done']
    log.update(depth=p['depth'], seed=int(p['seed']), body=p['body'], scale=round(p['scale'], 3), shift=p['shift'],
               gain=round(p['gain']))
    shots = {k: v.clamp(0, 255).byte().numpy()
             for k, v in dict(target=p['draft'], twin=p['twin'], placed=p['image'], plate=back).items()}
    return dict(p['done'], gain=p['gain'], likely=p['likely'], same=p['same'], cut=p['cut'], log=log,
                shots=shots, tries=tries)
