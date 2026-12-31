"""
edit11: carry the source object's own bits to the new pose (docs/EDIT11_TRANSPORT.md). Training-free.

    1. The baseline (edit3 + the animal's name) gives the new pose P and the new object's mask T.
    2. Each cell of T gets a source cell: Infinity's own block features of the edit row and of the source row, matched
       with a smoothness prior that starts from the box map (old object box -> new object box).
    3. The source image is warped with that map and pasted on P: the guide image G.
    4. The baseline runs again with the same seed. From scale k0 on, inside T, the bits are recomputed towards G
       (edit4_guide.guide_bits). The scales before k0 are the baseline's own, so they still decide the pose.

Difference from the guide of edit4: the map bends the object instead of stretching its box, and the bits are changed
after the pose is set (edit4: scales 3-6).
Cells are on a G x G grid; positions are (y, x) in image fractions.
"""
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from infinity.models.edit4_match import centres


class FeatureTap:
    """ca_probe hook of baseline_edit: keeps the hidden states of rows E and S at some scales and blocks."""

    def __init__(self, scales: Sequence[int], layers: Sequence[int]):
        self.scales, self.layers = set(scales), set(layers)
        self.edit, self.src = {}, {}

    def __call__(self, si, layer, blk, x):
        if si in self.scales and layer in self.layers:
            self.edit[(si, layer)] = x[0].float().clone()
            self.src[(si, layer)] = x[2].float().clone()


def grid_features(feats: Dict[Tuple[int, int], torch.Tensor], schedule, grid: Tuple[int, int],
                  inside: torch.Tensor) -> torch.Tensor:
    """[gh*gw, C*]: every recorded map resized to the grid, centred on the object (inside: bool [gh*gw]), normalised."""
    out = []
    for (si, layer), x in sorted(feats.items()):
        _, h, w = schedule[si]
        m = x.transpose(0, 1).reshape(1, -1, h, w)
        m = F.interpolate(m, size=grid, mode='bilinear', align_corners=False)[0].flatten(1).transpose(0, 1)
        out.append(F.normalize(m - m[inside].mean(0, keepdim=True), dim=-1))
    return F.normalize(torch.cat(out, -1), dim=-1)


def _smooth(field: torch.Tensor, weight: torch.Tensor, cells: torch.Tensor, grid, sigma: float) -> torch.Tensor:
    """Gaussian average of field [n, c], given at the cells, over the object; weight [n] >= 0."""
    gh, gw = grid
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=field.device).float() ** 2 / (2 * sigma ** 2))
    dense = field.new_zeros(field.shape[1] + 1, gh * gw)
    dense[:-1, cells] = (field * weight[:, None]).T
    dense[-1, cells] = weight
    x = dense.view(-1, 1, gh, gw)
    with torch.autocast(x.device.type, enabled=False):               # bf16 would round the positions
        x = F.conv2d(F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0)), k.view(1, 1, 1, -1), padding=(0, r))
    x = x.view(-1, gh * gw)[:, cells]
    return (x[:-1] / x[-1].clamp_min(1e-8)).T


def match(f_edit: torch.Tensor, f_src: torch.Tensor, t_cells: torch.Tensor, s_cells: torch.Tensor, grid,
          src_box, dst_box, sigmas: Sequence[float] = (6, 4, 3, 2, 1.5), beta: float = 8.0):
    """
    Smooth map from the new object to the source object, coarse to fine: at each step a cell takes the source cell with
    the best (similarity - beta * squared distance to the current map), then the map is averaged over its neighbours.
    beta is in 1 / (object diagonal)^2.
    :return: pos [n, 2] source position of every cell in t_cells, sim [n] cosine similarity of the chosen cell,
        cycle [n] distance, in object diagonals, between a cell and the best match of its match
    """
    p = centres(*grid, device=f_edit.device)
    pt, ps = p[t_cells], p[s_cells]
    with torch.autocast(f_edit.device.type, enabled=False):
        s = f_edit[t_cells].float() @ f_src[s_cells].float().T
    a, b = (torch.tensor(v, device=p.device, dtype=torch.float32) for v in (dst_box, src_box))
    affine = (pt - a[:2]) / (a[2:] - a[:2]).clamp_min(1e-6) * (b[2:] - b[:2]) + b[:2]
    diag = float((b[2:] - b[:2]).norm())
    offset = torch.zeros_like(affine)
    for sg in sigmas:
        d2 = torch.cdist(affine + offset, ps).div(diag) ** 2
        best = (s - beta * d2).argmax(1)
        sim = s[torch.arange(len(best), device=p.device), best]
        offset = _smooth(ps[best] - affine, sim.clamp_min(0.02), t_cells, grid, sg)
    pos = affine + offset
    near = torch.cdist(pos, ps).argmin(1)
    back = s.argmax(0)[near]
    cycle = (pt[back] - pt).norm(dim=-1) / float((a[2:] - a[:2]).norm())
    return pos, s[torch.arange(len(near), device=p.device), near], cycle


def warp_image(image: torch.Tensor, pos: torch.Tensor, t_cells: torch.Tensor, grid) -> torch.Tensor:
    """image [1, 3, H, W] sampled at the matched positions; the map is extended a little beyond the object."""
    gh, gw = grid
    H, W = image.shape[-2:]
    p = centres(gh, gw, device=image.device)
    near = torch.cdist(p, p[t_cells]).argmin(1)                     # outside the object: offset of the closest cell
    offset = (pos - p[t_cells])[near].T.view(1, 2, gh, gw)         # upsample the offset: the identity stays exact
    offset = F.interpolate(offset, size=(H, W), mode='bicubic', align_corners=False)[0]
    field = centres(H, W, device=image.device).T.view(2, H, W) + offset
    return F.grid_sample(image.float(), torch.stack((field[1], field[0]), -1)[None] * 2 - 1, mode='bilinear',
                         padding_mode='border', align_corners=False)


# ---------------------------------------------------------------------------------------------- tone and detail

def masked_blur(x: torch.Tensor, m: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of [1, c, H, W] that reads only the pixels of m [H, W] (computed at 1/4 resolution)."""
    H, W = x.shape[-2:]
    m = m.float()[None, None]
    a, b = (F.interpolate(t, scale_factor=0.25, mode='area') for t in (x.float() * m, m))
    sg = sigma / 4
    r = max(1, int(3 * sg))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device).float() ** 2 / (2 * sg ** 2))
    k = k / k.sum()

    def blur(t):
        c = t.shape[1]
        t = F.conv2d(t, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(r, 0), groups=c)
        return F.conv2d(t, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, r), groups=c)
    with torch.autocast(x.device.type, enabled=False):
        return F.interpolate(blur(a) / blur(b).clamp_min(1e-4), size=(H, W), mode='bilinear', align_corners=False)


def tone_transfer(pose: torch.Tensor, warped: torch.Tensor, obj: torch.Tensor, sigma: float) -> torch.Tensor:
    """The new pose's own structure with the source object's local colour: pose + blur(warped) - blur(pose)."""
    return (pose.float() + masked_blur(warped, obj, sigma) - masked_blur(pose, obj, sigma)).clamp(-1, 1)


def confidence(sim: torch.Tensor, cycle: torch.Tensor, t_cells: torch.Tensor, grid, size, lo: float,
               hi: float, max_cycle: float = 0.12) -> torch.Tensor:
    """[H, W] in 0..1: where the source's detail may replace the pose's: similar features (0 at lo, 1 at hi) whose
    match leads back to the same place; smoothed over neighbouring cells."""
    c = ((sim - lo) / (hi - lo)).clamp(0, 1) * (cycle < max_cycle).float()
    c = _smooth(c[:, None], torch.ones_like(c), t_cells, grid, 1.5)[:, 0]
    out = c.new_zeros(grid[0] * grid[1])
    out[t_cells] = c
    return F.interpolate(out.view(1, 1, *grid), size=size, mode='bilinear', align_corners=False)[0, 0]


# ---------------------------------------------------------------------------------------------- where the pose is

def pose_map(rec_pose: List[dict], rec_plain: List[dict], size) -> torch.Tensor:
    """[H, W]: how much the pose word changes the bits Infinity predicts for the new image: KL(with the pose word ||
    without it) per token, each scale divided by its mean, averaged. Both records are teacher-forced on that image."""
    acc = 0.0
    for a, b in zip(rec_pose, rec_plain):
        za, zb = a['z_tgt'].float(), b['z_tgt'].float()
        p = za.sigmoid()
        kl = (p * (F.logsigmoid(za) - F.logsigmoid(zb)) + (1 - p) * (F.logsigmoid(-za) - F.logsigmoid(-zb))).mean(-1)
        kl = kl.view(1, 1, *a['hw'])
        acc = acc + F.interpolate(kl / kl.mean().clamp_min(1e-8), size=size, mode='bilinear', align_corners=False)
    return acc[0, 0] / len(rec_pose)


def pose_gate(heat: torch.Tensor, obj: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """[H, W] in 0..1: 1 = pose-neutral, take the source's detail; 0 = pose-bearing, keep the new pose's structure.
    lo / hi: quantiles of the heat over the object."""
    v = heat[obj > 0][::16]
    a, b = torch.quantile(v, lo), torch.quantile(v, hi)
    return 1 - ((heat - a) / (b - a).clamp_min(1e-8)).clamp(0, 1)


# ---------------------------------------------------------------------------------------------- target in the latent

def latent_target(f_pose: torch.Tensor, f_src: torch.Tensor, pos: torch.Tensor, t_cells: torch.Tensor, grid,
                  core: torch.Tensor, sigma: float, conf: torch.Tensor = None) -> torch.Tensor:
    """Target latent [1, d, 1, gh, gw] without any composed image: the pose pass's latent with the low frequencies of
    the source's latent, moved by the map; conf [gh, gw] (0..1) = where the source's latent is taken whole.
    core [gh, gw]: share of the object in every cell; sigma in cells."""
    a = f_pose[:, :, 0].float()
    b = warp_image(f_src[:, :, 0].float(), pos, t_cells, grid)
    gh, gw = grid
    # the blur reads object cells only, or the background would leak into the object
    cells = (core.flatten() > 0.5).nonzero(as_tuple=True)[0]
    w = torch.ones(len(cells), device=a.device)
    diff = (b - a)[0].flatten(1).T[cells]
    low = torch.zeros(gh * gw, a.shape[1], device=a.device)
    low[cells] = _smooth(diff.contiguous(), w, cells, grid, sigma)
    near = torch.cdist(centres(gh, gw, device=a.device), centres(gh, gw, device=a.device)[cells]).argmin(1)
    low = low[cells][near].T.view(1, -1, gh, gw)                     # rim cells: the closest object cell
    out = a + low
    if conf is not None:
        out = conf.float() * b + (1 - conf.float()) * out
    return out[:, :, None]


# ---------------------------------------------------------------------------------------------- the head (edit13)

def part_region(maps: torch.Tensor, cells: torch.Tensor, grid, part: int = 0, rel: float = 0.35,
                margin: float = 0.0, sigma: float = 1.0) -> torch.Tensor:
    """bool [gh*gw]: object cells where word `part` wins over the other words (maps [words, gh, gw] standardised over
    the object), connected to its peak. rel: least height, as a fraction of the way from the object's median to it."""
    import cv2
    v = maps.flatten(1)[:, cells].float()
    v = _smooth(((v - v.mean(1, keepdim=True)) / v.std(1, keepdim=True).clamp_min(1e-6)).T,
                torch.ones(len(cells), device=v.device), cells, grid, sigma)
    own = v[:, part]
    other = torch.cat((v[:, :part], v[:, part + 1:]), 1).amax(1)
    ok = (own - other > margin) & (own > own.median() + rel * (own.max() - own.median()))
    m = torch.zeros(grid[0] * grid[1], dtype=torch.bool, device=maps.device)
    m[cells[ok]] = True
    _, lab = cv2.connectedComponents(m.view(*grid).cpu().numpy().astype('uint8'), connectivity=4)
    lab = torch.from_numpy(lab).to(maps.device).flatten()
    peak = cells[torch.where(ok, own, own.min() - 1).argmax()]
    return m & (lab == lab[peak])


def fit_part(f_edit: torch.Tensor, f_src: torch.Tensor, t: torch.Tensor, s: torch.Tensor, t_cells: torch.Tensor,
             s_cells: torch.Tensor, grid, iters: int = 30, slack: float = 1.2):
    """One similarity, mirrored or not, that carries the part's cells t of the new object to its cells s of the source:
    feature matches inside the part, both directions, robust least squares.
    Mirrored when the part changed side of the object (t_cells / s_cells: the whole objects). The scale stays within
    slack of the objects' size ratio: the same animal at the same distance, and the word's region may be loose.
    -> field [gh*gw, 2] (source position of every grid cell), dict(mirror, scale, angle in degrees, error in cells)"""
    unit = torch.tensor(grid, device=f_edit.device, dtype=torch.float32)
    x = centres(*grid, device=f_edit.device) * unit
    side = lambda part, whole: float(x[part][:, 1].mean() - x[whole][:, 1].mean())
    mirror = side(t, t_cells) * side(s, s_cells) < 0
    with torch.autocast(f_edit.device.type, enabled=False):
        sim = f_edit[t].float() @ f_src[s].float().T
        fwd, bwd = sim.argmax(1), sim.argmax(0)
        p = torch.cat((x[t], x[t[bwd]])) * torch.tensor([1., -1. if mirror else 1.], device=x.device)
        q = torch.cat((x[s[fwd]], x[s]))
        w = w0 = torch.cat((sim.amax(1), sim.amax(0))).clamp_min(1e-3)
        size = (len(s_cells) / len(t_cells)) ** 0.5
        for _ in range(iters):
            ww = w / w.sum()
            mp, mq = ww @ p, ww @ q
            a0, b0 = p - mp, q - mq
            a = (ww * (a0 * b0).sum(-1)).sum()
            b = (ww * (a0[:, 0] * b0[:, 1] - a0[:, 1] * b0[:, 0])).sum()
            n = (a ** 2 + b ** 2).sqrt().clamp_min(1e-6)
            k = (n / (ww * (a0 ** 2).sum(-1)).sum().clamp_min(1e-6)).clamp(size / slack, size * slack)
            rot = torch.stack((torch.stack((a, b)), torch.stack((-b, a)))) / n * k
            r = (a0 @ rot + mq - q).norm(dim=-1)
            w = w0 / (1 + (r / 2.0) ** 2)
        field = ((x * torch.tensor([1., -1. if mirror else 1.], device=x.device) - mp) @ rot + mq) / unit
        err = float((w0 * r.clamp_max(6)).sum() / w0.sum())
    return field, dict(mirror=mirror, scale=1 / float(k), angle=float(torch.rad2deg(torch.atan2(b, a))), error=err)


def grow_cells(m: torch.Tensor, grid, r: int) -> torch.Tensor:
    """bool [gh*gw] grown by r cells."""
    return F.max_pool2d(m.view(1, 1, *grid).float(), 2 * r + 1, 1, r).flatten() > 0


def part_target(inner: torch.Tensor, f_part: torch.Tensor, f_bg: torch.Tensor, src_mask: torch.Tensor,
                field: torch.Tensor, new_part: torch.Tensor, src_part: torch.Tensor, core: torch.Tensor, grid,
                grow: int = 4, rim: int = 2):
    """Target latent with the source's part (head) placed as it is on the new object.
    inner [1, d, 1, gh, gw]: target of the rest of the object; f_part: latent of the source IMAGE moved by field (the
    latent itself does not survive a mirror or a large turn); field: fit_part; new_part / src_part: part_region
    (bool [gh*gw]); src_mask [1, 1, H, W]; core [gh, gw]: the new object.
    Around the part the whole source object under the same motion is used, so the neck comes with the head. What the new
    part covers and the placed one does not becomes background.
    -> latent, region [gh, gw] the bits may change, zone [gh, gw] (0..1) of the part, placed [1, 1, H, W] its mask"""
    every = torch.arange(grid[0] * grid[1], device=field.device)
    inside = ((field > 0) & (field < 1)).all(-1).float().view(1, 1, *grid)
    size = src_mask.shape[-2:]
    up = lambda t: F.interpolate(t, size=size, mode='bilinear', align_corners=False)
    obj = warp_image(src_mask.float(), field, every, grid) * up(inside)
    near = up(grow_cells(src_part, grid, grow).view(1, 1, *grid).float())
    placed = ((obj * warp_image(near, field, every, grid)) > 0.5).float()
    down = lambda t: F.interpolate(t, size=grid, mode='area')[0, 0]
    zone = grow_cells((down(placed).flatten() > 0) | new_part, grid, rim + 1).float()   # its soft edge lies outside the rim
    zone = F.avg_pool2d(zone.view(1, 1, *grid), 3, 1, 1, count_include_pad=False)[0, 0]
    # the placed part is taken with a rim of its own surroundings: the decoder reads the neighbouring cells, and an ear
    # tip or a beak (about one cell wide) next to foreign cells is lost
    hit, old = down((obj > 0.5).float()) > 0.02, new_part.view(*grid)
    m = (hit | (grow_cells(hit.flatten(), grid, rim).view(*grid) & ((core <= 0.25) | old))).float()   # not over the body
    old = old.float()
    part = f_part[:, :, 0].float()
    rest = old * f_bg[:, :, 0].float() + (1 - old) * inner[:, :, 0].float()
    out = zone * (m * part + (1 - m) * rest) + (1 - zone) * inner[:, :, 0].float()
    return out[:, :, None], torch.maximum(core.float(), (zone > 0.2).float()), zone, placed
