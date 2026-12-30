"""Remove an object from an image by copying patches of the same image (no learned model).

Coarse-to-fine patch voting: every masked patch looks for its nearest fully known patch, masked pixels
become the average of the patches that cover them. That average is too smooth for grass or fur, so the
full-size image is tiled with large blocks of real pixels that agree with it and with their neighbours.
"""
import torch
import torch.nn.functional as F


def _patches(x, p):
    return F.unfold(F.pad(x[None], [p // 2] * 4, mode='replicate'), p)[0].T      # [HW, C p p]


def _nearest(query, bank, chunk=2048):
    out, norm = [], (bank ** 2).sum(1)
    for q in query.split(chunk):
        out.append((norm[None] - 2 * q @ bank.T).argmin(1))
    return torch.cat(out)


def _quilt(image, hole, guide, gen, block=0.06, candidates=6000):
    """Fill the hole with blocks of real pixels. guide: the smooth coarse solution, same size."""
    H, W = hole.shape
    dev, q = image.device, 4                                      # blocks are compared at 1/4 size
    b = max(4 * q, int(round(block * W / (2 * q))) * 2 * q)
    ph, pw = -H % q, -W % q
    pad = lambda z: F.pad(z[None], (0, pw, 0, ph), mode='replicate')[0]
    out, gd, hl = pad(image).clone(), pad(guide), pad(hole[None])[0]
    HH, WW = hl.shape
    down = lambda z: F.avg_pool2d(z[None], q)[0]
    small, small_g, n = down(out), down(gd), b // q
    ok = F.max_pool2d(hl[None, None], b, q)[0, 0] == 0             # block starts without a hole pixel
    pos = ok.nonzero()
    if pos.shape[0] == 0:
        return guide
    pos = pos[torch.randperm(pos.shape[0], generator=gen)[:candidates].to(dev)]
    bank = torch.stack([small[:, y:y + n, x:x + n] for y, x in pos.tolist()])
    blur = lambda z: F.adaptive_avg_pool2d(z, 3)
    bank_low = blur(bank)
    used = torch.zeros(pos.shape[0], device=dev)
    ready = (down(hl[None])[0] == 0).float()                       # cells that hold final pixels
    ramp = torch.minimum(torch.arange(b) + 1, b - torch.arange(b)).float().to(dev) / (b / 2)
    win = (ramp[:, None] * ramp[None]) ** 3                        # steep: narrow seams, little blur
    acc, ws = torch.zeros_like(out), torch.zeros(HH, WW, device=dev)
    known = (hl == 0).float()
    for ty in range(0, HH - b + q, b // 2):
        for tx in range(0, WW - b + q, b // 2):
            ty_, tx_ = min(ty, HH - b) // q * q, min(tx, WW - b) // q * q
            if not bool(hl[ty_:ty_ + b, tx_:tx_ + b].any()):
                continue
            cy, cx = ty_ // q, tx_ // q
            r = ready[cy:cy + n, cx:cx + n]
            seam = (((bank - small[:, cy:cy + n, cx:cx + n]) ** 2).mean(1) * r).sum((1, 2)) / r.sum().clamp_min(1)
            tone = ((bank_low - blur(small_g[:, cy:cy + n, cx:cx + n][None])) ** 2).mean((1, 2, 3))
            row = ((pos[:, 0] - cy).float() * q / H) ** 2          # texture size changes with depth
            k = int((seam + 2 * tone + 4 * row + 0.02 * used).argmin())
            sy, sx = (pos[k] * q).tolist()
            used += torch.exp(-((pos - pos[k]).float() ** 2).sum(1) / (n / 2) ** 2)
            acc[:, ty_:ty_ + b, tx_:tx_ + b] += win * out[:, sy:sy + b, sx:sx + b]
            ws[ty_:ty_ + b, tx_:tx_ + b] += win
            part = slice(ty_, ty_ + b), slice(tx_, tx_ + b)
            now = acc[(slice(None),) + part] / ws[part].clamp_min(1e-9)
            now = torch.where(known[part] > 0, out[(slice(None),) + part], now)
            small[:, cy:cy + n, cx:cx + n] = down(now)
            ready[cy:cy + n, cx:cx + n] = 1
    full = torch.where(hl > 0, acc / ws.clamp_min(1e-9), out)
    return full[:, :H, :W]


def _meet_rim(full, image, hole, size=256):
    """Add a smooth correction inside the hole, so that the filling meets the real pixels without a seam:
    the difference on the rim, spread inwards (Laplace equation, coarse to fine)."""
    H, W = hole.shape
    low = lambda z: F.avg_pool2d(F.pad(z[None], [4] * 4, mode='replicate'), 9, 1)[0]
    ring = F.max_pool2d(hole[None, None], 9, 1, 4)[0] * (1 - hole)
    diff, u = (image - low(full)) * ring, None
    for n in (16, 32, 64, 128, size):
        w = F.adaptive_avg_pool2d(ring[None], n)[0]
        v = F.adaptive_avg_pool2d(diff[None], n)[0] / w.clamp_min(1e-6)
        fixed = w > 0.02
        u = v.new_zeros(v.shape) if u is None else F.interpolate(u[None], size=(n, n), mode='bilinear')[0]
        k = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]]).to(v)[None, None].expand(3, 1, 3, 3) / 4
        for _ in range(60):
            u = torch.where(fixed, v, F.conv2d(F.pad(u[None], [1] * 4, mode='replicate'), k, groups=3)[0])
    return full + F.interpolate(u[None], size=(H, W), mode='bilinear')[0] * hole


@torch.no_grad()
def clean_plate(image, mask, sizes=(32, 64, 128), patch=7, steps=(12, 6, 3), grow=0.015, max_bank=20000):
    """image [3,H,W] in [-1,1], mask [H,W] (1 = remove). Returns the filled image, same size."""
    H, W = mask.shape
    image, dev = image.float(), image.device
    r = max(1, int(round(grow * W)))
    hole = F.max_pool2d((mask > 0.5).float()[None, None], 2 * r + 1, 1, r)[0, 0]
    if not bool(hole.any()) or float(hole.mean()) > 0.9:
        return image.clone()
    gen, prev = torch.Generator().manual_seed(0), None
    for size, n in zip(sizes, steps):
        h, w = max(8, round(size * H / max(H, W))), max(8, round(size * W / max(H, W)))
        m = (F.adaptive_max_pool2d(hole[None, None], (h, w))[0, 0] > 0)
        x = F.interpolate(image[None], size=(h, w), mode='area')[0]
        # position is a weak extra feature: grass stays with grass, sky with sky
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing='ij')
        pos = torch.stack([yy * 2.0, xx * 0.5]).to(dev).flatten(1).T * patch
        bad = F.max_pool2d(m[None, None].float(), patch, 1, patch // 2)[0, 0] > 0
        known = (~bad).flatten().nonzero()[:, 0]
        if known.numel() < 16:
            known = (~m).flatten().nonzero()[:, 0]
        if known.numel() > max_bank:
            known = known[torch.randperm(known.numel(), generator=gen)[:max_bank].to(dev)]
        if prev is None:                                          # smooth start from the rim
            fill, wsum = torch.where(m, torch.zeros_like(x), x), (~m).float()
            while bool((wsum == 0).any()):
                a = F.avg_pool2d(F.pad((fill * (wsum > 0))[None], [1] * 4, mode='replicate'), 3, 1)[0]
                b = F.avg_pool2d(F.pad((wsum > 0).float()[None, None], [1] * 4), 3, 1)[0, 0]
                new = (wsum == 0) & (b > 0)
                fill = torch.where(new, a / b.clamp_min(1e-6), fill)
                wsum = torch.where(new, torch.ones_like(wsum), wsum)
        else:
            fill = torch.where(m, F.interpolate(prev[None], size=(h, w), mode='bilinear')[0], x)
        todo = bad.flatten().nonzero()[:, 0]
        for _ in range(n):
            P = _patches(fill, patch)
            nn = known[_nearest(torch.cat([P[todo], pos[todo]], 1), torch.cat([P[known], pos[known]], 1))]
            P[todo] = P[nn]
            s = F.fold(P.T[None], (h + patch - 1, w + patch - 1), patch)[0]
            c = F.fold(torch.ones_like(P.T)[None], (h + patch - 1, w + patch - 1), patch)[0]
            v = (s / c)[:, patch // 2:patch // 2 + h, patch // 2:patch // 2 + w]
            fill = torch.where(m, v, x)
        prev = fill
    guide = F.interpolate(prev[None], size=(H, W), mode='bilinear')[0]
    full = _quilt(image, hole, guide, gen)

    def blur(z, k):                                               # box blur twice
        for _ in range(2):
            z = F.pad(z[None], [k] * 4, mode='replicate')
            z = F.avg_pool2d(F.avg_pool2d(z, (2 * k + 1, 1), 1), (1, 2 * k + 1), 1)[0]
        return z

    # keep the overall colour of the smooth solution
    k = max(1, W // 64)
    full = full + 0.7 * (blur(guide, k) - blur(full, k))
    # Blocks would show on a plain wall or blurred water: where the image has no texture, use the
    # smooth solution, blurred a little inside the hole.
    detail = lambda z: (z - blur(z, max(1, W // 256))).abs().mean(0, keepdim=True)
    # the object's own edge is not background texture: measure a little away from the hole
    keep = 1 - F.max_pool2d(hole[None, None], 2 * (W // 64) + 1, 1, W // 64)[0]
    known = blur(detail(image) * keep, W // 16) / blur(keep, W // 16).clamp_min(1e-3)
    far = blur(keep, W // 16) < 1e-3                              # deep inside: use the whole rim
    ring = F.max_pool2d(hole[None, None], 2 * (W // 32) + 1, 1, W // 32)[0] * keep
    rim = blur(detail(image) * keep, W // 64)[ring > 0]
    known = torch.where(far, rim.median() if rim.numel() else known.new_zeros(()), known)
    texture = blur(((known - 0.007) / 0.003).clamp(0, 1), k)
    plain = blur(torch.where(hole[None] > 0, guide, image), 2 * k)
    full = texture * full + (1 - texture) * plain
    full = _meet_rim(full, image, hole)
    soft = F.avg_pool2d(F.pad(hole[None, None], [r // 2] * 4, mode='replicate'), 2 * (r // 2) + 1, 1)[0, 0]
    soft = torch.minimum(soft * 2, torch.ones_like(soft)) * hole
    return (image * (1 - soft) + full * soft).clamp(-1, 1)
