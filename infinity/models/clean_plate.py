"""Remove an object from an image by copying patches of the same image (no learned model).

Coarse-to-fine patch voting: every masked patch looks for its nearest fully known patch, masked pixels
become the average of the patches that cover them, and the last level copies pixels at full size.
"""
import numpy as np
import torch
import torch.nn.functional as F


def _patches(x, p):
    return F.unfold(F.pad(x[None], [p // 2] * 4, mode='replicate'), p)[0].T      # [HW, C p p]


def _nearest(query, bank, chunk=2048):
    out, norm = [], (bank ** 2).sum(1)
    for q in query.split(chunk):
        out.append((norm[None] - 2 * q @ bank.T).argmin(1))
    return torch.cat(out)


@torch.no_grad()
def clean_plate(image, mask, sizes=(32, 64, 128), patch=7, steps=(12, 6, 3), grow=0.015, max_bank=20000):
    """image [3,H,W] in [-1,1], mask [H,W] (1 = remove). Returns the filled image, same size."""
    H, W = mask.shape
    image, dev = image.float(), image.device
    r = max(1, int(round(grow * W)))
    hole = F.max_pool2d((mask > 0.5).float()[None, None], 2 * r + 1, 1, r)[0, 0]
    if not bool(hole.any()) or float(hole.mean()) > 0.9:
        return image.clone()
    gen, prev, last = torch.Generator().manual_seed(0), None, None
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
        prev, last = fill, (h, w, todo, nn)
    # Full size: move whole blocks by the offsets of the last level, blended with a smooth window.
    h, w, todo, nn = last
    sy, sx = H / h, W / w
    k = int(np.ceil(max(sy, sx)))
    win1 = torch.hann_window(3 * k + 2, periodic=False)[1:-1].to(dev)
    win = win1[:, None] * win1[None]
    acc, ws = torch.zeros_like(image), torch.zeros(H, W, device=dev)
    pad = F.pad(image[None], [2 * k] * 4, mode='replicate')[0]
    acc, ws = F.pad(acc, [2 * k] * 4), F.pad(ws, [2 * k] * 4)
    for t, q in zip(todo.tolist(), nn.tolist()):
        ty, tx = int((t // w) * sy) + k, int((t % w) * sx) + k
        qy, qx = int((q // w) * sy) + k, int((q % w) * sx) + k
        acc[:, ty:ty + 3 * k, tx:tx + 3 * k] += win * pad[:, qy:qy + 3 * k, qx:qx + 3 * k]
        ws[ty:ty + 3 * k, tx:tx + 3 * k] += win
    full = (acc / ws.clamp_min(1e-6))[:, 2 * k:2 * k + H, 2 * k:2 * k + W]
    # keep the overall colour of the smooth solution
    low = lambda z: F.interpolate(F.interpolate(z[None], size=(h // 4, w // 4), mode='area'),
                                  size=(H, W), mode='bilinear')[0]
    full = full + 0.7 * (low(F.interpolate(prev[None], size=(H, W), mode='bilinear')[0]) - low(full))
    soft = F.avg_pool2d(F.pad(hole[None, None], [r // 2] * 4, mode='replicate'), 2 * (r // 2) + 1, 1)[0, 0]
    soft = torch.minimum(soft * 2, torch.ones_like(soft)) * hole
    return (image * (1 - soft) + full * soft).clamp(-1, 1)
