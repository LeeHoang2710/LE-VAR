"""Put the drawn object back at the size and place the source object asks for."""
import numpy as np
import torch
import torch.nn.functional as F


def box_of(mask):
    ys, xs = (mask > 0.5).nonzero().T
    return float(ys.min()), float(xs.min()), float(ys.max()) + 1, float(xs.max()) + 1


def scale_from_matches(att, obj, src, near=(2.0, 7.0)):
    """Size of the drawn object relative to the source object, from attention matches.

    att [L,L]: edited cell -> source cell; obj, src [h,w] 0/1 on the same grid. Neighbouring edited
    cells that match neighbouring source cells tell the local magnification; the median ignores the
    joints that moved. Returns (magnification or None, number of pairs)."""
    h, w = obj.shape
    a = att * (obj.reshape(-1, 1) > 0.5) * (src.reshape(1, -1) > 0.5)
    if float(a.max()) <= 0:
        return None, 0
    yx = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij'), -1).reshape(-1, 2).float()
    rows = (a.sum(1) > 0).nonzero()[:, 0]
    fwd = a.argmax(1)
    back = a.argmax(0)
    ok = rows[(yx[back[fwd[rows]]] - yx[rows]).norm(dim=1) <= 1.5]   # matched both ways
    if ok.numel() < 6:
        return None, int(ok.numel())
    # sub-cell source position: local average around the best match
    pos = []
    for r in ok:
        near_best = ((yx - yx[fwd[r]]).norm(dim=1) <= 1.5).float() * a[r]
        pos.append((near_best[:, None] * yx).sum(0) / near_best.sum())
    e, s = yx[ok], torch.stack(pos)
    de, ds = torch.cdist(e, e), torch.cdist(s, s)
    use = (de >= near[0]) & (de <= near[1]) & (ds > 0.5)
    if int(use.sum()) < 20:
        return None, int(use.sum())
    return float((de[use] / ds[use]).median()), int(use.sum())


def place(image, mask, shade, back, factor, foot, centre, lift=0.0, trim=0, contact=0.08):
    """Scale image/mask by `factor`; bottom of the object goes to row `foot`, its middle to column
    `centre`. lift: rows between the object and the ground (a jump); the contact shadow becomes a
    soft one on the ground. trim: pixels taken off the cutout's rim. contact: share of its
    height that counts as standing on the ground. image, back [H,W,3] 0..255. Returns composite, mask, shade."""
    H, W = mask.shape
    ground, foot = foot, foot - lift
    y0, x0, y1, x1 = box_of(mask)
    cx = (x0 + x1) / 2
    # an object cut by the image border stays at that border
    edge = 0.01 * W
    if x0 <= edge and x1 < W - edge:
        centre = factor * (x1 - x0) / 2
    elif x1 >= W - edge and x0 > edge:
        centre = W - factor * (x1 - x0) / 2
    # the shadow fades out before the image border, so moving it leaves no line
    ramp = lambda n: (torch.minimum(torch.arange(n), n - 1 - torch.arange(n)).float() / (0.06 * n)).clamp(0, 1)
    shade = 1 - (1 - shade) * ramp(W)[None].to(shade) * ramp(H).flip(0)[:, None].to(shade)
    ys = (torch.arange(H).float() + 0.5 - foot) / factor + y1
    xs = (torch.arange(W).float() + 0.5 - centre) / factor + cx
    grid = torch.stack(torch.meshgrid(ys / H * 2 - 1, xs / W * 2 - 1, indexing='ij')[::-1], -1)[None]
    warp = lambda z, pad: F.grid_sample(z, grid.to(z), mode='bilinear', padding_mode=pad, align_corners=False)
    # a cutout is a little loose: without this its rim brings the draft's own background along
    soft = F.avg_pool2d(-F.max_pool2d(-mask[None, None], 2 * trim + 1, 1, trim), 5, 1, 2)
    im = warp(image.permute(2, 0, 1)[None], 'border')[0].permute(1, 2, 0)
    m = warp(soft, 'zeros')[0, 0]
    sh = 1 - warp(1 - shade[None, None], 'zeros')[0, 0]
    # a contact shadow lies where the object stands: other dark spots of the draft are its own scenery
    low = (torch.arange(H) > foot - contact * factor * (y1 - y0))[:, None].to(m) * (m > 0.5).to(m)
    r, b = max(1, round(0.02 * W)), max(1, round(0.015 * W))
    near = F.max_pool2d(low[None, None], 2 * r + 1, 1, r)
    for _ in range(2):
        near = F.avg_pool2d(near, 2 * b + 1, 1, b, count_include_pad=False)
    sh = 1 - (1 - sh) * near[0, 0]
    if lift > 0:
        ry, rx = 0.02 * H, 0.32 * factor * (x1 - x0)
        d = (((torch.arange(H).float() + 0.5 - ground) / ry) ** 2)[:, None] + (
            ((torch.arange(W).float() + 0.5 - centre) / rx) ** 2)[None]
        sh = 1 - 0.4 * torch.exp(-0.5 * d ** 2).to(sh)
    out = im * m[..., None] + back * sh[..., None] * (1 - m[..., None])
    return out, (m > 0.5).float(), sh


def match_colour(image, mask, source, source_mask, strength=0.7):
    """Give the drawn object the source object's colour statistics (mean and covariance).

    image, source [H,W,3] 0..255. Only for the same object in a new pose."""
    m, s = mask > 0.5, source_mask > 0.5
    if int(m.sum()) < 100 or int(s.sum()) < 100:
        return image
    x, y = image[m].double(), source[s].double()
    mx, my = x.mean(0), y.mean(0)
    eye = torch.eye(3, dtype=torch.double) * 4.0
    cx = (x - mx).T @ (x - mx) / x.shape[0] + eye
    cy = (y - my).T @ (y - my) / y.shape[0] + eye

    def power(c, p):
        w, v = torch.linalg.eigh(c)
        return v @ torch.diag(w.clamp_min(1e-6) ** p) @ v.T

    # optimal linear map between the two colour clouds: changes colours as little as possible
    a = power(cx, 0.5)
    t = power(cx, -0.5) @ power(a @ cy @ a, 0.5) @ power(cx, -0.5)
    full = ((image.double() - mx) @ t.T + my).to(image)
    w = strength * F.avg_pool2d(m.float()[None, None], 9, 1, 4)[0, 0][..., None]
    return (image + w * (full - image)).clamp(0, 255)
