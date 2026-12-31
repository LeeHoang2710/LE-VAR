"""Sketch, match, paint: image editing with a next-scale model. Nothing is trained.

The model draws 13 scales, from rough (place, pose, main colour) to fine (fur, face, texture).
  1. Sketch   the target prompt draws the object in its new shape.
  2. Match    every place of the sketch finds the same part in the source object, with the model's own features,
              and takes its look from there.
  3. Paint    the rough and middle scales of this picture are copied, the prompt draws the fine ones on the real scene.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.nn.functional import scaled_dot_product_attention as sdpa

from infinity.models.basic import apply_rotary_emb
from infinity.models.clean_plate import clean_plate
from infinity.models.mln_mask import _chunks, _reset_kv_cache, bits_to_tokens, ca_probs, encode_text, pack_kv
from infinity.models.space_var_editor import _codes_from_bits, _upsample_codes

SCALES = [(1, 1), (2, 2), (4, 4), (6, 6), (8, 8), (12, 12), (16, 16), (20, 20), (24, 24), (32, 32), (40, 40), (48, 48),
          (64, 64)]
PART_BLOCK, PART_SCALE = 8, 10                                   # features that tell the parts of an object


def _attention(sa, x, sched, rope, si, swap=None):
    """Self-attention over all scales so far. swap: (cells, matched source cells, strength): the last row is the source,
    and the other rows take the values of these cells from it."""
    B, L, C = x.shape
    qkv = F.linear(x, sa.mat_qkv.weight, torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias)))
    q, k, v = qkv.view(B, L, 3, sa.num_heads, sa.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    q = F.normalize(q, dim=-1, eps=1e-12) * sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
    q, k = apply_rotary_emb(q, F.normalize(k, dim=-1, eps=1e-12), sched, rope, sa.pad_to_multiplier,
                            sa.rope2d_normalized_by_hw, si)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if swap is not None:
        here, there, much = swap
        v = v.clone()
        v[:-1, :, here] = (1 - much) * v[:-1, :, here] + much * v[-1:, :, there]
    if sa.cached_k is not None:
        k, v = torch.cat((sa.cached_k, k), 2), torch.cat((sa.cached_v, v), 2)
    sa.cached_k, sa.cached_v = (k, v) if si + 1 < len(sched) else (None, None)     # nothing reads the last scale later
    return sa.proj(sdpa(q, k, v, scale=sa.scale).transpose(1, 2).reshape(B, L, C))


def _forward(model, x, gss, sched, si, text, words=(), kv=None, taps=None, swap=None):
    """One scale through all blocks. Returns features and where the object words are read (blocks 4-16)."""
    reads, n = 0, 0
    for ci, chunk in enumerate(_chunks(model)):
        if ci == 0 or not model.add_lvl_embeding_only_first_block:
            x = model.add_lvl_embeding(x, si, sched, need_to_pad=0)
        for b in chunk:
            with torch.autocast('cuda', enabled=False):
                g1, g2, s1, s2, b1, b2 = (b.ada_gss + gss).float().unbind(2)
            x = x + _attention(b.sa, b.ln_wo_grad(x.float()) * (s1 + 1) + b1, sched, model.rope2d_freqs_grid,
                               si, swap).float() * g1
            y = b.ca_norm(x)
            if len(words) and 3 <= n < 16:
                reads = reads + ca_probs(b, y[:1], kv).mean(0)[:, list(words)].sum(-1)
            n += 1
            x = x + b.ca(y, text).float() * b.ca_gamma
            x = x + b.ffn(b.ln_wo_grad(x.float()) * (s2 + 1) + b2).float() * g2
            if taps is not None and (si + 1, n) == (PART_SCALE, PART_BLOCK):
                taps['parts'] = x[0].float()
    return x, reads


@torch.no_grad()
def draw(model, vae, canvas, area, prompt, *, copied, fixed=None, words=(), reads=None, seed=0, cfg=4.0, tau=0.5,
         stop=0):
    """The one drawing step. canvas [3,H,W] in -1..1. area [H,W] 0/1: where the prompt draws. prompt: features [n,c].
    copied: the first `copied` scales come from the canvas. fixed [H,W] 0/1: a part of the area that is never redrawn.
    reads: a dict that receives where the object `words` are read, per scale. Returns the drawn picture [3,H,W]."""
    dev, sched = canvas.device, [(1, h, w) for h, w in SCALES]
    up, down = vae.quantizer.z_interplote_up, vae.quantizer.z_interplote_down
    codes = lambda b: _codes_from_bits(vae, b.float())
    known = [codes(b.to(dev).reshape(1, 1, h, w, -1)) for b, (_, h, w) in
             zip(vae.encode(canvas[None], scale_schedule=sched)[3], sched)]
    goal = sum(_upsample_codes(c, sched[-1], up) for c in known)
    enc = [encode_text(model, t.float()) for t in (prompt, model.cfg_uncond[:prompt.shape[0]].to(prompt))]
    cond, text = torch.cat([c.float() for c, _ in enc]), pack_kv([k.float() for _, k in enc])
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    share = lambda m, h, w: F.adaptive_avg_pool2d(m[None, None].float(), (h, w))
    rng, total = torch.Generator().manual_seed(int(seed)), 0
    x = cond[:, None] + model.pos_start.expand(2, 1, -1)
    _reset_kv_cache(model, True)
    try:
        for si, (_, h, w) in enumerate(sched):
            x, r = _forward(model, x.float(), gss, sched, si, text, words, enc[0][1].float(), reads)
            if si < copied:
                here = known[si]
            else:
                if len(words) and reads is not None:
                    reads[si + 1] = r.view(h, w)
                lg = model.get_logits(x, cond).float().reshape(2, h * w, -1, 2)
                p = ((lg[1] + cfg * (lg[0] - lg[1])) / tau).softmax(-1)[..., 1]
                new = codes((torch.rand(p.shape, generator=rng).to(dev) < p).view(1, 1, h, w, -1))
                on, rough = share(area, h, w) > 0, si < 7
                if fixed is not None:                            # a rough cell is drawn only if nearly nothing is fixed
                    on = (share(area, h, w) > (0.4 if rough else 0)) & (share(fixed, h, w) <= (0.05 if rough else 0.5))
                gap = F.interpolate(goal - total, size=(1, h, w), mode=down).permute(0, 2, 3, 4, 1)
                here = torch.where(on[:, :, None], new, codes(gap > 0))                # outside: back to the canvas
            total = total + _upsample_codes(here, sched[-1], up)
            if si + 1 == (stop or len(sched)):
                break
            x = bits_to_tokens(model, total, sched[si + 1], up).repeat(2, 1, 1)
    finally:
        _reset_kv_cache(model, False)
    return vae.decode(total.squeeze(-3))[0].float().clamp(-1, 1)


def grown(mask, by):
    """The mask on a 128 x 128 grid, made larger by the share `by` of the picture."""
    m, r = F.adaptive_max_pool2d(mask[None, None].float(), 128), int(round(by * 128))
    return F.interpolate(F.max_pool2d(m, 2 * r + 1, 1, r), size=mask.shape, mode='nearest')[0, 0]


def paste(image, drawn, area, soft=0.01):
    """The drawn pixels inside the area, the original pixels outside, with a thin soft edge inside the area."""
    r = max(1, int(round(soft * image.shape[-1])))
    a = 1 - F.max_pool2d(1 - area[None, None].float(), 2 * r + 1, 1, r)
    a = F.avg_pool2d(F.pad(a, [r] * 4, mode='replicate'), 2 * r + 1, 1)[0]
    return a * drawn + (1 - a) * image


def cut_out(reads, picture, n=256, crumbs=0.05):
    """Soft object mask of a drawn picture. The outline comes from the places that read the object words; inside it, the
    object is what differs from the plain background around it."""
    m = sum(F.interpolate(r[None, None].float(), size=(n, n), mode='bilinear') / r.float().mean() for r in reads)[0, 0]
    v = m.flatten().sort()[0]                                    # Otsu: the best split into object and background
    c = torch.arange(1, v.numel(), device=v.device).float()
    s = v.double().cumsum(0)[:-1]
    low, high = s / c, (v.double().sum() - s) / (v.numel() - c)
    k = int((c * (v.numel() - c) * (high - low) ** 2).argmax())
    cut, low = float(v[k]), float(low[k])
    im = F.interpolate(picture[None].float(), size=(n, n), mode='area')[0]
    box = lambda z, r: F.avg_pool2d(F.pad(z[None], [r] * 4, mode='replicate'), 2 * r + 1, 1)[0]

    def spread(w):                                               # the colours of w around every place, nearest first
        out = None
        for r in (60, 30, 15, 8):
            d = box(w[None], r)
            c = box(im * w, r) / d.clamp_min(1e-6)
            out = c if out is None else torch.where(d > 0.02, c, out)
        return out
    loose, core = (m > (cut + low) / 2).float(), (m > 1.3 * cut).float()
    deep = 1 - F.max_pool2d(1 - core[None, None], 13, 1, 6)[0, 0]                  # surely the object
    back, front = spread(1 - loose), spread(deep if float(deep.sum()) > 50 else core)
    away = (im - back).norm(dim=0)
    away = away / torch.maximum((front - back).norm(dim=0), 0.35 * away[core > 0].median()).clamp_min(1e-3)
    soft = torch.maximum(((away - 0.15) / 0.3).clamp(0, 1) * loose, deep)
    solid = ndimage.binary_fill_holes((soft > 0.5).cpu().numpy())                  # no holes, no small crumbs
    label, k = ndimage.label(solid)
    size = np.bincount(label.ravel(), minlength=k + 1)[1:] if k else np.zeros(1)
    solid = np.isin(label, 1 + np.flatnonzero(size >= crumbs * size.max())) & (label > 0)
    solid = torch.from_numpy(solid).to(soft)
    near = F.max_pool2d(solid[None, None], 5, 1, 2)[0, 0]
    soft = torch.maximum(soft * near, 1 - F.max_pool2d(1 - solid[None, None], 5, 1, 2)[0, 0])
    return F.interpolate(soft[None, None], size=picture.shape[1:], mode='bilinear')[0, 0]


def same_colours(drawn, obj, image, mask):
    """Give the drawn object the colours of the source object: the same mean and the same spread (3 x 3 covariance),
    with the smallest possible change of every pixel. No colour difference is stretched more than 1.4 times."""
    a, b = drawn[:, obj > 0.8].double(), image[:, mask > 0.5].double()
    if a.shape[1] < 100 or b.shape[1] < 100:
        return drawn

    def power(m, p, low=1e-6, high=1e6):
        v, q = torch.linalg.eigh(m)
        return q @ torch.diag((v.clamp_min(1e-6) ** p).clamp(low, high)) @ q.T
    ca, cb = torch.cov(a), torch.cov(b)
    turn = power(ca, -0.5) @ power(power(ca, 0.5) @ cb @ power(ca, 0.5), 0.5) @ power(ca, -0.5)
    new = power((turn + turn.T) / 2, 1, 0.6, 1.4) @ (drawn.double().flatten(1) - a.mean(1, keepdim=True))
    return (new + b.mean(1, keepdim=True)).view_as(drawn).clamp(-1, 1).to(drawn)


@torch.no_grad()
def how_likely(model, vae, picture, texts, last=10, words=(), taps=None):
    """The model's own score of a finished picture: mean log-probability of its bits under each prompt, [n, 64, 64].
    With words: also where the words of the first prompt are read (scales 8-10), [64, 64]."""
    sched = [(1, h, w) for h, w in SCALES]
    bits = [b.to(picture.device).reshape(1, h * w, -1) for b, (_, h, w) in
            zip(vae.encode(picture[None], scale_schedule=sched)[3], sched[:last])]
    up, total, score, n, where = vae.quantizer.z_interplote_up, 0, 0, len(texts), 0
    enc = [encode_text(model, t.float()) for t in texts]
    cond, text = torch.cat([c.float() for c, _ in enc]), pack_kv([k.float() for _, k in enc])
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    x = cond[:, None] + model.pos_start.expand(n, 1, -1)
    _reset_kv_cache(model, True)
    try:
        for si, (_, h, w) in enumerate(sched[:last]):
            x, r = _forward(model, x.float(), gss, sched, si, text, words, enc[0][1].float(), taps)
            if len(words) and si >= 7:
                where = where + F.interpolate((r / r.mean()).view(1, 1, h, w), size=(64, 64), mode='bilinear')[0, 0] / 3
            if si:
                lp = model.get_logits(x, cond).float().reshape(n, h * w, -1, 2).log_softmax(-1)
                lp = lp.gather(-1, bits[si].long()[..., None].expand(n, -1, -1, 1))[..., 0].mean(-1)
                score = score + F.interpolate(lp.view(1, n, h, w), size=(64, 64), mode='bilinear')[0] / (last - 1)
            total = total + _upsample_codes(_codes_from_bits(vae, bits[si].view(1, 1, h, w, -1).float()), sched[-1], up)
            if si + 1 < last:
                x = bits_to_tokens(model, total, sched[si + 1], up).repeat(n, 1, 1)
    finally:
        _reset_kv_cache(model, False)
    return (score, where) if len(words) else score


def shown(new, old, area, top=0.05):
    """How clearly does a picture show the edit? How much more it fits the target than the source prompt, compared with
    the source picture, in the clearest places of the area. new, old: `how_likely` of [target, source prompt]."""
    d = F.avg_pool2d(((new[0] - new[1]) - (old[0] - old[1]))[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    d = d[F.adaptive_avg_pool2d(area[None, None], d.shape)[0, 0] > 0.5]
    return 1000 * float(d.sort(descending=True)[0][:max(4, int(top * d.numel()))].mean()) if d.numel() else 0.0


def match(a, b, obj, mask, near=1.5):
    """Where in the source is the part that every sketch cell shows? a, b: features [n*n, c] of sketch and source.
    Cells are compared together with their 8 neighbours. Returns for every cell the matched source cell (-1 = not an
    object cell) and whether the match holds both ways, [n*n]."""
    n = int(a.shape[0] ** 0.5)
    inside = lambda m, t: F.adaptive_avg_pool2d(m[None, None].float(), n)[0, 0].flatten() > t
    o, m = inside(obj, 0.3), inside(mask, 0.8)
    there, sure = torch.full((n * n,), -1, device=a.device), a.new_zeros(n * n)
    if int(o.sum()) < 4 or int(m.sum()) < 4:
        return there, sure

    def around(f, on):                                           # the features of a cell and its neighbours
        f = F.normalize(f - f[on].mean(0), dim=-1) * on[:, None]
        return F.normalize(F.unfold(f.T.view(1, -1, n, n), 3, padding=1)[0].T, dim=-1)
    sim = around(a, o)[o] @ around(b, m)[m].T
    best, back = sim.argmax(1), sim.argmax(0)
    yx = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij'), -1).view(-1, 2).to(a)
    there[o] = m.nonzero()[:, 0][best]
    sure[o] = ((yx[o][back[best]] - yx[o]).norm(dim=1) <= near).float()
    return there, sure


def grown_by(there, sure, near=(3, 12)):
    """How much larger are the parts in the sketch than in the source? Median over pairs of sure matches of
    (distance in the sketch) / (distance in the source). A bent leg changes some pairs, not the median."""
    n = int(there.numel() ** 0.5)
    e = (sure > 0).nonzero()[:, 0]
    s = there[e]
    yx = lambda c: torch.stack([c // n, c % n], -1).float()
    de, ds = torch.cdist(yx(e), yx(e)), torch.cdist(yx(s), yx(s))
    use = (de >= near[0]) & (de <= near[1]) & (ds >= 1)
    return float((de[use] / ds[use]).median()) if int(use.sum()) > 20 else 1.0


def shrink(picture, obj, by, mask):
    """The drawn object `by` times smaller, towards the place where the source object stands."""
    ys, xs = (mask > 0.5).nonzero().T
    H, W = obj.shape
    y0, x0 = float(ys.max()) + 0.5, float(xs.float().mean()) + 0.5
    yy, xx = torch.meshgrid(torch.arange(H).to(obj) + 0.5, torch.arange(W).to(obj) + 0.5, indexing='ij')
    g = torch.stack([((xx - x0) * by + x0) / W, ((yy - y0) * by + y0) / H], -1)[None] * 2 - 1
    move = lambda z, pad: F.grid_sample(z[None], g, padding_mode=pad, align_corners=False)[0]
    return move(picture, 'border'), move(obj[None], 'zeros')[0]


def place(picture, obj, there, sure, size):
    """Move and resize the drawn object so that its parts lie on their matched source parts as well as possible."""
    n, (H, W) = int(there.numel() ** 0.5), obj.shape
    e = (sure > 0).nonzero()[:, 0]
    if len(e) < 10:
        return picture, obj
    yx = lambda c: (torch.stack([c // n, c % n], -1).float() + 0.5).median(0)[0] / n
    (y0, x0), (y1, x1) = yx(e).tolist(), yx(there[e]).tolist()                          # its centre now, and in the source
    yy, xx = torch.meshgrid((torch.arange(H).to(obj) + 0.5) / H, (torch.arange(W).to(obj) + 0.5) / W, indexing='ij')
    g = torch.stack([(xx - x1) * size + x0, (yy - y1) * size + y0], -1)[None] * 2 - 1
    move = lambda z, pad: F.grid_sample(z[None], g, padding_mode=pad, align_corners=False)[0]
    return move(picture, 'border'), move(obj[None], 'zeros')[0]


def dress(image, mask, there, sure):
    """The sketch rebuilt from source pieces: every cell brings the piece around its matched part, pieces overlap.
    Returns the picture and how much of every place is covered by sure matches."""
    n, (H, W) = int(there.numel() ** 0.5), mask.shape
    known, fill = mask[None, None].float(), None                 # the colours of the object, continued to all sides
    for s in (1, 2, 4, 8, 16, 32, 64, 128):
        q = F.adaptive_avg_pool2d(known, s)
        v = F.adaptive_avg_pool2d(image[None] * known, s) / q.clamp_min(1e-6)
        fill = v if fill is None else torch.where(q > 0.3, v, F.interpolate(fill, size=(s, s), mode='bilinear'))
    whole = image * mask + F.interpolate(fill, size=mask.shape, mode='bilinear')[0] * (1 - mask)
    y, x = torch.meshgrid((torch.arange(H) + 0.5) / H, (torch.arange(W) + 0.5) / W, indexing='ij')
    y, x = y.to(image), x.to(image)
    cy, cx = (y * n).long(), (x * n).long()
    total, weight = 0, 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):                                    # the piece that belongs to a neighbouring cell
            ny, nx = cy + dy, cx + dx
            ok = (ny >= 0) & (ny < n) & (nx >= 0) & (nx < n)
            c = ny.clamp(0, n - 1) * n + nx.clamp(0, n - 1)
            j = there[c]
            far = ((y * n - ny - 0.5) ** 2 + (x * n - nx - 0.5) ** 2)
            w = torch.exp(-far / 0.5) * ok * (j >= 0) * (0.02 + sure[c])
            sy, sx = y + (j // n - ny) / n, x + (j % n - nx) / n
            g = torch.stack([sx, sy], -1)[None] * 2 - 1
            total = total + w * F.grid_sample(whole[None], g, padding_mode='border', align_corners=False)[0]
            weight = weight + w
    trust = F.interpolate(F.avg_pool2d(sure.view(1, 1, n, n), 3, 1, 1), size=(H, W), mode='bilinear')[0, 0]
    return total / weight.clamp_min(1e-6), trust * (weight > 1e-4)


@torch.no_grad()
def paint(model, vae, canvas, area, prompt, image, source_prompt, there, sure, *, copied, swap_from=5, strength=1.0,
          seed=0, cfg=4.0, tau=0.5):
    """`draw`, but the drawn cells take their self-attention values from the matched source cells (scales swap_from on)."""
    dev, sched = canvas.device, [(1, h, w) for h, w in SCALES]
    up, down = vae.quantizer.z_interplote_up, vae.quantizer.z_interplote_down
    codes = lambda b: _codes_from_bits(vae, b.float())
    enc_ = lambda z: [codes(b.to(dev).reshape(1, 1, h, w, -1)) for b, (_, h, w) in
                      zip(vae.encode(z[None], scale_schedule=sched)[3], sched)]
    known, theirs = enc_(canvas), enc_(image)
    goal = sum(_upsample_codes(c, sched[-1], up) for c in known)
    enc = [encode_text(model, t.float()) for t in (prompt, model.cfg_uncond[:prompt.shape[0]].to(prompt), source_prompt)]
    cond, text = torch.cat([c.float() for c, _ in enc]), pack_kv([k.float() for _, k in enc])
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    rng, total, other = torch.Generator().manual_seed(int(seed)), 0, 0
    n = int(there.numel() ** 0.5)
    x = cond[:, None] + model.pos_start.expand(3, 1, -1)
    _reset_kv_cache(model, True)
    try:
        for si, (_, h, w) in enumerate(sched):
            swap = None
            if si + 1 >= swap_from and strength > 0:             # the same matches on the grid of this scale
                yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing='ij')
                cy, cx = (((yy + 0.5) / h * n).long()).flatten(), (((xx + 0.5) / w * n).long()).flatten()
                j, s = there[cy * n + cx], sure[cy * n + cx]
                ty = ((yy.flatten() + (j // n - cy) * h / n).round().long()).clamp(0, h - 1)
                tx = ((xx.flatten() + (j % n - cx) * w / n).round().long()).clamp(0, w - 1)
                on = (j >= 0) & (s > 0)
                here = on.nonzero()[:, 0]
                swap = (here, (ty * w + tx)[here], strength)
            x, _ = _forward(model, x.float(), gss, sched, si, text, swap=swap)
            if si < copied:
                now = known[si]
            else:
                lg = model.get_logits(x[:2], cond[:2]).float().reshape(2, h * w, -1, 2)
                p = ((lg[1] + cfg * (lg[0] - lg[1])) / tau).softmax(-1)[..., 1]
                new = codes((torch.rand(p.shape, generator=rng).to(dev) < p).view(1, 1, h, w, -1))
                on = F.adaptive_avg_pool2d(area[None, None].float(), (h, w)) > 0
                gap = F.interpolate(goal - total, size=(1, h, w), mode=down).permute(0, 2, 3, 4, 1)
                now = torch.where(on[:, :, None], new, codes(gap > 0))
            total, other = total + _upsample_codes(now, sched[-1], up), other + _upsample_codes(theirs[si], sched[-1], up)
            if si + 1 < len(sched):
                x = torch.cat([bits_to_tokens(model, total, sched[si + 1], up).repeat(2, 1, 1),
                               bits_to_tokens(model, other, sched[si + 1], up)])
    finally:
        _reset_kv_cache(model, False)
    return vae.decode(total.squeeze(-3))[0].float().clamp(-1, 1)


def new_pose(model, vae, image, mask, source_prompt, target_prompt, *, words, source_words, copied=2,
               paints=(dict(keep=6, strength=0),), room=0.06, border=0.05, close=0.05, resize=True, align=False, seed=0, notes=None):
    """retain_object = True. image [3,H,W] in -1..1, mask [H,W] 0/1, prompts: text features [n,c]."""
    notes = {} if notes is None else notes
    texts, own, new, reads = [target_prompt, source_prompt], {}, {}, {}
    before, _ = how_likely(model, vae, image, texts[::-1], words=source_words, taps=own)
    empty = clean_plate(image, torch.maximum(mask, 1 - grown(1 - grown(mask, close), close)) if close else mask)

    free, e = grown(mask, room), int(border * mask.shape[0])
    if e:                                                        # the object ends inside the picture
        inner = torch.zeros_like(mask)
        inner[e:-e, e:-e] = 1
        free = torch.maximum(free * inner, grown(mask, 0.01))
    sketch = draw(model, vae, image, free, target_prompt, copied=copied, words=words, reads=reads, stop=10,
                  seed=seed)                                     # 1. sketch
    obj = cut_out([reads[s] for s in (8, 9, 10)], sketch, crumbs=0.2)
    body = same_colours(sketch, obj, image, mask)
    for turn in range(2 if resize else 1):                       # 2. match
        plain = obj * body + (1 - obj) * empty
        how_likely(model, vae, plain, [target_prompt], words=words, taps=new)
        there, sure = match(new['parts'], own['parts'], obj, mask)
        size = grown_by(there, sure)
        notes[f'size{turn}'] = size
        if turn or not resize or (abs(size - 1) < 0.08 and not align):
            break
        if align:
            body, obj = place(body, obj, there, sure, min(max(size, 0.8), 1.6))
            continue
        body, obj = shrink(body, obj, min(max(size, 0.8), 1.6), mask)
    worn, trust = dress(image, mask, there, sure)
    a = trust * obj
    canvas = a * worn + (1 - a) * plain
    area = grown((obj > 0.3).float(), 0.03)                      # 3. paint
    for i, o in enumerate(paints):
        o = dict(o)
        on = canvas if o.pop('worn', 1) else plain
        k, s = o.pop('keep'), o.pop('strength', 0)
        out = paint(model, vae, on, area, target_prompt, image, source_prompt, there, sure, copied=k, strength=s,
                    seed=seed, **o) if s else draw(model, vae, on, area, target_prompt, copied=k, seed=seed)
        out = notes[f'keep{i}'] = paste(on, out, area)
        notes[f'gain{i}'] = shown(how_likely(model, vae, out, texts), before.flip(0), torch.maximum(obj, mask))
    notes.update(sketch=sketch, canvas=canvas, plain=plain, trust=float(trust[obj > 0.5].mean()))
    return out


def new_object(model, vae, image, mask, source_prompt, target_prompt, *, words, source_words=(), sketched=1,
               paints=(dict(keep=3),), seed=0, notes=None):
    """retain_object = False. The mirror image of new_pose: the shape comes from the source, the colours from the sketch."""
    notes = {} if notes is None else notes
    texts, area, reads = [target_prompt, source_prompt], grown(mask, 0.015), {}
    before = how_likely(model, vae, image, texts)
    sketch = draw(model, vae, image, area, target_prompt, copied=sketched, words=words, reads=reads, stop=10, seed=seed)
    obj = cut_out([reads[s] for s in (8, 9, 10)], sketch, crumbs=0.2) * mask
    for i, o in enumerate(paints):
        where = {'mask': mask, 'object': obj, None: None}[o.get('colour')]
        canvas = image if where is None else paste(image, same_colours(image, where, sketch, obj), where)
        on = grown((obj > 0.3).float(), o['only']) * area if o.get('only') else area
        if o.get('only'):
            canvas = paste(image, canvas, on)
        out = notes[f'keep{i}'] = paste(image, draw(model, vae, canvas, on, target_prompt, copied=o['keep'], seed=seed), on)
        notes[f'gain{i}'] = shown(how_likely(model, vae, out, texts), before, mask)
        notes[f'canvas{i}'] = canvas
    notes.update(sketch=sketch, size=float(obj.sum() / mask.sum()))
    return out


def match_edit(*args, steps=(2, 1), visible=32.0, notes=None, **k):
    """Copy 2 scales for the sketch; if the edit does not show, copy 1."""
    tries, notes = [], {} if notes is None else notes
    for copied in steps:
        n = {}
        out = new_pose(*args, copied=copied, notes=n, **k)
        tries.append((n['gain0'], out, n))
        if n['gain0'] >= visible:
            break
    best = max(range(len(tries)), key=lambda i: (tries[i][0] >= visible, tries[i][0]))
    notes.update(tries[best][2], step=best, gains=[t[0] for t in tries], final=tries[best][1])
    for i, t in enumerate(tries):
        notes[f'try{i}'], notes[f'trust{i}'] = t[1], t[2]['trust']
    return tries[best][1]
