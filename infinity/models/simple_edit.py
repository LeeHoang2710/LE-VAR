"""Simple image editing with a next-scale model. Nothing is trained.

The model draws 13 scales, from rough (place, pose) to fine (fur, face, texture). Inside the mask:
  retain_object = False  a new object in the same place: copy the rough scales from the source,
                         draw the fine scales from the target prompt.
  retain_object = True   the same object in a new pose: draw the rough scales from the target prompt,
                         draw the fine scales from the prompt while looking at the object in the source.
Outside the drawn area every scale returns to the given picture, and the original pixels are kept.
"""
import math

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


def _move_right(k, cells):
    """Change the position code of the keys as if their picture stood `cells` places further to the right."""
    half = k.shape[-1] // 2
    f = 1.0 / (10000.0 ** (torch.arange(0, half, 2, device=k.device).float() / half))
    a = torch.cat([torch.zeros_like(f), f * cells])              # first half: rows, second half: columns
    x, y = k.float().reshape(*k.shape[:-1], -1, 2).unbind(-1)
    return torch.stack([x * a.cos() - y * a.sin(), x * a.sin() + y * a.cos()], -1).flatten(-2).to(k.dtype)


def _attention(sa, x, sched, rope, si, seen, beside, readers=2, push=1.0):
    """Self-attention over all scales so far. Rows: prompt, empty prompt[, source].
    seen: source cells that the first `readers` rows may read too, or None."""
    B, L, C = x.shape
    qkv = F.linear(x, sa.mat_qkv.weight, torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias)))
    q, k, v = qkv.view(B, L, 3, sa.num_heads, sa.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    q = F.normalize(q, dim=-1, eps=1e-12) * sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
    q, k = apply_rotary_emb(q, F.normalize(k, dim=-1, eps=1e-12), sched, rope, sa.pad_to_multiplier,
                            sa.rope2d_normalized_by_hw, si)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if sa.cached_k is not None:
        k, v = torch.cat((sa.cached_k, k), 2), torch.cat((sa.cached_v, v), 2)
    sa.cached_k, sa.cached_v = (k, v) if si + 1 < len(sched) else (None, None)     # nothing reads the last scale later
    if seen is None:
        out = sdpa(q, k, v, scale=sa.scale)
    else:
        ks = _move_right(k[2:, :, seen], beside).expand(readers, -1, -1, -1)
        vs, n = v[2:, :, seen].expand(readers, -1, -1, -1), readers
        ks, vs, w = torch.cat([k[:n], ks], 2), torch.cat([v[:n], vs], 2), None
        if push != 1:                                            # source cells count `push` times
            w = q.new_zeros(1, 1, 1, ks.shape[2])
            w[..., k.shape[2]:] = math.log(push)
        out = torch.cat([sdpa(q[:n, :, a:a + 512], ks, vs, scale=sa.scale,
                              attn_mask=None if w is None else w.expand(1, 1, min(512, L - a), -1))
                         for a in range(0, L, 512)], 2)
        out = torch.cat([out, sdpa(q[n:], k[n:], v[n:], scale=sa.scale)])
    return sa.proj(out.transpose(1, 2).reshape(B, L, C))


def _forward(model, x, gss, sched, si, text, seen, beside, readers=2, push=1.0, words=(), kv=None):
    """One scale through all blocks. Returns features and where the object words are read (blocks 4-16), or None."""
    reads, n = 0, 0
    for ci, chunk in enumerate(_chunks(model)):
        if ci == 0 or not model.add_lvl_embeding_only_first_block:
            x = model.add_lvl_embeding(x, si, sched, need_to_pad=0)
        for b in chunk:
            with torch.autocast('cuda', enabled=False):
                g1, g2, s1, s2, b1, b2 = (b.ada_gss + gss).float().unbind(2)
            x = x + _attention(b.sa, b.ln_wo_grad(x.float()) * (s1 + 1) + b1, sched, model.rope2d_freqs_grid, si,
                               seen, beside, readers, push).float() * g1
            y = b.ca_norm(x)
            if len(words) and 3 <= n < 16:
                reads = reads + ca_probs(b, y[:1], kv).mean(0)[:, list(words)].sum(-1)
            n += 1
            x = x + b.ca(y, text).float() * b.ca_gamma
            x = x + b.ffn(b.ln_wo_grad(x.float()) * (s2 + 1) + b2).float() * g2
    return x, reads


@torch.no_grad()
def draw(model, vae, canvas, area, prompt, *, copied, source=None, look_from=6, beside=64, readers=2, push=1.0, seed=0, cfg=4.0, tau=0.5,
         stop=0, words=(), notes=None):
    """canvas [3,H,W] in -1..1. area [H,W] 0/1: where the prompt draws. prompt: text features [n,c].
    copied: the first `copied` scales come from the canvas.
    source: None, or (picture, object mask, prompt features): after `look_from` scales the drawn cells also read
    the object cells of this picture. Returns the drawn picture [3,H,W]."""
    dev, sched = canvas.device, [(1, h, w) for h, w in SCALES]
    up, down = vae.quantizer.z_interplote_up, vae.quantizer.z_interplote_down
    codes = lambda b: _codes_from_bits(vae, b.float())
    encode = lambda z: [codes(b.to(dev).reshape(1, 1, h, w, -1)) for b, (_, h, w) in
                        zip(vae.encode(z[None], scale_schedule=sched)[3], sched)]
    known = encode(canvas)
    goal = sum(_upsample_codes(c, sched[-1], up) for c in known)
    texts = [prompt, model.cfg_uncond[:prompt.shape[0]].to(prompt)]
    if source is not None:
        texts.append(source[2])
        theirs, their_total, cells = encode(source[0]), 0, []
    enc = [encode_text(model, t.float()) for t in texts]
    cond, text = torch.cat([c.float() for c, _ in enc]), pack_kv([k.float() for _, k in enc])
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    at = lambda m, h, w: F.adaptive_max_pool2d(m[None, None].float(), (h, w)) > 0
    rng, total = torch.Generator().manual_seed(int(seed)), 0
    x = cond[:, None] + model.pos_start.expand(len(texts), 1, -1)
    _reset_kv_cache(model, True)
    try:
        for si, (_, h, w) in enumerate(sched):
            seen = None
            if source is not None:
                cells.append(at(source[1], h, w).flatten())
                seen = torch.cat(cells).nonzero()[:, 0] if si >= look_from else None
            x, reads = _forward(model, x.float(), gss, sched, si, text, seen, beside, readers, push,
                                words, enc[0][1].float())
            if si < copied:
                here = known[si]
            else:                                                # outside: close the remaining gap to the canvas
                gap = F.interpolate(goal - total, size=(1, h, w), mode=down).permute(0, 2, 3, 4, 1)
                lg = model.get_logits(x[:2], cond[:2]).float().reshape(2, h * w, -1, 2)
                if notes is not None:                            # how much the prompt matters in each cell
                    lp = lg.log_softmax(-1)
                    notes[si + 1] = (lp[0].exp() * (lp[0] - lp[1])).sum((1, 2)).view(h, w).cpu()
                    if len(words):
                        notes[f'read{si + 1}'] = reads.view(h, w).cpu()
                p = ((lg[1] + cfg * (lg[0] - lg[1])) / tau).softmax(-1)[..., 1]
                new = codes((torch.rand(p.shape, generator=rng).to(dev) < p).view(1, 1, h, w, -1))
                here = torch.where(at(area, h, w)[:, :, None], new, codes(gap > 0))
            total = total + _upsample_codes(here, sched[-1], up)
            if si + 1 == (stop or len(sched)):
                break
            x = bits_to_tokens(model, total, sched[si + 1], up).repeat(2, 1, 1)
            if source is not None:
                their_total = their_total + _upsample_codes(theirs[si], sched[-1], up)
                x = torch.cat([x, bits_to_tokens(model, their_total, sched[si + 1], up)])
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


def cut_out(reads, picture, n=256):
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
    solid = np.isin(label, 1 + np.flatnonzero(size >= 0.05 * size.max())) & (label > 0)
    solid = torch.from_numpy(solid).to(soft)
    near = F.max_pool2d(solid[None, None], 5, 1, 2)[0, 0]
    soft = torch.maximum(soft * near, 1 - F.max_pool2d(1 - solid[None, None], 5, 1, 2)[0, 0])
    return F.interpolate(soft[None, None], size=picture.shape[1:], mode='bilinear')[0, 0]


def same_colours(drawn, obj, image, mask):
    """Give the drawn object the mean and the spread of the source object's colours (each channel)."""
    a, b = drawn[:, obj > 0.8], image[:, mask > 0.5]
    if a.shape[1] < 100 or b.shape[1] < 100:
        return drawn
    gain = (b.std(1) / a.std(1).clamp_min(1e-3)).clamp(0.5, 2)
    return ((drawn - a.mean(1)[:, None, None]) * gain[:, None, None] + b.mean(1)[:, None, None]).clamp(-1, 1)


def same_place(obj, mask):
    """Grid that moves the sketched object to the size (area), the bottom line and the middle of the source object."""
    H, W = mask.shape

    def look(m):
        ys, xs = (m > 0.5).nonzero().T
        return float((m > 0.5).sum()), float(ys.max()), float(ys.min()), float(xs.float().mean()), float(xs.min()), \
            float(xs.max())
    if not bool((obj > 0.5).any()):
        return None
    (A, bottom, _, middle, _, _), (a, b, top, m, l, r) = look(mask), look(obj)
    s = min(max((A / a) ** 0.5, 0.5), 2.0, 0.98 * bottom / max(b - top, 1), 0.98 * W / max(r - l, 1))
    x = min(max(middle, (m - l) * s + 1), W - 1 - (r - m) * s)  # stay inside the picture
    yy, xx = torch.meshgrid(torch.arange(H, device=obj.device).float(), torch.arange(W, device=obj.device).float(),
                            indexing='ij')
    return torch.stack([((xx - x) / s + m + 0.5) / W * 2 - 1, ((yy - bottom) / s + b + 0.5) / H * 2 - 1], -1)[None]


@torch.no_grad()
def how_likely(model, vae, picture, texts, last=10):
    """The model's own score of a finished picture: mean log-probability of its bits under each prompt, [n, 64, 64]."""
    sched = [(1, h, w) for h, w in SCALES]
    bits = [b.to(picture.device).reshape(1, h * w, -1) for b, (_, h, w) in
            zip(vae.encode(picture[None], scale_schedule=sched)[3], sched[:last])]
    up, total, score, n = vae.quantizer.z_interplote_up, 0, 0, len(texts)
    enc = [encode_text(model, t.float()) for t in texts]
    cond, text = torch.cat([c.float() for c, _ in enc]), pack_kv([k.float() for _, k in enc])
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    x = cond[:, None] + model.pos_start.expand(n, 1, -1)
    _reset_kv_cache(model, True)
    try:
        for si, (_, h, w) in enumerate(sched[:last]):
            x, _ = _forward(model, x.float(), gss, sched, si, text, None, 0)
            if si:
                lp = model.get_logits(x, cond).float().reshape(n, h * w, -1, 2).log_softmax(-1)
                lp = lp.gather(-1, bits[si].long()[..., None].expand(n, -1, -1, 1))[..., 0].mean(-1)
                score = score + F.interpolate(lp.view(1, n, h, w), size=(64, 64), mode='bilinear')[0] / (last - 1)
            total = total + _upsample_codes(_codes_from_bits(vae, bits[si].view(1, 1, h, w, -1).float()), sched[-1], up)
            if si + 1 < last:
                x = bits_to_tokens(model, total, sched[si + 1], up).repeat(n, 1, 1)
    finally:
        _reset_kv_cache(model, False)
    return score


def shown(new, old, area, top=0.05):
    """How clearly does a picture show the edit? How much more it fits the target than the source prompt, compared with
    the source picture, in the clearest places of the area. new, old: `how_likely` of [target, source prompt]."""
    d = F.avg_pool2d(((new[0] - new[1]) - (old[0] - old[1]))[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    d = d[F.adaptive_avg_pool2d(area[None, None], d.shape)[0, 0] > 0.5]
    return 1000 * float(d.sort(descending=True)[0][:max(4, int(top * d.numel()))].mean()) if d.numel() else 0.0


def simple_edit(model, vae, image, mask, source_prompt, target_prompt, retain_object, *, words=(), copied=3, keep=4,
                rough=1, sketch=None, paint=True, rim=0.015, margin=0.04, place=None, notes=None, **k):
    """image [3,H,W] in -1..1, mask [H,W] 0/1, prompts: text features [n,c], words: places of the object words in the
    target prompt. Returns the edited image."""
    notes = {} if notes is None else notes
    both = [target_prompt, source_prompt]
    if not (retain_object if place is None else place):          # the place stays
        area = grown(mask, rim)
        out = paste(image, draw(model, vae, image, area, target_prompt, copied=copied, **k), area)
        notes['gain'] = shown(how_likely(model, vae, out, both), how_likely(model, vae, image, both), mask)
        return out
    source = (image, mask, source_prompt)
    new = draw(model, vae, image, torch.ones_like(mask), target_prompt, copied=rough, words=words, stop=10, notes=notes,
               source=source if sketch else None, seed=k.get('seed', 0), **(sketch or {}))     # 1. sketch the new pose
    obj = cut_out([notes[f'read{s}'].to(image) for s in (8, 9, 10)], new)
    grid = same_place(obj, mask)
    if grid is None:
        return image
    move = lambda z: F.grid_sample(z[None], grid.to(z), mode='bilinear', padding_mode='zeros', align_corners=False)[0]
    placed, obj = move(same_colours(new, obj, image, mask) if retain_object else new), move(obj[None])[0]
    canvas = obj * placed + (1 - obj) * clean_plate(image, mask)                   # 2. place it on the empty scene
    notes.update(sketch=new, canvas=canvas)
    notes['gain'] = shown(how_likely(model, vae, canvas, both), how_likely(model, vae, image, both),
                          torch.maximum(obj, mask))
    if not paint:
        return canvas
    area = grown((obj > 0.3).float(), margin)
    out = draw(model, vae, canvas, area, target_prompt, copied=keep, look_from=keep, source=source, **k)     # 3. paint
    return paste(canvas, out, area)
