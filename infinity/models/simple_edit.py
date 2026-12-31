"""Simple image editing with a next-scale model. Nothing is trained.

The model draws 13 scales, from rough (place, pose, main colour) to fine (fur, face, texture). One drawing step does
everything: copy the first scales from a picture, draw the other scales from the target prompt, inside an area.

  retain_object = False   a new object in the same place:   the shape comes from the source, the look from the prompt.
  retain_object = True    the same object in a new pose:    the shape comes from the prompt, the look from the source
                          (its real head, its real colours).

One rule for both: keep as much of the source as possible, and let go step by step until the edit shows.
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

# From "keep the most" to "let go the most". The first step in which the edit shows is the result.
NEW_OBJECT = (dict(copied=3), dict(copied=2))
NEW_POSE = (dict(keep_head=True, copied=2),                      # the real head, a new body
            dict(keep_head=False, copied=4),                     # the old pose, new details (a yawn, closed eyes)
            dict(keep_head=True, copied=1),                      # the real head, a body that is quite different
            dict(keep_head=False, copied=2),                     # a new pose, the head too
            dict(keep_head=False, copied=1))
VISIBLE = 32.0                                                   # from this score on, the edit shows
ONE_HEAD = 0.7                                                   # below this the model has drawn a second head


def _attention(sa, x, sched, rope, si):
    """Self-attention over all scales so far."""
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
    return sa.proj(sdpa(q, k, v, scale=sa.scale).transpose(1, 2).reshape(B, L, C))


def _forward(model, x, gss, sched, si, text, words=(), kv=None):
    """One scale through all blocks. Returns features and where the object words are read (blocks 4-16)."""
    reads, n = 0, 0
    for ci, chunk in enumerate(_chunks(model)):
        if ci == 0 or not model.add_lvl_embeding_only_first_block:
            x = model.add_lvl_embeding(x, si, sched, need_to_pad=0)
        for b in chunk:
            with torch.autocast('cuda', enabled=False):
                g1, g2, s1, s2, b1, b2 = (b.ada_gss + gss).float().unbind(2)
            x = x + _attention(b.sa, b.ln_wo_grad(x.float()) * (s1 + 1) + b1, sched, model.rope2d_freqs_grid,
                               si).float() * g1
            y = b.ca_norm(x)
            if len(words) and 3 <= n < 16:
                reads = reads + ca_probs(b, y[:1], kv).mean(0)[:, list(words)].sum(-1)
            n += 1
            x = x + b.ca(y, text).float() * b.ca_gamma
            x = x + b.ffn(b.ln_wo_grad(x.float()) * (s2 + 1) + b2).float() * g2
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
            x, r = _forward(model, x.float(), gss, sched, si, text, words, enc[0][1].float())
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


def head_of(reads, mask, share=0.2, n=256):
    """The part by which the model recognises the object: the strongest `share` of its object-word map."""
    w = F.interpolate(reads[None, None].float(), size=(n, n), mode='bilinear')[0, 0]
    m = F.interpolate(mask[None, None].float(), size=(n, n), mode='area')[0, 0] > 0.5
    v = w[m].sort(descending=True)[0]
    label, k = ndimage.label(((w >= v[int(share * v.numel())]) & m).cpu().numpy())
    peak = F.avg_pool2d(w[None, None], 13, 1, 6)[0, 0] * m
    y, x = divmod(int(peak.argmax()), n)
    part = label == (label[y, x] or 1 + np.bincount(label.ravel())[1:].argmax())
    part = ndimage.binary_fill_holes(ndimage.binary_dilation(part, iterations=4)) & m.cpu().numpy()
    return F.interpolate(torch.from_numpy(part).to(w)[None, None], size=mask.shape, mode='bilinear')[0, 0]


def at_head(reads, obj, head, share=0.2):
    """How much of the strongest `share` of the object-word places of the object lies at the head."""
    small = lambda z: F.interpolate(z[None, None].float(), size=(128, 128), mode='area')[0, 0]
    w = sum(F.interpolate((r / r.mean())[None, None].float(), size=(128, 128), mode='bilinear') for r in reads)[0, 0]
    o, h = small(obj) > 0.5, F.max_pool2d(small(head)[None, None], 7, 1, 3)[0, 0] > 0.5
    if int(o.sum()) < 20:
        return 0.0
    top = (w >= w[o].sort(descending=True)[0][int(share * int(o.sum()))]) & o
    return float((top & h).sum() / top.sum())


@torch.no_grad()
def how_likely(model, vae, picture, texts, last=10, words=()):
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
            x, r = _forward(model, x.float(), gss, sched, si, text, words, enc[0][1].float())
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


def new_object(model, vae, image, mask, prompt, words, head, empty, *, copied, seed=0):
    """retain_object = False. The first scales keep the place and the shape of the source, the prompt draws the rest."""
    area = grown(mask, 0.015)
    out = paste(image, draw(model, vae, image, area, prompt, copied=copied, seed=seed), area)
    return out, mask, None, lambda: out


def new_pose(model, vae, image, mask, prompt, words, head, empty, *, copied, keep_head, seed=0):
    """retain_object = True. The prompt draws a new body for the real head, in the colours of the real body.
    Returns the sketch on the real scene, where to judge it, the share of the object words read at the head, and the
    function that paints the sketch."""
    head, area, reads = head if keep_head else torch.zeros_like(head), grown(mask, 0.06), {}
    if keep_head:                                                # the background next to the head stays, too
        area = area * (1 - grown(head, 0.1) * (1 - grown(mask, 0.01)))
    put, real = (lambda scene: head * image + (1 - head) * scene), mask * (1 - head)
    outline = lambda picture: cut_out([reads[s] for s in (8, 9, 10)], picture, crumbs=0.2)

    sketch = draw(model, vae, image, area, prompt, copied=copied, fixed=head, words=words, reads=reads, stop=10,
                  seed=seed)                                     # 1. sketch the pose
    obj = torch.maximum(outline(sketch), head)
    here = at_head([reads[s] for s in (8, 9, 10)], obj, head) if keep_head else None
    body = same_colours(sketch, obj * (1 - head), image, real)
    canvas = put(obj * body + (1 - obj) * empty)                 # 2. put it on the real scene

    def paint():                                                 # 3. join head, body and ground
        area = grown((obj > 0.3).float(), 0.03)
        out = draw(model, vae, canvas, area, prompt, copied=4, fixed=head, words=words, reads=reads, seed=seed)
        body = outline(out) * (1 - head)
        out = body * same_colours(out, body, image, real) + (1 - body) * out
        return put(paste(canvas, out, area))
    return canvas, torch.maximum(obj, mask), here, paint


def simple_edit(model, vae, image, mask, source_prompt, target_prompt, retain_object, *, words, source_words,
                steps=None, visible=VISIBLE, seed=0, notes=None):
    """image [3,H,W] in -1..1, mask [H,W] 0/1, prompts: text features [n,c], words / source_words: places of the object
    words in the target / source prompt. Returns the edited image."""
    tries, texts = [], [target_prompt, source_prompt]
    before, reads = how_likely(model, vae, image, texts[::-1], words=source_words)
    head, edit = head_of(reads, mask), new_pose if retain_object else new_object
    own, empty = at_head([reads], mask, head), None
    if retain_object:                                            # the scene without the object and its narrow gaps
        empty = clean_plate(image, torch.maximum(mask, 1 - grown(1 - grown(mask, 0.05), 0.05)))
    score = lambda picture, where: shown(how_likely(model, vae, picture, texts), before.flip(0), where)
    for step in steps or (NEW_POSE if retain_object else NEW_OBJECT):
        rough, where, here, paint = edit(model, vae, image, mask, target_prompt, words, head, empty, seed=seed,
                                         **step)
        gain, ok = score(rough, where), here is None or here >= ONE_HEAD * own     # read at the real head, only there
        tries.append((ok and gain >= visible, ok, gain, paint, rough, where))
        if tries[-1][0]:
            break
    best = max(range(len(tries)), key=lambda i: tries[i][:3])
    out = tries[best][3]()
    if notes is not None:
        notes.update(gains=[t[2] for t in tries], ok=[t[1] for t in tries], step=best,
                     gain=score(out, tries[best][5]), **{f'rough{i}': t[4] for i, t in enumerate(tries)})
    return out
