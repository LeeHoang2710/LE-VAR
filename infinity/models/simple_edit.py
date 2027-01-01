"""Sketch, cut out, paint: image editing with a next-scale model. Nothing is trained.

The model draws 13 scales, from rough (place, pose, main colour) to fine (fur, face, texture). Every edit is made in the
same three steps:

  1. Sketch    The target prompt draws the first 10 scales; only the first 1 to 3 are copied from the source.
  2. Cut out   The object is cut out of the sketch (where the model reads its words) and put into the source picture:
               the canvas. An old object that disappears is taken away first.
  3. Paint     The rough scales of the canvas are copied, and the prompt draws the others: light, edges, texture. First
               the whole picture is painted, then the object again, close up.

What the sketch gives and what the source gives depends on the edit:

  new object   (cat -> dog)             shape and light from the source, colours and texture from the sketch
  new part     (cat -> cat with a hat)  the new part from the sketch, all the rest from the source
  new pose     (cat -> sitting cat)     the pose from the sketch; place, colours and look from the source object: every
                                        cell of the drawn object finds the same part of the source object with the
                                        model's own features, and reads its look there (self-attention)

retain_object = True is a new pose. Else the words of the two prompts tell whether something disappears (new object) or
not (new part). When there are several canvases, the most careful one that shows the edit is painted.
"""
import cv2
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
PART_BLOCK, PART_SCALE = 8, 10          # where the features tell the parts of an object
SKETCH = 10                             # scales of a sketch
SKETCHES = 4                            # sketches per number of copied scales
SHOWS, COMPLETE = 2 / 3, 0.9            # a sketch must show the edit so clearly and be so complete (share of the best)
GUIDE, PUSH = 4.0, (4.0, 2.0)           # how strongly a drawing follows the prompt; how strongly the sketch (of a new
                                        # pose, of a new part) leaves the source prompt
NEW_OBJECT, NEW_PART, FREE = (2,), (3, 2, 1), (2, 1)             # copied scales of the sketches, from careful to free
SMOOTH = 0.06                           # details smaller than this share of the picture are texture
STEP = 0.7                              # size of the picture after the step back
PAINT, NEARLY = 4, 6                    # copied scales of the painting; the same for a nearly right picture
HOLD = 7                                # an object that stays the same follows the canvas until this scale
LOOK_FROM, LOOK_TO = 9, 11              # scales that read the source: rougher ones would move heads, finer ones copy blur
LOOK = 0.85                             # share of the values that is read from the source; half of it if a match is unsure
UNSURE = 0.1                            # how much the colour of an unsure match counts
VISIBLE, CLEAR = 24.0, 0.75             # smallest score of a visible edit; share of the best score that is clear enough
HALF, SCENE = 0.5, 1 / 3                # "most of it"; so much of a background is a new scene


# ---------------------------------------------------------------------------------------------- the model


def exact_cells(k, here, there, grid):
    """The matches come from a 32 x 32 grid. On a finer grid they are too rough: there a drawn cell looks at the matched
    source cell and its 8 neighbours, and takes the one with the most similar key. k: keys [rows,heads,cells,d], last
    row = source; grid: (h, w, object cells of the source)."""
    h, w, inside = grid
    if h < SCALES[PART_SCALE - 1][0]:
        return there
    d = torch.arange(-1, 2, device=k.device)
    dy, dx = (z.flatten() for z in torch.meshgrid(d, d, indexing='ij'))
    y, x = (there // w)[:, None] + dy, (there % w)[:, None] + dx
    at = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
    good = (y >= 0) & (y < h) & (x >= 0) & (x < w) & inside[at]
    good[:, 4] = True                                            # the match itself is always allowed
    like = torch.cat([torch.einsum('hnd,hnkd->nk', k[0][:, i].float(), k[-1][:, j].float())
                      for i, j in zip(here.split(256), at.split(256))])
    return at.gather(1, like.masked_fill(~good, -1e9).argmax(1, keepdim=True))[:, 0]


def _attention(sa, x, sched, rope, si, look=None):
    """Self-attention over all scales so far. look: (cells, matched source cells, how much, grid): the last row is the
    source, and the other rows take this share of the values of these cells from it."""
    B, L, C = x.shape
    qkv = F.linear(x, sa.mat_qkv.weight, torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias)))
    q, k, v = qkv.view(B, L, 3, sa.num_heads, sa.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    q = F.normalize(q, dim=-1, eps=1e-12) * sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
    k = F.normalize(k, dim=-1, eps=1e-12)
    if look is not None:
        here, there, much, grid = look
        v, much = v.clone(), much[:, None].to(v.dtype)
        v[:-1, :, here] = (1 - much) * v[:-1, :, here] + much * v[-1:, :, exact_cells(k, here, there, grid)]
    q, k = apply_rotary_emb(q, k, sched, rope, sa.pad_to_multiplier, sa.rope2d_normalized_by_hw, si)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if sa.cached_k is not None:
        k, v = torch.cat((sa.cached_k, k), 2), torch.cat((sa.cached_v, v), 2)
    sa.cached_k, sa.cached_v = (k, v) if si + 1 < len(sched) else (None, None)     # nothing reads the last scale later
    return sa.proj(sdpa(q, k, v, scale=sa.scale).transpose(1, 2).reshape(B, L, C))


def _forward(model, x, gss, sched, si, text, first=None, taps=None, look=None):
    """One scale through all blocks. Returns features and, with `first` (text features of the first row), how strongly
    every cell reads every word, [cells, words] (blocks 4-16)."""
    reads, n = 0, 0
    for ci, chunk in enumerate(_chunks(model)):
        if ci == 0 or not model.add_lvl_embeding_only_first_block:
            x = model.add_lvl_embeding(x, si, sched, need_to_pad=0)
        for b in chunk:
            with torch.autocast('cuda', enabled=False):
                g1, g2, s1, s2, b1, b2 = (b.ada_gss + gss).float().unbind(2)
            x = x + _attention(b.sa, b.ln_wo_grad(x.float()) * (s1 + 1) + b1, sched, model.rope2d_freqs_grid,
                               si, look).float() * g1
            y = b.ca_norm(x)
            if first is not None and 3 <= n < 16:
                reads = reads + ca_probs(b, y[:1], first).mean(0).float()
            n += 1
            x = x + b.ca(y, text).float() * b.ca_gamma
            x = x + b.ffn(b.ln_wo_grad(x.float()) * (s2 + 1) + b2).float() * g2
            if taps is not None and (si + 1, n) == (PART_SCALE, PART_BLOCK):
                taps['parts'] = x[0].float()
    return x, reads


@torch.no_grad()
def draw(model, vae, canvas, area, prompt, *, copied, held=(), look=None, away=None, reads=None,
         stop=len(SCALES), seed=0, tau=0.5):
    """The one drawing step. canvas [3,H,W] in -1..1, area [H,W] 0/1: where the prompt draws, prompt: features [n,c].
    copied: the first `copied` scales come from the canvas; outside the area all of them follow the canvas.
    held: see `hold`: until scale HOLD these parts follow the canvas, too.
    look: (source image, source prompt, matched source cells, sure, source mask): see `match`. The source runs along as
    one more row, and from scale LOOK_FROM to LOOK_TO the matched cells take a part of their self-attention values from
    it (face, markings, fur).
    away: (prompt, strength): the drawing also moves away from this prompt.
    reads: a dict that receives where the words of the prompt are read, per scale [words,h,w]. Returns the picture."""
    dev, sched = canvas.device, [(1, h, w) for h, w in SCALES]
    up, down = vae.quantizer.z_interplote_up, vae.quantizer.z_interplote_down
    codes = lambda b: _codes_from_bits(vae, b.float())
    split = lambda z: [codes(b.to(dev).reshape(1, 1, h, w, -1)) for b, (_, h, w) in
                       zip(vae.encode(z[None], scale_schedule=sched)[3], sched)]
    small = lambda m, h, w: F.adaptive_avg_pool2d(m[None, None].float(), (h, w))
    texts = [prompt, model.cfg_uncond[:prompt.shape[0]].to(prompt)] + ([] if away is None else [away[0]])
    known, rows = split(canvas), len(texts)
    goal, total = sum(_upsample_codes(c, sched[-1], up) for c in known), 0
    if look is not None:
        theirs, other, texts = split(look[0]), 0, texts + [look[1]]
    enc = [encode_text(model, t.float()) for t in texts]
    cond, text = torch.cat([c.float() for c, _ in enc]), pack_kv([k.float() for _, k in enc])
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    rng = torch.Generator().manual_seed(int(seed))
    x = cond[:, None] + model.pos_start.expand(len(texts), 1, -1)
    _reset_kv_cache(model, True)
    try:
        for si, (_, h, w) in enumerate(sched):
            take = None
            if look is not None and LOOK_FROM <= si + 1 <= LOOK_TO:
                here, there, sure = on_grid(look[2], look[3], h, w)
                take = (here, there, LOOK * sure.clamp(min=HALF), (h, w, small(look[4], h, w).flatten() > 0.4))
            x, r = _forward(model, x.float(), gss, sched, si, text, enc[0][1].float() if reads is not None else None,
                            look=take)
            if reads is not None:
                reads[si + 1] = r.T.reshape(-1, h, w)
            if si < copied:
                here = known[si]
            else:
                lg = model.get_logits(x[:rows], cond[:rows]).float().reshape(rows, h * w, -1, 2)
                lg = lg[1] + GUIDE * (lg[0] - lg[1]) + (away[1] * (lg[0] - lg[2]) if away is not None else 0)
                p = (lg / tau).softmax(-1)[..., 1]
                new = codes((torch.rand(p.shape, generator=rng).to(dev) < p).view(1, 1, h, w, -1))
                on = small(area, h, w) > 0
                for part, most in held if si < HOLD else ():
                    on = on & (small(part, h, w) < most)
                gap = F.interpolate(goal - total, size=(1, h, w), mode=down).permute(0, 2, 3, 4, 1)
                here = torch.where(on[:, :, None], new, codes(gap > 0))                # outside: back to the canvas
            total = total + _upsample_codes(here, sched[-1], up)
            if si + 1 == stop:
                break
            x = bits_to_tokens(model, total, sched[si + 1], up).repeat(rows, 1, 1)
            if look is not None:
                other = other + _upsample_codes(theirs[si], sched[-1], up)
                x = torch.cat([x, bits_to_tokens(model, other, sched[si + 1], up)])
    finally:
        _reset_kv_cache(model, False)
    return vae.decode(total.squeeze(-3))[0].float().clamp(-1, 1)


@torch.no_grad()
def how_likely(model, vae, picture, texts, last=10, taps=None, reads=None):
    """The model's own score of a finished picture: mean log-probability of its bits under each prompt, [n, 64, 64].
    reads: a dict that receives where the words of the first prompt are read, per scale [words,h,w]."""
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
            x, r = _forward(model, x.float(), gss, sched, si, text, enc[0][1].float() if reads is not None else None,
                            taps)
            if reads is not None:
                reads[si + 1] = r.T.reshape(-1, h, w)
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


def edit_map(new, old):
    """Where does a picture show the edit? How much more it fits the target than the source prompt, compared with the
    source picture. new, old: `how_likely` of [target, source prompt]."""
    return 1000 * ((new[0] - new[1]) - (old[0] - old[1]))


def shown(new, old, area, top=0.05):
    """How clearly does a picture show the edit? The mean of the edit map in the clearest places of the area."""
    d = F.avg_pool2d(edit_map(new, old)[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    d = d[F.adaptive_avg_pool2d(area[None, None], d.shape)[0, 0] > 0.5]
    return float(d.sort(descending=True)[0][:max(4, int(top * d.numel()))].mean()) if d.numel() else 0.0


# ---------------------------------------------------------------------------------------------- masks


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


def smoothed(image, mask, by=SMOOTH):
    """The image without texture inside the mask: every pixel is the mean of its neighbours in the mask."""
    r = int(round(by * image.shape[-1]))
    z = torch.cat([image * mask, mask[None]])[None]
    for _ in range(2):
        z = F.avg_pool2d(F.pad(z, [r] * 4), 2 * r + 1, 1)
    return torch.where(mask > 0.5, z[0, :3] / z[0, 3:].clamp_min(1e-6), image)


def closed(mask, by=0.05):
    """The mask with its narrow gaps filled."""
    return torch.maximum(mask, 1 - grown(1 - grown(mask, by), by))


def no_dots(mask, by=0.005):
    """The mask with its tiny holes filled; its edge stays as it is."""
    r = max(1, int(round(by * mask.shape[-1])))
    wide = lambda m: F.max_pool2d(F.pad(m, [r] * 4, mode='replicate'), 2 * r + 1, 1)
    return torch.maximum(mask, 1 - wide(1 - wide(mask[None, None].float())))[0, 0]


def hold(obj):
    """What follows the canvas a little longer than the first scales: the object, so that it keeps its shape, and the
    scene, so that it stays clean. Only the edge between them is free: [(mask, share of a cell that is enough), ...]."""
    return (obj, 0.5), (1 - grown((obj > 0.3).float(), 0.03), 0.9)


def no_crumbs(on, inside, least=0.1):
    """Without the pieces and the holes that are much smaller than the largest one."""
    on, inside = on.cpu().numpy(), inside.cpu().numpy()
    for _ in range(2):                                           # the pieces first, then the holes
        label, k = ndimage.label(on)
        if k:
            size = np.bincount(label.ravel(), minlength=k + 1)[1:]
            on = np.isin(label, 1 + np.flatnonzero(size >= least * size.max())) & (label > 0)
        on = inside & ~on
    return torch.from_numpy(on)


def word_map(reads, words, n=256):
    """Where the object words are read clearly more than in the background: > 0, [n,n]."""
    m = sum(F.interpolate(r[None, None], size=(n, n), mode='bilinear') / r.mean()
            for r in (reads[k][words].sum(0) for k in range(8, SKETCH + 1)))[0, 0].double()
    v = m.flatten().sort()[0]                                    # Otsu: the best split into object and background
    c, s = torch.arange(1, len(v), device=v.device), v.cumsum(0)[:-1]
    low, high = s / c, (v.sum() - s) / (len(v) - c)
    k = int((c * (len(v) - c) * (high - low) ** 2).argmax())
    return m - (v[k] + low[k]) / 2


def part_map(a, b, mask, n=256):
    """Where a drawn picture looks more like the source object than like the source background: > 0, [n,n]. a, b:
    features of the cells of the drawn picture and of the source, mask: the source object."""
    k = int(a.shape[0] ** 0.5)
    m = F.adaptive_avg_pool2d(mask[None, None], k).flatten()
    a, b = (F.normalize(f - f.mean(0), dim=-1) for f in (a.double(), b.double()))
    like = lambda on: (a @ b[on].T).topk(3, dim=1)[0].mean(1) if int(on.sum()) >= 3 else a.new_zeros(k * k)
    return F.interpolate((like(m > 0.8) - like(m < 0.05)).view(1, 1, k, k), size=(n, n), mode='bilinear')[0, 0]


def cut_out(picture, *maps, crumbs=0.2):
    """Soft object mask of a drawn picture. maps [n,n]: > 0 on the object. They give a rough mask; GrabCut (Rother et
    al., 2004) then finds the exact edge by the colours. Two maps together are trusted more than one: the half of the
    rough mask where they are strongest belongs to the object for certain."""
    z = sum(m / m.std().clamp_min(1e-9) for m in maps).cpu().numpy()
    n = len(z)
    label, k = ndimage.label(ndimage.binary_fill_holes(z > 0))
    size = np.bincount(label.ravel(), minlength=k + 1)[1:] if k else np.zeros(1)
    rough = np.isin(label, 1 + np.flatnonzero(size >= crumbs * size.max())) & (label > 0)
    if not rough.any():
        return torch.zeros_like(picture[0])
    guess = np.full(z.shape, cv2.GC_BGD, np.uint8)
    guess[ndimage.binary_dilation(rough, iterations=6)] = cv2.GC_PR_BGD
    guess[rough] = cv2.GC_PR_FGD
    if len(maps) > 1:
        guess[rough & (z > np.median(z[rough]))] = cv2.GC_FGD
    if not rough.all():
        small = F.interpolate(picture[None], size=(n, n), mode='area')[0].permute(1, 2, 0)
        cv2.setRNGSeed(0)
        cv2.grabCut(((small + 1) * 127.5).clamp(0, 255).byte().cpu().numpy(), guess, None, np.zeros((1, 65)),
                    np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    obj = torch.from_numpy(np.isin(guess, (cv2.GC_FGD, cv2.GC_PR_FGD))).to(picture)[None, None]
    return F.interpolate(F.avg_pool2d(obj, 3, 1, 1), size=picture.shape[1:], mode='bilinear')[0, 0]


# ---------------------------------------------------------------------------------------------- what the words say


def compare_words(tokenizer, source, target):
    """The words of the two prompts side by side: a list of (places in the source prompt, places in the target prompt).
    A new word has no place in the source prompt, a removed word has none in the target prompt."""
    skip = set('a an the of with on in and is are to its at by from between into next photo it'.split())

    def split(text):
        words = []
        for k, piece in enumerate(tokenizer.convert_ids_to_tokens(tokenizer(text).input_ids)):
            if piece == '</s>':
                break
            if piece.startswith('\u2581') or not words or piece in ',.;':
                words.append(['', []])
            words[-1][0] += piece.strip('\u2581')
            words[-1][1].append(k)
        words = [(w.lower().strip('.,;'), at) for w, at in words]
        one = lambda w: w[:-1] if len(w) > 3 and w.endswith('s') and not w.endswith('ss') else w     # bananas = banana
        return [(one(w), at) for w, at in words if w and w not in skip]
    s, t = split(source), split(target)
    known = {w for w, _ in s}
    return [(at, [k for v, b in t if v == w for k in b]) for w, at in s] + [([], at) for w, at in t if w not in known]


def what_changes(model, vae, image, mask, source_prompt, words, n=64):
    """The model reads the source picture. words: see `compare_words`. Returns
    kept:   the words of the source object that are also in the target prompt (places there),
    apart:  the words of the prompt (places there) whose things lie mostly outside the mask,
    share:  how much of the source object lies inside the mask,
    old:    the source object in the mask [H,W],
    change: the places of the mask where it disappears [H,W]: they read the removed words of the object more than the
            kept ones. If the two groups are not clearly apart, all places go to the stronger one."""
    reads = {}
    how_likely(model, vae, image, [source_prompt], reads=reads)
    r = sum(F.interpolate(reads[k][None], size=(n, n), mode='bilinear')[0] for k in range(8, SKETCH + 1)) / 3
    m = F.adaptive_avg_pool2d(mask[None, None], n)[0, 0]
    words = [(r[s].sum(0), s, t) for s, t in words if s]
    above = [(z - z.median()).clamp_min(0) for z, _, _ in words]
    share = [float((z * m).sum() / z.sum().clamp_min(1e-9)) for z in above]
    apart = [k for (_, _, t), a in zip(words, share) if a < HALF for k in t]
    words = [w for w, a in zip(words, share) if a >= HALF * max(share)]                  # the words of the object
    kept, theirs = ([k for w in words for k in w[i]] for i in (2, 1))
    old = cut_out(image, word_map(reads, theirs)) * mask
    gone, stay = [z for z, _, t in words if not t], [z for z, _, t in words if t]
    if not gone or not stay:
        return kept, apart, max(share), old, mask * float(bool(gone))
    gone, stay = sum(gone).clamp_min(1e-6), sum(stay).clamp_min(1e-6)
    more = F.avg_pool2d((gone / stay).log()[None, None], 3, 1, 1, count_include_pad=False)
    v = more[0, 0][m > 0.5]
    if v.numel() >= 8 and float(v.quantile(0.9)) > 0.4 and float(v.quantile(0.1)) < -0.5:
        more = F.interpolate(more, size=mask.shape, mode='bilinear')[0, 0]
        return kept, apart, max(share), old, no_crumbs((more > 0) & (mask > 0.5), mask > 0.5).to(mask)
    return kept, apart, max(share), old, mask * float((gone * m).sum() > (stay * m).sum())


# ---------------------------------------------------------------------------------------------- edit in place
# Every way to edit returns its canvas (the source picture with the cut-out in it), where to judge it, and a function
# that paints it.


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


def overlap(a, b):
    """The common area of two masks as a share of their whole area."""
    return float(torch.minimum(a, b).sum() / torch.maximum(a, b).sum().clamp_min(1))


def best_fit(tries, limits):
    """Which sketch is used? Every sketch has several marks, the most important one first. Each mark keeps only the
    sketches that reach the given share of the best one; the last mark decides."""
    for k, limit in enumerate(limits):
        best = max(t[k] for t in tries)
        tries = [t for t in tries if t[k] >= min(best, limit * best)]
    return max(tries, key=lambda t: t[len(limits)])[len(limits) + 1:]


def sketches(model, vae, picture, room, prompt, copies, *, away=None, seed=0):
    """Several sketches of the edit, from careful to free: (picture, where the words of the prompt are read). away: see
    `draw`. When the object itself changes, the sketch also moves away from the source prompt: without this push a
    "sitting flamingo" stands on its legs, because flamingos mostly do."""
    for copied in copies:
        for k in range(SKETCHES):
            reads = {}
            yield draw(model, vae, picture, room, prompt, copied=copied, away=away, reads=reads, stop=SKETCH,
                       seed=seed + k), reads


def new_object(model, vae, image, mask, prompts, words, change, *, clear, seed=0, notes=None):
    """The old object, or a part of it, is replaced: shape and light (the smooth part of the picture) come from the
    source, colours and texture (the fine part) from the sketch. words: the object in the sketch; change: the places
    where the old object disappears. The sketch is used whose object covers the old one best."""
    room, tries = grown(mask, 0.015), []
    for sketch, reads in sketches(model, vae, image, room, prompts[0], NEW_OBJECT, seed=seed):
        obj = cut_out(sketch, word_map(reads, words))
        tries.append((clear(sketch, mask), overlap(obj, change), sketch, obj * mask))
    sketch, obj = best_fit(tries, (SHOWS,))
    shape = smoothed(same_colours(image, change, sketch, obj), change)
    texture = (sketch - smoothed(sketch, obj)) * (obj > 0.5)
    canvas = paste(image, (shape + texture).clamp(-1, 1), change)
    area = room * grown(change, 0.02)
    if notes is not None:
        notes.update(sketch=sketch, sketched=[(round(t[0]), round(t[1], 2)) for t in tries])
    return canvas, change, lambda: paste(image, paint(model, vae, canvas, change, area, prompts[0], copied=PAINT,
                                                     seed=seed), area)


def new_part(model, vae, image, mask, prompts, words, whole, *, is_object, clear, copied, seed=0, notes=None):
    """Nothing disappears: only the new part (words) is cut out of the clearest sketch and put on the source. If it
    covers most of the source object, the object itself is drawn anew and the old one is taken away. If it covers a
    third of a background, the scene is drawn anew and the source object stays in front of it. whole: (words, mask) of
    the source object."""
    mask, (own, old) = no_dots(mask), whole
    room = grown(mask, 0.015)
    some = sketches(model, vae, image, room, prompts[0], (copied,), away=(prompts[1], PUSH[1]), seed=seed)
    sketch, reads = max(some, key=lambda t: clear(t[0], mask))
    obj, around = cut_out(sketch, word_map(reads, words)) * mask, image
    fresh, all_of, scene = obj, old if is_object else mask, False
    if float((obj * all_of).sum()) >= (HALF if is_object else SCENE) * float(all_of.sum()) > 0:
        if is_object:
            obj = torch.maximum(obj, cut_out(sketch, word_map(reads, words + own)) * mask)
            around = clean_plate(image, closed(grown(old, 0.02)) * mask)
            fresh = torch.maximum(obj, old)
        else:                                                    # the object that the sketch has drawn is taken away
            twin = torch.maximum(cut_out(sketch, word_map(reads, own)), 1 - mask) if own else 1 - mask
            sketch, obj, fresh, scene = clean_plate(sketch, closed(grown(twin, 0.02))), mask, mask, True
    canvas = obj * sketch + (1 - obj) * around
    area = room * grown((fresh > 0.3).float(), 0.03)
    if notes is not None:
        notes.update(sketch=sketch)

    def painted():
        if scene:
            return paste(image, draw(model, vae, canvas, area, prompts[0], copied=NEARLY, seed=seed), area)
        return paste(image, paint(model, vae, canvas, obj, area, prompts[0], copied=NEARLY, seed=seed), area)
    return canvas, mask * area, painted


def in_place(model, vae, image, mask, target_prompt, *, copied, seed=0):
    """The simplest edit: the prompt draws inside the mask."""
    room = grown(mask, 0.015)
    out = paste(image, draw(model, vae, image, room, target_prompt, copied=copied, seed=seed), room)
    return out, mask, lambda: out


# ---------------------------------------------------------------------------------------------- free sketch


def match(a, b, obj, mask, near=1.5):
    """Where in the source is the part that every sketch cell shows? a, b: features [n*n, c] of sketch and source.
    Cells are compared alone (an eye with an eye) and with their 8 neighbours (the left eye with the left eye). Returns
    for every cell the matched source cell (-1 = not an object cell) and whether the match holds both ways, [n*n]."""
    n = int(a.shape[0] ** 0.5)
    inside = lambda m, t: F.adaptive_avg_pool2d(m[None, None].float(), n)[0, 0].flatten() > t
    o, m = inside(obj, 0.3), inside(mask, 0.8)
    there, sure = torch.full((n * n,), -1, device=a.device), a.new_zeros(n * n)
    if int(o.sum()) < 4 or int(m.sum()) < 4:
        return there, sure

    f, g = (F.normalize(z.float() - z[on].float().mean(0), dim=-1) * on[:, None] for z, on in ((a, o), (b, m)))
    around = lambda z: F.normalize(F.unfold(z.T.reshape(1, -1, n, n), 3, padding=1)[0].T, dim=-1)
    sim = f[o] @ g[m].T + around(f)[o] @ around(g)[m].T          # the cell itself, and the cell with its neighbours
    best, back = sim.argmax(1), sim.argmax(0)
    yx = torch.stack(torch.meshgrid(torch.arange(n), torch.arange(n), indexing='ij'), -1).view(-1, 2).to(a)
    there[o] = m.nonzero()[:, 0][best]
    sure[o] = ((yx[o][back[best]] - yx[o]).norm(dim=1) <= near).float()
    return there, sure


def on_grid(there, sure, h, w):
    """The matches on the grid of another scale: (cells, their source cells, whether they are sure)."""
    n, dev = int(there.numel() ** 0.5), there.device
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing='ij')
    yy, xx = yy.flatten(), xx.flatten()
    cy, cx = ((yy + 0.5) / h * n).long(), ((xx + 0.5) / w * n).long()
    j = there[cy * n + cx]
    ty = (yy + (j // n - cy) * h / n).round().long().clamp(0, h - 1)
    tx = (xx + (j % n - cx) * w / n).round().long().clamp(0, w - 1)
    here = (j >= 0).nonzero()[:, 0]
    return here, (ty * w + tx)[here], sure[cy * n + cx][here].float()


def step_back(image, scene, mask):
    """The picture from a step back, with the object in the middle. The scene without the object goes on around it."""
    H, W = mask.shape
    yy, xx = (mask > 0.5).nonzero().T
    y, x = torch.meshgrid((torch.arange(H).to(mask) + 0.5) / H, (torch.arange(W).to(mask) + 0.5) / W, indexing='ij')
    y = (y - 0.5) / STEP + (float(yy.min() + yy.max()) / 2 + 0.5) / H
    x = (x - 0.5) / STEP + (float(xx.min() + xx.max()) / 2 + 0.5) / W
    at = torch.stack([x, y], -1)[None] * 2 - 1
    look = lambda z, pad: F.grid_sample(z[None], at, padding_mode=pad, align_corners=False)[0]
    here = ((x > 0) & (x < 1) & (y > 0) & (y < 1)).float()
    around = look(F.avg_pool2d(F.pad(scene[None], [4] * 4, mode='replicate'), 9, 1)[0], 'reflection')
    return here * look(image, 'border') + (1 - here) * around, (look(mask[None], 'zeros')[0] > 0.5).float()


def mirrored(there, sure, near=5):
    """Does the drawn object face the other way? Then neighbouring parts have the opposite left-right order."""
    n = int(there.numel() ** 0.5)
    e = (sure > 0).nonzero()[:, 0]
    apart = lambda v: (v[:, None] - v[None]).float()
    x, y, source = apart(e % n), apart(e // n), apart(there[e] % n)
    pairs = (x > 0) & (x <= near) & (y.abs() <= near)
    return bool(pairs.any()) and float(source[pairs].sign().mean()) < 0


def place(picture, obj, mask, there, sure):
    """Put the drawn object where the source object stood: on the same ground line, and sideways so that the middle of
    its sure matches lies on the middle of their source parts. Size: it covers as much of the picture as the source
    object and is not longer. It stays inside the picture, unless the source object is cut by the same side."""
    n, (H, W) = int(there.numel() ** 0.5), obj.shape
    box = lambda m: [(float(v.min()) / H, float(v.max() + 1) / H) for v in (m > 0.5).nonzero().T]
    e, a, b = (sure > 0).nonzero()[:, 0], box(obj), box(mask)
    free = all(lo > 0.01 and hi < 0.99 for lo, hi in b)
    size = min(max(float((obj.sum() / mask.sum()).sqrt()), 0.5), 2.5)                    # > 1: the object gets smaller
    if free:
        size = max(size, max(hi - lo for lo, hi in a) / max(hi - lo for lo, hi in b) / 1.05)
    old, new = [a[0][1], sum(a[1]) / 2], [b[0][1], sum(b[1]) / 2]
    if len(e) >= 10:
        old[1], new[1] = (float((c % n + 0.5).median()) / n for c in (e, there[e]))
    for k in (0, 1):
        lo, hi = ((v - old[k]) / size + new[k] for v in a[k])
        up, down = max(0.0, 0.02 - lo) if b[k][0] > 0.01 else 0.0, max(0.0, hi - 0.98) if b[k][1] < 0.99 else 0.0
        new[k] += (up - down) / (2 if up and down else 1)
    y, x = torch.meshgrid((torch.arange(H).to(obj) + 0.5) / H, (torch.arange(W).to(obj) + 0.5) / W, indexing='ij')
    g = torch.stack([(x - new[1]) * size + old[1], (y - new[0]) * size + old[0]], -1)[None] * 2 - 1
    move = lambda z, pad: F.grid_sample(z[None], g, padding_mode=pad, align_corners=False)[0]
    return move(picture, 'border'), move(obj[None], 'zeros')[0]


def part_colours(picture, image, obj, mask, there, sure):
    """Every part of the drawn object takes the mean colour of its source part. Unsure matches count little: there the
    colour mostly follows the sure neighbours."""
    n = int(there.numel() ** 0.5)
    if int(sure.sum()) < 10:
        return picture
    cells = lambda z: F.adaptive_avg_pool2d(z[None], n)[0].flatten(1)
    mean = lambda z, on: cells(z * on) / cells(on[None]).clamp_min(0.02)                 # only the pixels of the object
    e = (there >= 0).nonzero()[:, 0]
    weight = torch.where(sure[e] > 0, 1.0, UNSURE)
    d = picture.new_zeros(4, n * n)                              # the colour change of every cell, and its weight
    d[:3, e], d[3, e] = (mean(image, mask)[:, there[e]] - mean(picture, obj)[:, e]) * weight, weight
    total = 0
    for k, r in enumerate((1, 2, 4, 8, 16)):                     # near neighbours count much more than far ones
        total = total + F.avg_pool2d(F.pad(d.view(1, 4, n, n), [r] * 4), 2 * r + 1, 1) * 8.0 ** -k
    d = total[:, :3] / total[:, 3:].clamp_min(1e-9)
    return (picture + F.interpolate(d, size=picture.shape[1:], mode='bilinear')[0]).clamp(-1, 1)


def same_object(there, sure, obj, mask):
    """Two marks of a sketched object. Is it complete: how many parts of the source object are seen in it, and is it in
    one piece and not cut by the rim of the picture? Is it alike: which share of the parts of both objects match?"""
    n = int(there.numel() ** 0.5)
    inside = F.adaptive_avg_pool2d(mask[None, None], n) > 0.8
    seen = torch.zeros(n * n, device=obj.device).index_fill_(0, there[sure > 0], 1.0).view(1, 1, n, n)
    seen = F.max_pool2d(seen, 3, 1, 1)[inside].mean()            # a part next to a seen one counts, too
    size = np.bincount(ndimage.label((obj > 0.5).cpu().numpy(), np.ones((3, 3)))[0].ravel())[1:]
    touches = lambda m: float(torch.cat([m[0], m[-1], m[:, 0], m[:, -1]]).mean()) > 0.002
    complete = float(seen) * size.max() / size.sum() if size.size else 0.0
    if touches(obj) and not touches(mask):
        complete = complete / 2
    return complete, float(2 * sure.sum() / ((there >= 0).sum() + inside.sum()).clamp_min(1))


def new_pose(model, vae, image, mask, prompts, words, push, *, seed=0, notes=None):
    """The object stays the same. Several free sketches are made; the one is used that shows the edit, is complete and
    is most alike to the source object. Place, colours and look come from the matched parts of the source object.
    words: the object in the target prompt, with its new things."""
    own, new, tries = {}, {}, []
    before = how_likely(model, vae, image, prompts[::-1], taps=own).flip(0)
    scene = clean_plate(image, closed(grown(mask, 0.02)))        # without the object
    far, old_place = step_back(image, scene, mask)
    old = how_likely(model, vae, far, prompts)
    for sketch, reads in sketches(model, vae, far, torch.ones_like(mask), prompts[0], FREE, away=(prompts[1], push),
                                  seed=seed):
        parts = {}
        now = how_likely(model, vae, sketch, prompts, taps=parts)
        obj = cut_out(sketch, word_map(reads, words), part_map(parts['parts'], own['parts'], mask))
        clear = shown(now, old, torch.maximum(obj, old_place))
        found = match(parts['parts'], own['parts'], obj, mask)
        if mirrored(*found):
            sketch, obj = sketch.flip(-1), obj.flip(-1)
            how_likely(model, vae, sketch, prompts, taps=parts)
            found = match(parts['parts'], own['parts'], obj, mask)
        tries.append((clear, *same_object(*found, obj, mask), sketch, obj, *found))
    sketch, obj, there, sure = best_fit(tries, (SHOWS, COMPLETE))
    body, obj = place(sketch, obj, mask, there, sure)
    now = how_likely(model, vae, obj * body + (1 - obj) * scene, prompts, taps=new)
    there, sure = match(new['parts'], own['parts'], obj, mask)
    edited = where_edited(now, before, obj)                      # here the source shows the old state: do not read it
    fine = on_cells(edited, sure) < 0.5
    there, sure = torch.where(fine, there, -1), sure * fine
    canvas = obj * part_colours(body, image, obj, mask, there, sure) + (1 - obj) * scene
    area = grown(torch.maximum((obj > 0.3).float(), mask), 0.03)                         # the old place is painted, too
    source = (image, prompts[1], mask, there, sure, edited)
    if notes is not None:
        notes.update(sketch=sketch, scene=scene, obj=obj,
                     sketched=[(round(t[0]), round(t[1], 2), round(t[2], 2)) for t in tries])
    painted = lambda: paint(model, vae, canvas, obj, area, prompts[0], source, copied=PAINT, seed=seed)
    return canvas, torch.maximum(obj, mask), painted


def on_cells(mask, cells):
    """The share of a mask in every cell of a flat grid."""
    k = int(cells.numel() ** 0.5)
    return F.interpolate(mask[None, None], size=(k, k), mode='area').flatten()


def where_edited(now, before, obj, top=0.1, least=12.0):
    """The tenth of the object that shows the edit most clearly, and the cells next to it, [H,W] 0/1."""
    d = F.avg_pool2d(edit_map(now, before)[None, None], 3, 1, 1, count_include_pad=False)
    on = F.adaptive_avg_pool2d(obj[None, None], d.shape[-2:]) > 0.5
    if not bool(on.any()):
        return torch.zeros_like(obj)
    on = on & (d >= max(least, float(d[on].quantile(1 - top))))
    return F.interpolate(F.max_pool2d(on.float(), 3, 1, 1), size=obj.shape, mode='nearest')[0, 0]


# ---------------------------------------------------------------------------------------------- painting


def paint(model, vae, canvas, obj, area, prompt, source=None, *, copied, seed=0):
    """Canvas -> photo: first the whole picture, then the object again, close up, because a face is only a few cells
    large in the whole picture. source: (image, prompt, mask, matched cells, sure, edited parts) of an object that stays
    the same: both paintings read its look there, and keep its shape a little longer."""
    look, held = None, ()
    if source is not None:
        image, text, mask, there, sure, _ = source
        look, held = (image, text, there, sure, mask), hold(obj)
    out = draw(model, vae, canvas, area, prompt, copied=copied, held=held, look=look, seed=seed)
    out = close_up(model, vae, paste(canvas, out, area), obj, prompt, source, copied=NEARLY, seed=seed)
    if source is None:
        return out
    out = obj * part_colours(out, image, obj, mask, there, sure) + (1 - obj) * out       # painting shifts the colours
    around = area * grown(1 - (obj > 0.5).float(), 0.02)         # last, the scene and the edge around the object
    return paste(out, draw(model, vae, out, around, prompt, copied=NEARLY, seed=seed), around)


def close_up(model, vae, picture, obj, prompt, source=None, *, copied, seed=0):
    """Paint the object through a magnifying glass: windows of half the picture, two times enlarged. What one window has
    painted stays. source: (image, prompt, mask, matched cells, sure, edited parts): every window reads the look of the
    object from the window of the source that holds its parts."""
    H, done = picture.shape[1], torch.zeros_like(obj)
    n, rim = H // 2, int(0.06 * H)
    zoom = lambda z, y, x, how: F.interpolate(z[None, :, y:y + n, x:x + n], size=(H, H), mode=how)[0]
    cut = lambda z, y, x: zoom(z, y, x, 'bicubic').clamp(-1, 1)
    cut1 = lambda z, y, x: zoom(z[None], y, x, 'bilinear')[0]
    fit = lambda v: int(min(max(v, 0), H - n))

    def starts(v):                                               # one window if the object fits into it, else two
        a, b = int(v.min()) - 20, int(v.max()) + 20
        return sorted({fit(a), fit(b - n)}) if b - a > n else [fit((a + b - n) / 2)]

    def source_window(tile, o, y, x):
        """The part of the source that holds the parts of this window, shown at the size at which they are as large as
        in the drawing: the middle distance between two sure cells is compared with the one between their matches."""
        image, text, mask, there, sure, edited = source
        g, e = int(there.numel() ** 0.5), (sure > 0).nonzero()[:, 0]
        here, far = (torch.stack([v // g, v % g], 1).float() + 0.5 for v in (e, there[e]))
        corner = here.new_tensor([y, x]) * g / H
        on = ((here >= corner) & (here < corner + n * g / H)).all(1)
        if int(on.sum()) < 6:
            return None
        here, far = here[on], far[on]
        a, b = torch.cdist(here, here), torch.cdist(far, far)
        pairs = (a > 2.5) & (a < 8)
        size = min(max(float((b[pairs] / a[pairs]).median()), 1 / 1.5), 1.5) if int(pairs.sum()) > 10 else 1.0
        m = min(H, int(round(n * size)))
        middle = (far - size * (here - corner - n * g / H / 2)).median(0)[0] * H / g
        ty, tx = (int(min(max(float(v) - m / 2, 0), H - m)) for v in middle)
        part = lambda z, how: F.interpolate(z[None, :, ty:ty + m, tx:tx + m], size=(H, H), mode=how)[0]
        seen, inside = part(image, 'bicubic').clamp(-1, 1), (part(mask[None], 'bilinear')[0] > 0.5).float()
        own, new = {}, {}
        how_likely(model, vae, seen, [text], taps=own)
        how_likely(model, vae, tile, [prompt], taps=new)
        at, ok = match(new['parts'], own['parts'], o, inside)
        fine = on_cells(cut1(edited, y, x), ok) < 0.5
        return seen, text, torch.where(fine, at, -1), ok * fine, inside

    yy, xx = (obj > 0.5).nonzero().T
    for y in starts(yy) if len(yy) else []:
        for x in starts(xx):
            o, tile = cut1(obj, y, x), cut(picture, y, x)
            inner = torch.zeros_like(o)                          # not at the rim of the window, unless the picture ends
            inner[rim if y > 0 else 0:H - rim if y + n < H else H, rim if x > 0 else 0:H - rim if x + n < H else H] = 1
            area = grown((o > 0.3).float(), 0.02) * inner * (cut1(done, y, x) < 0.5)
            if float(o.mean()) < 0.02 or float(area.mean()) < 0.01:
                continue
            look = source_window(tile, o, y, x) if source is not None else None
            new = draw(model, vae, tile, area, prompt, copied=copied, held=hold(o) if source is not None else (),
                       look=look, seed=seed)
            tile = paste(tile, new, area, soft=0.03)
            soft = F.avg_pool2d(1 - F.max_pool2d(1 - area[None, None], 61, 1, 30), 61, 1, 30)
            soft, tile = (F.interpolate(z, size=(n, n), mode='area')[0] for z in (soft, tile[None]))
            picture, done = picture.clone(), done.clone()
            picture[:, y:y + n, x:x + n] = soft * tile + (1 - soft) * picture[:, y:y + n, x:x + n]
            done[y:y + n, x:x + n] = torch.maximum(done[y:y + n, x:x + n], (soft[0] > 0.5).float())
    return picture


# ---------------------------------------------------------------------------------------------- the method


def better(tries):
    """Which canvas is painted? They go from careful to free. The first one that shows the edit nearly as clearly as the
    clearest one: freedom costs identity."""
    most = max(t[0] for t in tries)
    return next(i for i, t in enumerate(tries) if t[0] >= CLEAR * most) if most >= VISIBLE else 0


@torch.no_grad()
def simple_edit(model, vae, image, mask, source_prompt, target_prompt, retain_object, *, words, seed=0, notes=None):
    """image [3,H,W] in -1..1, mask [H,W] 0/1: where the object may change, prompts: text features [n,c], words: see
    `compare_words`, retain_object: the object stays the same and gets a new pose or state. Returns the picture."""
    start, texts = (model, vae, image, mask), [target_prompt, source_prompt]
    kept, apart, share, old, change = what_changes(*start, source_prompt, words)
    before = how_likely(model, vae, image, texts)
    clear = lambda picture, where: shown(how_likely(model, vae, picture, texts), before, where)
    new = [k for s, t in words if not s for k in t]
    rim = torch.cat([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    is_object = float(rim.mean()) < HALF                         # a mask along the rim of the picture is the background

    if retain_object and share >= HALF:
        ways = [lambda seen: new_pose(*start, texts, kept, PUSH[0], seed=seed, notes=seen)]
    elif retain_object:                                          # the mask holds only a part of the object: draw it
        ways = [lambda seen, k=k: in_place(*start, target_prompt, copied=k, seed=seed) for k in NEW_PART]
    elif is_object and bool(change.any()):                       # the old object or a part of it is replaced
        cut = new + kept if bool((change >= mask).all()) else new
        ways = [lambda seen: new_object(*start, texts, cut, change, clear=clear, seed=seed, notes=seen)]
    else:                                                        # only something new
        is_object = is_object and share >= HALF
        whole = (kept, old) if is_object else (apart, None)
        ways = [lambda seen, k=k: new_part(*start, texts, new, whole, is_object=is_object, clear=clear, copied=k,
                                           seed=seed, notes=seen) for k in NEW_PART]
        if is_object:                                            # the whole object may also be drawn freely
            ways.append(lambda seen: new_pose(*start, texts, kept + new, PUSH[1], seed=seed, notes=seen))

    tries = []                                                   # from careful to free; only the best one is painted
    for way in ways:
        seen = {}
        canvas, where, painted = way(seen)
        tries.append((clear(canvas, where), canvas, painted, seen))
    best = better(tries)
    if notes is not None:
        notes.update(tries[best][3], canvas=tries[best][1], step=best, gains=[t[0] for t in tries], share=share,
                     **{f'try{i}': t[1] for i, t in enumerate(tries)})
    return tries[best][2]()
