"""Copy what stays, draw what changes: image editing with a next-scale model. Nothing is trained.

The model draws 13 scales, from rough (place, pose, main colour) to fine (fur, face, texture). So how much of the source
is kept is a number of copied scales, and it can be another number at every place: 13 = this place stays as it is,
0 = it is completely new. Every drawing of the method is this one step, `draw`, with another map. There are two cases:

  A. The object stays the same one and does something else. Its identity is in its coat, but the pose is new. So:
     imagine, then dress. The model draws the new pose freely, then the real coat is moved onto it (`new_pose`).
  B. Something new appears. Around it everything must stay. So: draw in place. Everything outside the mask is copied
     completely and the model draws only inside (`in_place`). If only the flowers are replaced, the vase counts as
     around, too (`replaced`). When something is added to a whole object (a saddle, a rider on an elephant), there is
     hardly room for it in the mask: then it is cut out of a drawing of the whole picture (`joined`).

Both have the same four steps:

  1. Sketch    The target prompt draws 16 sketches: careful ones copy many scales, free ones only few.
  2. Choose    The most careful level where the edit is visible, and there the clearest sketch. (If nothing of the old
               object is taken from the sketch, only a hat, it is simply the clearest one.) The model itself says how
               clearly a picture shows the edit: how much better is it explained by the target prompt than by the source
               prompt?
  3. Compose   A: SAM 2 follows the object into the sketch, as if the two pictures were one film. DINO finds for every
               part of it the same part of the real object: it takes its colour and contrast and, where they fit, its
               real pixels. Where real pixels would take the edit away (open eyes on a cat that now sleeps) the drawing
               stays. B: only what is new is taken from the sketch, what did not change stays real.
  4. Finish    The canvas is nearly right now. The model draws on it once more, and the less a place can be trusted, the
               freer it is: filled ground and seams, drawn parts, and the fine texture of a bent coat. Around the object
               only the light changes.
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
GUIDE = 4.0                             # how strongly a drawing follows the prompt
SKETCH = 10                             # scales of a sketch
CAREFUL = ((5, 2), (4, 2), (3, 4))      # (copied scales, number of sketches): the same scene again
FREE = ((2, 4), (1, 4))                 # another scene, seen from a step back
STEP = 0.7                              # size of the source picture after the step back
HALF = 0.5                              # "most of it", used wherever something has to be clear or visible
MOST = 0.8                              # "nearly all of it"
VISIBLE, NOISE = 2 / 3, 24.0            # the edit is visible if it is this much as clear as in the clearest sketch;
                                        # a lower edit score is only noise
LOSS = 0.2                              # the real coat may take away this share of the edit, not more
SKIP = set('a an the of with on in and is are to its at by from between into next photo it'.split())
CELLS = 64                              # cells per side: of the finest scale, and of a close-up (its parts, for DINO)
THIN, NEAR, WIDE = 0.5, 1.5, 3          # widths of all strips, soft borders and means, in cells
REACH, ENOUGH, FITS = (1.5, 3, 5), 2, 2 # moving the coat, in parts: how far matches count, how many, how exact
BEND = 1.4                              # a coat that is stretched or squeezed more than this is no coat any more
GROUND, DRAWN, LATE = 6, 8, 10          # copied scales of the last painting: filled ground, drawn parts, bent coat


# ------------------------------------------------------------------------------------------------ the drawing model


_ROOM = [0]                             # cells of all scales that will be drawn: the size of the memory block


def _attention(sa, x, sched, rope, si):
    """Self-attention over all scales so far. Keys and values are kept in one block of memory."""
    B, L, C = x.shape
    start = sum(h * w for _, h, w in sched[:si])
    qkv = F.linear(x, sa.mat_qkv.weight, torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias)))
    q, k, v = qkv.view(B, L, 3, sa.num_heads, sa.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    q = F.normalize(q, dim=-1, eps=1e-12) * sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
    k = F.normalize(k, dim=-1, eps=1e-12)
    q, k = apply_rotary_emb(q, k, sched, rope, sa.pad_to_multiplier, sa.rope2d_normalized_by_hw, si)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if sa.cached_k is None:
        sa.cached_k, sa.cached_v = (z.new_empty(B, z.shape[1], _ROOM[0], z.shape[3]) for z in (k, v))
    sa.cached_k[:, :, start:start + L], sa.cached_v[:, :, start:start + L] = k, v
    k, v = sa.cached_k[:, :, :start + L], sa.cached_v[:, :, :start + L]
    return sa.proj(sdpa(q, k, v, scale=sa.scale).transpose(1, 2).reshape(B, L, C))


def _forward(model, x, gss, sched, si, text, first=None):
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
                               si).float() * g1
            y = b.ca_norm(x)
            if first is not None and 3 <= n < 16:
                reads = reads + ca_probs(b, y[:1], first).mean(0).float()
            n += 1
            x = x + b.ca(y, text).float() * b.ca_gamma
            x = x + b.ffn(b.ln_wo_grad(x.float()) * (s2 + 1) + b2).float() * g2
    return x, reads


def _start(model, texts, K, sched, last):
    """Everything that is needed before the first scale; every text is used for K pictures."""
    enc = [encode_text(model, t.float()) for t in texts]
    cond, text = torch.cat([c.float() for c, _ in enc for _ in range(K)]), pack_kv([k.float() for _, k in enc
                                                                                  for _ in range(K)])
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    _reset_kv_cache(model, True)
    _ROOM[0] = sum(h * w for _, h, w in sched[:last])
    return cond, text, gss, cond[:, None] + model.pos_start.expand(len(texts) * K, 1, -1), enc[0][1].float()


@torch.no_grad()
def draw(model, vae, canvas, keeps, prompt, *, seeds=(0,), stop=len(SCALES), tau=0.5):
    """The one drawing step, for several drawings at once. canvas [3,H,W] in -1..1, prompt: features [n,c].
    keeps: for every drawing, how many of the first scales are copied from the canvas: one number, or a map [H,W] with a
    number for every place (13 = this place stays as it is). The prompt draws the other scales.
    Returns a list of pictures."""
    dev, sched, K = canvas.device, [(1, h, w) for h, w in SCALES], len(seeds)
    up, down = vae.quantizer.z_interplote_up, vae.quantizer.z_interplote_down
    codes = lambda b: _codes_from_bits(vae, b.float())
    keep = torch.stack([torch.as_tensor(k, device=dev).float().expand(canvas.shape[1:]) for k in keeps])[:, None]
    known = [codes(b.to(dev).reshape(1, 1, h, w, -1)) for b, (_, h, w) in
             zip(vae.encode(canvas[None], scale_schedule=sched)[3], sched)]
    goal, total = sum(_upsample_codes(c, sched[-1], up) for c in known), 0
    texts = (prompt, model.cfg_uncond[:prompt.shape[0]].to(prompt))
    cond, text, gss, x, _ = _start(model, texts, K, sched, stop)
    rng = [torch.Generator().manual_seed(int(s)) for s in seeds]
    try:
        for si, (_, h, w) in enumerate(sched):
            x, _ = _forward(model, x.float(), gss, sched, si, text)
            here = known[si].expand(K, *known[si].shape[1:])
            if si >= float(keep.min()):
                lg = model.get_logits(x, cond).float().reshape(2, K, h * w, -1, 2)
                p = ((lg[1] + GUIDE * (lg[0] - lg[1])) / tau).softmax(-1)[..., 1]
                dice = torch.stack([torch.rand((h * w, p.shape[-1]), generator=g) for g in rng]).to(dev)
                free = F.adaptive_max_pool2d((keep <= si).float(), (h, w))[:, :, None] > 0         # [K, 1, 1, h, w]
                gap = F.interpolate(goal - total, size=(1, h, w), mode=down).permute(0, 2, 3, 4, 1)
                back = torch.where((keep <= si).flatten(1).any(1).view(K, 1, 1, 1, 1), codes(gap > 0), here)
                here = torch.where(free, codes((dice < p).view(K, 1, h, w, -1)), back)   # not free: back to the canvas
            total = total + _upsample_codes(here, sched[-1], up)
            if si + 1 == stop:
                break
            x = bits_to_tokens(model, total, sched[si + 1], up).repeat(2, 1, 1)
    finally:
        _reset_kv_cache(model, False)
    return [vae.decode(t[None].squeeze(-3))[0].float().clamp(-1, 1) for t in total]


@torch.no_grad()
def how_likely(model, vae, pictures, texts, reads=None):
    """The model's own score of finished pictures: mean log-probability of their bits under each prompt, for every
    picture [texts, 64, 64]. reads: a dict that receives where the words of the first prompt are read in the first
    picture, per scale [words,h,w]."""
    sched, K, n, dev = [(1, h, w) for h, w in SCALES[:SKETCH]], len(pictures), len(texts), pictures[0].device
    full = [(1, h, w) for h, w in SCALES]
    each = [[b.to(dev).reshape(h * w, -1) for b, (_, h, w) in zip(vae.encode(z[None], scale_schedule=full)[3], sched)]
            for z in pictures]
    bits, up, total, score = [torch.stack(b) for b in zip(*each)], vae.quantizer.z_interplote_up, 0, 0
    cond, text, gss, x, first = _start(model, texts, K, full, SKETCH)
    try:
        for si, (_, h, w) in enumerate(sched):
            x, r = _forward(model, x.float(), gss, full, si, text, first if reads is not None else None)
            if reads is not None:
                reads[si + 1] = r.T.reshape(-1, h, w)
            if si:
                lp = model.get_logits(x, cond).float().reshape(n, K, h * w, -1, 2).log_softmax(-1)
                lp = lp.gather(-1, bits[si].long()[None, ..., None].expand(n, -1, -1, -1, 1))[..., 0].mean(-1)
                score = score + F.interpolate(lp.view(n, K, h, w), size=(64, 64), mode='bilinear') / (SKETCH - 1)
            total = total + _upsample_codes(_codes_from_bits(vae, bits[si].view(K, 1, h, w, -1).float()), full[-1], up)
            if si + 1 < SKETCH:
                x = bits_to_tokens(model, total, full[si + 1], up).repeat(n, 1, 1)
    finally:
        _reset_kv_cache(model, False)
    return [score[:, k] for k in range(K)]


def edit_maps(model, vae, pictures, texts):
    """Where does a picture show the edit? How much better does the target prompt explain it than the source prompt,
    compared with the first picture (the source)? texts: [target, source prompt]. One map [64,64] for each other one."""
    first, *rest = (1000 * (s[0] - s[1]) for j in range(0, len(pictures), 3)
                    for s in how_likely(model, vae, pictures[j:j + 3], texts))
    return [z - first for z in rest]


def read_map(model, vae, picture, prompt, words, before=None):
    """Where are these words read clearly more than elsewhere? > 0, [64,64]. Every word counts relative to its own mean:
    a vague word ("growling") is read a little everywhere, the word for a thing ("teeth") only on that thing.
    before: another picture of the same place; only what is read more than there counts."""
    if not len(words):
        return picture.new_zeros(CELLS, CELLS) - 1
    m = 0
    for z, sign in ((picture, 1), (before, -1)):
        if z is not None:
            reads = {}
            how_likely(model, vae, [z], [prompt], reads=reads)
            each = [(r / r.mean((1, 2), keepdim=True)).mean(0) for r in (reads[k][list(words)] for k in (8, 9, 10))]
            m = m + sign * sum(F.interpolate(r[None, None].float(), size=(CELLS, CELLS), mode='bilinear')[0, 0]
                               for r in each) / 3
    v = m.flatten().double().sort()[0]                           # Otsu: the best split into thing and background
    c, s = torch.arange(1, len(v), device=v.device), v.cumsum(0)[:-1]
    low, high = s / c, (v.sum() - s) / (len(v) - c)
    k = int((c * (len(v) - c) * (high - low) ** 2).argmax())
    return m - float(v[k] + low[k]) / 2


def words_of(model, vae, image, obj, prompt, new):
    """The words of the prompt that belong to the object: the model reads them more inside it than outside. New words
    never do."""
    reads, more = {}, 0
    how_likely(model, vae, [image], [prompt], reads=reads)
    for k in (8, 9, 10):
        o = F.adaptive_avg_pool2d(obj[None, None], reads[k].shape[1:])[0, 0]
        mean = lambda on: (reads[k] * on).sum((1, 2)) / on.sum()
        more = more + mean(o) / mean(1 - o) / 3
    return {n for n, m in enumerate(more.tolist()) if m > 1} - set(new)


def replaced(model, vae, image, mask, prompt, gone, stay, apart=1.5):
    """Flowers become roses, but the vase they stand in stays. Which part of the mask do the words name that are gone?
    The model reads the source picture with its own prompt; words that are read elsewhere do not count. If the lost
    words and the others each have a part of the mask for themselves (a tenth of it at least, where they are read
    `apart` times as much), only the part of the lost ones is edited, else all of it."""
    reads, on = {}, coarse(mask) > .5
    how_likely(model, vae, [image], [prompt], reads=reads)
    r = sum(F.interpolate(reads[k][None].float(), size=(CELLS, CELLS), mode='bilinear')[0] for k in (8, 9, 10))
    high = (r - r.flatten(1).median(1)[0][:, None, None]).clamp_min(0)
    inside = ((high * on).sum((1, 2)) / high.sum((1, 2)).clamp_min(1e-9)).tolist()
    ours = [k for k in (*gone, *stay) if inside[k] >= HALF * max(inside[j] for j in (*gone, *stay))]
    a, b = ([k for k in ours if k in words] for words in (gone, stay))
    if not a or not b or int(on.sum()) < 10:
        return mask
    more = (r[a].sum(0).clamp_min(1e-6) / r[b].sum(0).clamp_min(1e-6)).log()[None, None]
    more = F.avg_pool2d(more, 3, 1, 1, count_include_pad=False)[0, 0]
    if min(float(more[on].quantile(.9)), -float(more[on].quantile(.1))) < np.log(apart):
        return mask
    lost = no_crumbs((fine(more, mask) > 0).float() * mask)
    return mask - no_crumbs(mask - lost)                                 # small islands belong to the part around them


# ------------------------------------------------------------------------------------------------ masks


def grown(mask, by):
    """The mask, made larger by some cells (on a grid of half cells)."""
    m, r = F.adaptive_max_pool2d(mask[None, None].float(), 2 * CELLS), int(round(2 * by))
    return F.interpolate(F.max_pool2d(m, 2 * r + 1, 1, r), size=mask.shape, mode='nearest')[0, 0]


def shrunk(mask, by):
    r = max(1, int(round(by * mask.shape[-1] / CELLS)))
    return 1 - F.max_pool2d(1 - mask[None, None], 2 * r + 1, 1, r)[0, 0]


def closed(mask, by=WIDE):
    """The mask with its narrow gaps filled."""
    return torch.maximum(mask, 1 - grown(1 - grown(mask, by), by))


def soft(mask, by):
    """Mean over +- `by` cells."""
    r = max(1, int(round(by * mask.shape[-1] / CELLS)))
    return F.avg_pool2d(F.pad(mask[None, None].float(), [r] * 4, mode='replicate'), 2 * r + 1, 1)[0, 0]


def coarse(z, n=CELLS):
    return F.adaptive_avg_pool2d(z[None, None].float(), n)[0, 0]


def fine(z, like):
    return F.interpolate(z[None, None].float(), size=like.shape[-2:], mode='bilinear', align_corners=False)[0, 0]


def smooth(z, on, k=3):
    """Mean over k x k cells, only over the cells that are on."""
    return F.avg_pool2d(z * on, k, 1, k // 2) / F.avg_pool2d(on, k, 1, k // 2).clamp_min(1e-4)


def no_crumbs(on, least=0.05, of=None):
    """Without the pieces that are much smaller than the largest one, or than `of`."""
    label, k = ndimage.label((on > 0.5).cpu().numpy())
    if not k:
        return on * 0
    size = np.bincount(label.ravel(), minlength=k + 1)[1:]
    whole = max(size.max(), 0 if of is None else float(of.sum()))
    return torch.from_numpy(np.isin(label, 1 + np.flatnonzero(size >= least * whole)) & (label > 0)).to(on)


def objects(mask, least=0.2):
    """The separate objects of the mask; small pieces belong to the nearest large one."""
    label, k = ndimage.label((mask > 0.5).cpu().numpy(), np.ones((3, 3)))
    size = np.bincount(label.ravel(), minlength=k + 1)
    size[0] = 0
    big = [j for j in range(1, k + 1) if size[j] >= least * size.max()]
    if len(big) < 2:
        return [(mask > 0.5).float()]
    near = np.stack([ndimage.distance_transform_edt(label != j) for j in big]).argmin(0)
    own = np.zeros_like(label)
    for j in range(1, k + 1):
        on = label == j
        own[on] = (big.index(j) if j in big else int(np.bincount(near[on]).argmax())) + 1
    return [torch.from_numpy(own == n + 1).to(mask) for n in range(len(big))]


def along_rim(mask):
    """Which share of the rim of the picture is covered?"""
    return float(torch.cat([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).float().mean())


def kept_objects(mask):
    """A mask that covers the background: which objects does it leave out? What touches the rim is no object."""
    if along_rim(mask) < HALF or not bool((mask < .5).any()):
        return []
    return [o for o in objects(1 - mask) if along_rim(o) == 0]


def paste(image, drawn, area):
    """The drawn pixels inside the area, the original pixels outside, with a thin soft border inside the area."""
    a = soft(shrunk(area.float(), THIN), THIN)
    return a * drawn + (1 - a) * image


# ------------------------------------------------------------------------------------------------ the eyes


class Eyes:
    """Two frozen networks that look at pictures. sam: SAM 2.1 (where is this thing?), dino: DINO ViT-B/8 (which part is
    this?)."""

    def __init__(self, sam, dino):
        self.sam, self.dino = sam, dino

    def _film(self, pictures):
        from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession
        mean, std = (pictures[0].new_tensor(v)[:, None, None] for v in ((.485, .456, .406), (.229, .224, .225)))
        see = lambda x: (F.interpolate(x.float()[None], size=(1024, 1024), mode='bilinear', antialias=True,
                                       align_corners=False)[0] / 2 + .5 - mean) / std
        H, W = pictures[0].shape[-2:]
        s = Sam2VideoInferenceSession(video=torch.stack([see(x) for x in pictures]), video_height=H, video_width=W,
                                      inference_device='cuda', inference_state_device='cuda',
                                      video_storage_device='cuda', dtype=torch.float32)
        s.obj_id_to_idx(1)
        s.obj_with_new_inputs = [1]
        return s

    def _mask(self, film, frame, size):
        z = self.sam(inference_session=film, frame_idx=frame).pred_masks.float()
        return F.interpolate(z.reshape(1, 1, *z.shape[-2:]), size=size, mode='bilinear', align_corners=False)[0, 0]

    def follow(self, source, masks, picture):
        """The objects of the source (masks) are followed into the picture. One mask for each; they do not overlap."""
        unsure = lambda module, args, out: (*out[:3], out[3].abs().clamp_min(.1))   # not sure? show the best guess
        hook, found = self.sam.mask_decoder.register_forward_hook(unsure), []
        try:
            for m in masks:
                film = self._film([source, picture])
                big = F.interpolate(m[None, None].float(), size=(1024, 1024), mode='bilinear', align_corners=False)
                film.add_mask_inputs(0, 0, (big > 0.5).float())
                self.sam(inference_session=film, frame_idx=0)
                found.append(self._mask(film, 1, m.shape))
        finally:
            hook.remove()
        z = torch.stack(found)
        return [no_crumbs(((z[j] > 0) & (z.argmax(0) == j)).float()) for j in range(len(z))]

    def click(self, picture, x, y):
        """The thing at this place (shares of the picture), cut out."""
        film = self._film([picture])
        film.add_point_inputs(0, 0, dict(point_coords=picture.new_tensor([[[[x * 1024, y * 1024]]]]),
                                         point_labels=torch.ones(1, 1, 1, dtype=torch.int32, device=picture.device)))
        return (self._mask(film, 0, picture.shape[-2:]) > 0).float()

    def parts(self, x, layer=9):
        """One vector for every 8 x 8 pixels, [cells, c]."""
        mean, std = (x.new_tensor(v)[:, None, None] for v in ((.485, .456, .406), (.229, .224, .225)))
        return self.dino.get_intermediate_layers(((x / 2 + .5 - mean) / std)[None], n=13 - layer)[0][0, 1:]


def spread_clicks(mask, k):
    """k places all over the mask (shares of the picture)."""
    yx = (coarse(mask) > 0.9).nonzero()
    pick = torch.linspace(0, len(yx) - 1, min(k, len(yx))).long() if len(yx) >= 4 else []
    return [((x + .5) / CELLS, (y + .5) / CELLS) for y, x in yx[pick].tolist()] if len(pick) else []


def is_thing(eyes, image, mask):
    """Does the mask hold whole things, or is it only a place (where a hat shall appear)? It holds things if the things
    that lie inside it cover most of it."""
    got, H = torch.zeros_like(mask), mask.shape[-1]
    for x, y in spread_clicks(mask, 12):
        if float(got[int(y * H), int(x * H)]) < 0.5:
            m = eyes.click(image, x, y)
            if float((m * mask).sum()) >= MOST * float(m.sum()):
                got = torch.maximum(got, m * mask)
    return float(got.sum()) >= HALF * float(mask.sum())


def completed(eyes, image, mask, agree=0.6):
    """The given mask may miss a piece of its object (the handle of a basket): the cut-out that agrees with it is
    added."""
    out = mask.clone()
    for m0 in objects(mask):
        cuts = [eyes.click(image, x, y) for x, y in spread_clicks(m0, 8)]
        same = [float((m * m0).sum() / torch.maximum(m, m0).sum()) for m in cuts]
        if same and max(same) >= agree:
            out = torch.maximum(out, cuts[int(np.argmax(same))])
    return out


def named_things(eyes, picture, where, most=64, rim=0.1):
    """The model reads the picture; what stands where it reads the words (where > 0) is cut out: the strongest place
    first, then the next one. Nearly all of a thing must be read, not only the side where it touches another one. What
    runs along the rim of the picture is background."""
    w = F.avg_pool2d(where[None, None], 3, 1, 1, count_include_pad=False)[0, 0]
    left, top, things = w.clone(), float(w.max()), []
    for _ in range(most):
        y, x = divmod(int(left.argmax()), CELLS)
        if top <= 0 or float(left[y, x]) < HALF * top:
            break
        m = eyes.click(picture, (x + .5) / CELLS, (y + .5) / CELLS)
        c = coarse(m)
        if float((c * (w > 0)).sum()) >= MOST * float(c.sum()) and along_rim(m) < rim and float(m.mean()) < HALF:
            things.append(m)
            left[c > 0.3] = -1e9
        left[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = -1e9
    return things


# ------------------------------------------------------------------------------------------------ dressing


def window(mask, rim=0.08):
    """A square window around the object: (y, x, size); it may reach over the rim of the picture."""
    yy, xx = (mask > 0.5).nonzero().T
    a = max(float(yy.max() - yy.min()), float(xx.max() - xx.min())) * (1 + 2 * rim) + 2
    return float(yy.min() + yy.max()) / 2 - a / 2, float(xx.min() + xx.max()) / 2 - a / 2, a


def crop(z, win, n, pad='border'):
    """The window, drawn n x n pixels large."""
    (y0, x0, a), (H, W) = win, z.shape[-2:]
    t = (torch.arange(n, device=z.device).float() + .5) / n * a
    g = torch.stack([((x0 + t)[None].expand(n, n) / W) * 2 - 1, ((y0 + t)[:, None].expand(n, n) / H) * 2 - 1], -1)[None]
    r = int(a / n // 2) if a / n > 1.5 else 0                    # much smaller: smooth first
    z = F.avg_pool2d(F.pad(z[None].float(), [r] * 4, mode='replicate'), 2 * r + 1, 1)[0] if r else z
    return F.grid_sample(z[None].float(), g, padding_mode=pad, align_corners=False)[0]


def uncrop(z, win, H, pad='border', mode='bilinear'):
    """Back from the close-up [c,n,n] to the picture [c,H,H]."""
    (y0, x0, a), t = win, torch.arange(H).to(z) + .5
    g = torch.stack([((t - x0) / a * 2 - 1)[None].expand(H, H), ((t - y0) / a * 2 - 1)[:, None].expand(H, H)], -1)[None]
    return F.grid_sample(z[None], g, mode=mode, padding_mode=pad, align_corners=False)[0]


def cells(z, m):
    """Mean of z in every cell, only over the object, and the share of the cell that is object."""
    w = F.adaptive_avg_pool2d(m[None, None], CELLS)
    return (F.adaptive_avg_pool2d((z * m)[None], CELLS) / w.clamp_min(1e-4))[0], w[0, 0]


def likeness(f, g, o, m):
    """Likeness of every sketch part (o) to every source part (m): alone and together with the parts around it."""
    n = CELLS
    f, g = (F.normalize(z.float() - z[on].float().mean(0), dim=-1) * on[:, None] for z, on in ((f, o), (g, m)))
    around = lambda z, k: F.normalize(F.unfold(z.T.reshape(1, -1, n, n), k, padding=k // 2)[0].T, dim=-1)
    s = f[o] @ g[m].T
    for k in (3, 5):
        s = s + around(f, k)[o] @ around(g, k)[m].T
    return s / 3


def recoloured(a, want, on, known, tone=0.15):
    """How must the drawn colours a [1,3,n,n] change to become the wanted ones? new = gain * old + shift, for every
    part. Each neighbourhood gets the mean colour and the contrast of the wanted colours there."""
    n, want, x, y = a.shape[-1], want.clone(), ((on > 0).flatten() & ~known).nonzero()[:, 0], known.nonzero()[:, 0]
    if len(x) and len(y) > 20:                                   # a new part changes like known parts of its colour
        c, d = a[0].flatten(1), (want - a)[0].flatten(1)
        far = ((x[:, None] % n - y % n) ** 2 + (x[:, None] // n - y // n) ** 2).float()
        w = torch.exp(-((c[:, x, None] - c[:, None, y]) ** 2).sum(0) / (2 * tone ** 2) - far / (2 * (n / 4) ** 2))
        want[0].flatten(1)[:, x] = c[:, x] + (w @ d[:, y].T).T / (w.sum(1) + 1)
    mean = lambda z: smooth(z, on, 2 * WIDE + 1)
    contrast = lambda z: (mean(z ** 2) - mean(z) ** 2).clamp_min(1e-3).sqrt()
    gain = (contrast(want) / contrast(a)).clamp(.25, 2)
    gain, shift = mean(gain), mean(mean(want) - gain * mean(a))
    for _ in range(2):                                           # a little further than the object reaches
        out = (F.max_pool2d(on, 3, 1, 1) > 0).float()
        gain, shift, on = (torch.where(on > 0, z, smooth(z, on)) * out for z in (gain, shift, on))
    return gain + 1 - on, shift


def match(eyes, sketch, obj, source, mask=None, near=2.0):
    """Every part of the sketched object finds the most alike part of the source object (mask). Without a mask: of the
    whole source picture, seen through the same window, near parts first.
    A part is `known` if it is at least half as alike as the most alike parts; else it is new (an open mouth, a cup).
    gain, shift: how the colours change, see `recoloured`. off: the difference in colour at the same place."""
    n, look = CELLS, 8 * CELLS
    ws = window(obj, 0.08 if mask is not None else 0.15)
    wi = window(mask) if mask is not None else ws
    inside = mask if mask is not None else torch.ones_like(obj)
    cs, ci = crop(sketch, ws, look), crop(source, wi, look)
    so, sm = (crop(z[None], w, look, 'zeros')[0].gt(.5).float() for z, w in ((obj, ws), (inside, wi)))
    (a, o), (b, m) = cells(cs, so), cells(ci, sm)
    o, m = o.flatten() > 0.3, m.flatten() > (0.5 if mask is not None else 0.9)
    if int(o.sum()) < 20 or int(m.sum()) < 20:
        return None
    f, g = eyes.parts(cs), eyes.parts(ci)
    sim = likeness(f, g, o, m)
    like, oi, mi = sim.max(1)[0], o.nonzero()[:, 0], m.nonzero()[:, 0]
    if mask is None:
        sim = sim - near * ((oi[:, None] % n - mi % n) ** 2 + (oi[:, None] // n - mi // n) ** 2).float() / n ** 2
    best, back = sim.argmax(1), sim.argmax(0)
    on, full = o.view(1, 1, n, n).float(), torch.zeros(n * n).to(source)
    full[o] = like
    known = (smooth(full.view(1, 1, n, n), on).flatten() >= HALF * like.quantile(.95)) & o

    want = a.clone()
    want.flatten(1)[:, o] = b.flatten(1)[:, m][:, best]
    gain, shift = recoloured(a[None], want[None], on, known)

    # matches that hold both ways, a little finer than one cell, in pixels of the two pictures (x + iy)
    spot = lambda v: torch.complex((v % n).float() + .5, (v // n).float() + .5)
    p, q = spot(oi), spot(mi)
    w = torch.exp(-(q[None] - q[best][:, None]).abs() ** 2) * ((sim - sim.max(1, keepdim=True)[0]) * 20).exp()
    sure = ((p[back[best]] - p).abs() <= 1.5) & known[o]
    at = lambda z, v: torch.complex(z.real * v[2] / n + v[1], z.imag * v[2] / n + v[0])
    fc, gc = F.normalize(f - f[o].mean(0), dim=-1), F.normalize(g - g[m].mean(0), dim=-1)
    return dict(p=at(p, ws), q=at((w * q[None]).sum(1) / w.sum(1), wi), sure=sure, like=like, known=known[o],
                gain=gain[0], shift=shift[0], win=ws, source_win=wi, cell=ws[2] / n, o=o, f=fc[o],
                g=gc.T.reshape(1, -1, n, n), best=(fc[o] @ gc[m].T).amax(1), off=(a - b).abs().amax(0).flatten()[o])


def tinted(sketch, obj, M):
    """The sketched object in the colours of the source."""
    if M is None:
        return sketch
    gain, shift = (uncrop(M[k], M['win'], obj.shape[-1]) for k in ('gain', 'shift'))
    return (sketch + obj * ((gain - 1) * sketch + shift)).clamp(-1, 1)


def _fit(x, p, q, s):
    """The similarity (turn, size, shift) that fits the matches p -> q around every place x best (moving least squares);
    matches that do not fit to the others lose weight. p, q: [places, neighbours]. Returns where x goes, how much is
    known there, how well it fits, and the turn."""
    near = w = torch.exp(-(x[:, None] - p).abs() ** 2 / (2 * s ** 2))
    for _ in range(5):
        W = w.sum(1, keepdim=True).clamp_min(1e-9)
        a, b = (w * p).sum(1, keepdim=True) / W, (w * q).sum(1, keepdim=True) / W
        turn = (w * (p - a).conj() * (q - b)).sum(1, keepdim=True)
        turn = turn / (w * (p - a).abs() ** 2).sum(1, keepdim=True).clamp_min(1e-4)
        off = (q - b - turn * (p - a)).abs()
        w = near / (1 + (off / (.5 * s)) ** 2)
    error = (near * off.clamp(max=2 * s)).sum(1) / near.sum(1).clamp_min(1e-9)
    return b[:, 0] + turn[:, 0] * (x - a[:, 0]), near.sum(1), error, turn[:, 0]


def mirrored(M):
    """Does the object look the other way than in the source? Then left and right are swapped, but not up and down."""
    p, q = M['p'][M['sure']], M['q'][M['sure']]
    if len(p) < 10:
        return False
    same = lambda a, b: float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std() + 1e-6))
    M['same'] = same(p.real, q.real), same(p.imag, q.imag)
    return M['same'][0] < 0 < M['same'][1]


def _most_of(M, good, obj, k=3):
    """Parts -> places: where do most of the parts around a place have this mark? [H,W] 0/1"""
    n, z, o = CELLS, torch.zeros(CELLS ** 2).to(obj), M['o'].float().view(1, 1, CELLS, CELLS)
    z[M['o']] = good.float()
    z = smooth(z.view(1, 1, n, n), o, k) * (F.max_pool2d(o, 3, 1, 1) > 0)
    return ((uncrop(z[0], M['win'], obj.shape[-1], 'zeros')[0] > .5) & (obj > .5)).float()


def _looks(M, at):
    """How alike is a part of the sketch to these places of the source?"""
    y0, x0, a = M['source_win']
    u = torch.stack([(at.real - x0) / a * 2 - 1, (at.imag - y0) / a * 2 - 1], -1)[None, None]
    return (M['f'] * F.normalize(F.grid_sample(M['g'], u, align_corners=False)[0, :, 0].T, dim=-1)).sum(1)


def _bent(g, on):
    """Where does this map (places of the source, in units of its own grid) stretch or squeeze more than BEND?"""
    dx, dy = F.pad(g, (1, 1, 0, 0), mode='replicate'), F.pad(g, (0, 0, 1, 1), mode='replicate')
    (a, c), (b, d) = ((dx[..., 2:] - dx[..., :-2]) / 2)[0], ((dy[..., 2:, :] - dy[..., :-2, :]) / 2)[0]
    turn, shear = torch.hypot(a + d, c - b) / 2, torch.hypot(a - d, c + b) / 2
    bad = ((turn + shear > BEND) | (turn - shear < 1 / BEND)).float()[None, None] * on
    return F.avg_pool2d(bad, 7, 1, 3) / F.avg_pool2d(on, 7, 1, 3).clamp_min(1e-3)


def moved_coat(source, mask, obj, M, size=160, most=200, stays=0.75):
    """The real coat in the new pose: every place of the sketched object gets the source pixels of its part, moved,
    turned and resized like the matches around it (near ones first, then wider ones). It is real only where the moved
    part comes from a place that looks like this part. What has hardly moved does not move at all.
    Returns the moved pixels, where they are real, and where the coat had to be bent."""
    H, dev, cell = source.shape[-1], source.device, M['cell']
    p, q = M['p'][M['sure']], M['q'][M['sure']]
    if len(p) < 10:
        return source, torch.zeros_like(mask), torch.zeros_like(mask)

    def field(xs):
        k = (xs[:, None] - p[None]).abs().topk(min(most, len(p)), largest=False)[1]
        at, good = xs.clone(), torch.zeros(len(xs), dtype=torch.bool, device=dev)
        for s in REACH:
            a, know, err, turn = _fit(xs, p[k], q[k], s * cell)
            ok = ~good & (know > ENOUGH) & (err < FITS * cell) & (turn.abs() > .4) & (turn.abs() < 2.5)
            at, good = torch.where(ok, a, at), good | ok
        return at, good
    t = (torch.arange(size, device=dev).float() + .5) * H / size
    x = torch.complex(t[None].expand(size, -1), t[:, None].expand(-1, size)).flatten()
    here = F.adaptive_max_pool2d(obj[None, None], size).flatten() > 0
    at, good = field(x[here])
    at = torch.where((at - x[here]).abs() < stays * cell, x[here], at)
    full, on = x.clone(), torch.zeros(len(x), device=dev)
    full[here], on[here] = at, good.float()
    g = torch.stack([full.real, full.imag]).view(1, 2, size, size) / H * 2 - 1
    on = on.view(1, 1, size, size)
    g = F.avg_pool2d(F.pad(g * on, [1] * 4), 3, 1) / F.avg_pool2d(F.pad(on, [1] * 4), 3, 1).clamp_min(1e-6)
    bent = F.interpolate(_bent((g + 1) * size / 2, on), size=(H, H), mode='bilinear')[0, 0]
    g = F.interpolate(g, size=(H, H), mode='bilinear').permute(0, 2, 3, 1)
    look = lambda z, how: F.grid_sample(z[None], g, mode=how, padding_mode='zeros', align_corners=False)[0]
    on = (F.interpolate(on, size=(H, H), mode='bilinear')[0, 0] > .9) & (look(mask[None], 'bilinear')[0] > .9)
    w, ok = field(M['p'])
    right = (_looks(M, w) >= MOST * M['best']) & ok & M['known']
    return look(source, 'bicubic').clamp(-1, 1), on.float() * _most_of(M, right, obj), (bent > .5).float()


def unchanged(obj, M, play=2, same=0.65, tone=0.2):
    """Where does a sketch show the same thing as the source at the same place (`play` parts of tolerance), in the same
    colour?"""
    step = [torch.complex(M['p'].real + x * M['cell'], M['p'].imag + y * M['cell'])
            for y in range(-play, play + 1) for x in range(-play, play + 1)]
    alike = torch.stack([_looks(M, s) for s in step]).amax(0) >= same * M['best']
    return _most_of(M, alike & M['known'] & (M['off'] < tone), obj, 5)


def undone(before, after, obj, f=None):
    """Where the real coat takes the edit away (a cat that now sleeps has open eyes in the source): there, and around,
    the picture shows the edit clearly less than before. before, after: edit maps [64,64] without and with the coat.
    f: DINO parts of the sketch: then parts that look alike are decided together."""
    i, out = (coarse(obj) > .3).flatten().nonzero()[:, 0], torch.zeros(CELLS ** 2).to(obj)
    if len(i) < 4:
        return torch.zeros_like(obj)
    if f is None:
        b, a = (F.avg_pool2d(z[None, None], 3, 1, 1, count_include_pad=False).flatten()[i] for z in (before, after))
    else:
        f = F.normalize(f[i] - f[i].mean(0), dim=-1)
        w = ((f @ f.T - 1) * 20).softmax(1)
        b, a = (w @ z.flatten()[i].clamp_min(0) for z in (before, after))
    top = before.flatten()[i].quantile(.95)
    out[i] = ((top > 0) & (b - a > LOSS * top)).float()
    return (soft(grown(fine(out.view(CELLS, CELLS), obj) > .5, WIDE), NEAR) > .5).float()


# ------------------------------------------------------------------------------------------------ place and scene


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


def transfer(z, size, shift, pad='border'):
    """new place = size * old place + shift (pixels, x + iy)"""
    H, W = z.shape[-2:]
    x = ((torch.arange(W).to(z) + .5 - shift.real) / size / W * 2 - 1)[None].expand(H, W)
    y = ((torch.arange(H).to(z) + .5 - shift.imag) / size / H * 2 - 1)[:, None].expand(H, W)
    return F.grid_sample(z[None], torch.stack([x, y], -1)[None], padding_mode=pad, align_corners=False)[0]


def place(obj, mask, Ms):
    """Where does the object of a free sketch stand? Its parts are as large as in the source (median over neighbouring
    matches), but it is not longer than the source object; it stands on the same ground and covers the old place as well
    as possible. Returns size and shift."""
    (H, W), ratio = obj.shape, []
    for M in Ms:
        if M is not None and int(M['sure'].sum()) >= 10:
            p, q = M['p'][M['sure']], M['q'][M['sure']]
            dp, dq = (p[:, None] - p).abs(), (q[:, None] - q).abs()
            ratio.append((dq / dp)[(dp > 4 * M['cell']) & (dp < 10 * M['cell'])])
    box = lambda m: [(float(v.min()), float(v.max() + 1)) for v in (m > .5).nonzero().T]
    (ay, ax), (by, bx), area = box(obj), box(mask), float((mask.sum() / obj.sum()).sqrt())
    size = float(torch.cat(ratio).median()) if ratio and sum(map(len, ratio)) else area
    size = min(max(size, .5 * area), 2 * area)
    if all(lo > .01 * H and hi < .99 * H for lo, hi in (by, bx)):
        size = min(size, max(by[1] - by[0], bx[1] - bx[0]) / max(ay[1] - ay[0], ax[1] - ax[0]))
    y = by[1] - size * ay[1]                                     # the same ground line, not over the upper rim
    y = max(y, .02 * H - size * ay[0]) if by[0] > .01 * H and by[1] < .99 * H else y
    lo = (.02 * W if bx[0] > .01 * W else bx[0]) - size * ax[0]
    hi = (.98 * W if bx[1] < .99 * W else bx[1]) - size * ax[1]
    lo, hi = (lo, hi) if lo <= hi else ((lo + hi) / 2,) * 2
    old = coarse(mask, 128)
    common = lambda x: float((coarse(transfer(obj[None], size, complex(x, y), 'zeros')[0], 128) * old).sum())
    return size, complex(max((lo + (hi - lo) * k / 48 for k in range(49)), key=common), y)


def same_light(sketch, image, known):
    """The sketch in the light of the source. Where both show the same surroundings (known) their colours are compared,
    and the difference goes on smoothly to all other places (as in Poisson image editing)."""
    known = (coarse(known) > .9).flatten()
    if int(known.sum()) < 4:
        return sketch
    yx = torch.stack(torch.meshgrid(*[torch.arange(CELLS).to(image)] * 2, indexing='ij')).flatten(1).T
    w = 1 / torch.cdist(yx, yx[known]).clamp_min(1) ** 3
    off = torch.stack([coarse(c).flatten() for c in image - sketch])
    shift = (off[:, known] @ w.T / w.sum(1)).view(3, CELLS, CELLS)
    return (sketch + torch.stack([fine(c, sketch) for c in shift])).clamp(-1, 1)


def behind(image, mask, obj, sketch, careful):
    """The scene without the old object, and where it had to be filled. What was behind it? A careful sketch shows it;
    else the surroundings go on."""
    gone = grown(mask * (obj < .5), NEAR) * (obj < .5)
    if not bool((gone > 0).any()):
        return image, gone
    fill = same_light(sketch, image, 1 - torch.maximum(grown(mask, THIN), grown(obj, THIN))) if careful else \
        clean_plate(image, closed(grown(mask, NEAR)))
    k = soft(gone, THIN)
    return k * fill + (1 - k) * image, gone


# ------------------------------------------------------------------------------------------------ the canvas


def found(eyes, image, olds, sketch, free):
    """The old objects in the sketch, cut out and matched. In a free sketch an object may look the other way: then the
    sketch is mirrored. Returns the sketch, the masks and the matches."""
    each = eyes.follow(image, olds, sketch)
    fits = lambda: [match(eyes, sketch, o, image, m) if float(o.sum()) > 500 else None for o, m in zip(each, olds)]
    Ms = fits()
    if free and sum((1 if mirrored(M) else -1) * float(o.sum()) for M, o in zip(Ms, each) if M is not None) > 0:
        sketch, each = sketch.flip(-1), [o.flip(-1) for o in each]
        Ms = fits()
    return sketch, each, Ms


def new_pose(model, vae, eyes, image, mask, texts, sketch, careful, new, notes):
    """The object stays the same and moves: its shape comes from the sketch, its coat from the source.
    new: places of new words that may name a thing beside the object (the fish that a bear eats): it comes along."""
    olds = objects(mask)
    with torch.autocast('cuda', enabled=False):
        sketch, each, Ms = found(eyes, image, olds, sketch, not careful)
        own = torch.stack(each).amax(0)
    obj = torch.stack([own] + beside(model, vae, eyes, sketch, own, texts[0], new)[0]).amax(0)
    with torch.autocast('cuda', enabled=False):
        size, shift = (1.0, 0j) if careful or not bool((own > .5).any()) else place(own, mask, Ms)
        drawn = sketch
        for o, M in zip(each, Ms):
            sketch = tinted(sketch, o, M)
        move = (lambda z, pad: z) if careful else (lambda z, pad: transfer(z, size, shift, pad))
        body, obj, coat = move(sketch, 'border'), move(obj[None], 'zeros')[0], image
        real = bent = torch.zeros_like(mask)
        for o, m, M in zip(each, olds, Ms):
            if M is not None:                                    # the matches move with the object
                y, x, a = M['win']
                M = dict(M, p=M['p'] * size + shift, cell=M['cell'] * size,
                         win=(y * size + shift.imag, x * size + shift.real, a * size))
                c, r, b = moved_coat(image, m, (move(o[None], 'zeros')[0] > .5).float(), M)
                coat, real, bent = torch.where(r > .5, c, coat), torch.maximum(real, r), torch.maximum(bent, b * r)
        real = no_crumbs(real, of=obj)                           # patches are worse than no real coat
        scene, gone = behind(image, mask, obj, drawn, careful)
    on = lambda z: obj * z + (1 - obj) * scene
    before, after = edit_maps(model, vae, [image, on(body), on(paste(body, coat, real))], texts)
    lost = undone(before, after, obj)
    real = real * (1 - lost)
    notes.update(obj=obj, body=body, scene=scene, real=real, gone=gone, bent=bent, lost=lost)
    return on(paste(body, coat, real)), obj, real, gone, bent, obj


def new_things(model, vae, eyes, image, sketch, prompt, new, where):
    """What did the new words bring into the place of the mask? First: what is read there more than in the photo? If
    things that can be cut out explain most of it (a hat, slices of pepperoni), these are new. Else an old thing has
    changed (the water in a vase is green now): then the words name this one (where)."""
    more = read_map(model, vae, sketch, prompt, new, before=image)
    with torch.autocast('cuda', enabled=False):
        things, more = named_things(eyes, sketch, more), more.clamp_min(0)
        known = float((coarse(torch.stack(things).amax(0)) * more).sum()) if things else 0.
        return things if known > HALF * float(more.sum()) else named_things(eyes, sketch, where)


def beside(model, vae, eyes, sketch, own, prompt, new):
    """What did the model draw because of the new words? The things that stand outside the object, and all of them."""
    if not len(new):
        return [], []
    where = read_map(model, vae, sketch, prompt, new)
    with torch.autocast('cuda', enabled=False):
        things = named_things(eyes, sketch, where)
    return [t for t in things if float((t * own).sum()) < HALF * float(t.sum())], things


def now(eyes, image, mask, sketch, where=None):
    """What has become of the old object in a sketch? SAM 2 follows it. It can lose it when it is another thing now (a
    basket that became a bowl). Then it is the thing that the new words name (where), or else the whole place."""
    obj = torch.stack(eyes.follow(image, objects(mask), sketch)).amax(0)
    lost = lambda: float((obj * mask).sum()) < .05 * float(mask.sum())
    if lost() and where is not None:
        obj = torch.stack([obj, *named_things(eyes, sketch, where)]).amax(0)
    return mask if lost() else obj


def still_real(model, vae, eyes, image, texts, sketch, obj, where, notes):
    """What is not new stays real. Where the sketch still shows the same thing at the same place as the source, and the
    new words are not read, the real pixels come back; but not where this would take the edit away."""
    with torch.autocast('cuda', enabled=False):
        M = match(eyes, sketch, obj, image)
        if M is None:
            return obj * 0
        fresh = (fine((where > 0).float(), obj) > .5).float()
        real = no_crumbs(unchanged(obj, M) * (1 - fresh), of=obj)
        parts = eyes.parts(F.interpolate(sketch[None], size=(8 * CELLS,) * 2, mode='area')[0])
    on = lambda z: obj * z + (1 - obj) * image
    before, after = edit_maps(model, vae, [image, on(sketch), on(paste(sketch, image, real))], texts)
    lost = soft(undone(before, after, obj, parts), NEAR)
    notes.update(lost=lost)
    return real * (lost < .05)


def in_place(model, vae, eyes, image, mask, texts, sketch, words, thing, notes):
    """Something new was drawn inside the mask; everything around it is the source anyway. What of the sketch is used?
    The target prompt only adds words (a hat): only the new things. An object is replaced: the new object, and the
    ground where it does not stand. A new scene: all of it, but the real object stands in front. Else: the whole place.
    words: see `simple_edit`, thing: the mask holds an object."""
    (new, change, *_), none, kept = words, mask * 0, kept_objects(mask)
    where = read_map(model, vae, sketch, texts[0], new)
    things = new_things(model, vae, eyes, image, sketch, texts[0], new, where) if change == 'adds' and not kept else []
    spot = (soft(grown(mask, THIN), NEAR) > .5).float()                  # a given mask may be made of blocks
    scene, obj, gone, real = image, mask if kept else spot, none, none
    with torch.autocast('cuda', enabled=False):
        if things:
            obj = torch.stack(things).amax(0) * grown(mask, NEAR)
        elif thing and change != 'adds':
            obj = now(eyes, image, mask, sketch, where) * grown(mask, NEAR)
            scene, gone = behind(image, mask, obj, sketch, True)
    if not kept and not things:
        real = still_real(model, vae, eyes, image, texts, sketch, obj, where, notes) * shrunk(mask, THIN)
    edge = soft(obj, THIN / 4)
    notes.update(sketch=sketch, obj=obj, where=where, real=real, gone=gone, scene=scene)
    return edge * paste(sketch, image, real) + (1 - edge) * scene, obj, real, gone, none, none


def joined(model, vae, eyes, image, mask, texts, sketch, careful, new, notes):
    """The prompt only adds something to the object. Where does it belong? A sketch of the whole picture is free to show
    that. The new things are cut out and put on the real object, which is not touched. In a careful sketch it looks the
    same, so all of them fit (a saddle and a bridle). In a free one it has another shape. If most of the new things
    stand outside it and its mask (a rider on an elephant), these are put as large and at the place the sketch shows
    next to the object. Else they would not fit (pepperoni on a pizza): None, and they are drawn there, in place."""
    none = mask * 0
    with torch.autocast('cuda', enabled=False):
        mask = completed(eyes, image, mask)
        turned, each, Ms = found(eyes, image, objects(mask), sketch, not careful)
        own = torch.stack(each).amax(0)
        size, shift = place(own, mask, Ms) if not careful and float(own.sum()) > 500 else (1., 0j)
        room = (transfer(mask[None], 1 / size, -shift / size, 'zeros')[0] > .5).float()      # the mask, in the sketch
    out, things = beside(model, vae, eyes, turned, torch.maximum(own, room), texts[0], new)
    with torch.autocast('cuda', enabled=False):
        fit = things if careful else out
        if not fit or sum(float(t.sum()) for t in fit) < HALF * sum(float(t.sum()) for t in things):
            return None
        obj = torch.stack(fit).amax(0)
        y, x = (obj > .5).nonzero()[::20].T.float()
        p, q = (torch.cat([x[:0] + 0j] + [M[k][M['sure']] for M in Ms if M is not None]) for k in 'pq')
        if len(p) >= 10:                                                 # beside the same parts of the object (a beak)
            near = (p[:, None] - torch.complex(x, y)).abs().amin(1).argsort()[:10]
            d = q[near] - size * p[near]
            shift = complex(float(d.real.median()), float(d.imag.median()))
        y = y * size + shift.imag                                        # the picture must not cut the new thing
        shift += 1j * max(0., .02 * len(mask) - float(y.min()))
        shift -= 1j * max(0., float(y.max()) - .98 * len(mask))
        turned, obj = transfer(turned, size, shift), (transfer(obj[None], size, shift, 'zeros')[0] > .5).float()
    edge = soft(obj, THIN / 4)
    notes.update(sketch=turned, obj=obj, real=none)
    return edge * turned + (1 - edge) * image, obj, none, none, none, none


def finish(model, vae, image, mask, prompt, canvas, obj, real, gone, bent, own, notes, seed=0):
    """The model paints what is not real. How many scales of the canvas can be trusted is a map: 6 where old ground was
    filled and on seams, 8 where the object is drawn, 10 on real coat that had to be bent and on the rim of a real
    object in front of a new scene (a thin tusk must not get lost), 13 on real pixels. Two places keep real pixels: on
    the bent coat only the texture is new, the colours stay; on the ground around the object only the light changes
    (shadows, no new things)."""
    o, scene = (obj > .3).float(), bool(kept_objects(mask))              # a new scene: what is not drawn is no ground
    touched = grown(((canvas - image).abs().amax(0) > .02).float(), THIN)
    new = torch.maximum(gone, o * touched)
    ring = grown(new, WIDE) * (1 - o)
    drawn = o * touched * (1 - gone) * (1 - shrunk(o * real, THIN))      # also the rim of the object
    ground = torch.maximum(gone, ring * torch.maximum(grown(new, THIN if scene else NEAR), grown(mask, THIN)))
    free = torch.maximum(drawn, ground)
    light, coat = ring * (1 - free), o * touched * grown(bent, THIN) * (1 - free)
    trust = torch.full_like(mask, len(SCALES))
    for on, scales in ((coat, LATE), (light, GROUND), (ground, LATE if scene else GROUND), (drawn, DRAWN)):
        trust = torch.where(on > .5, torch.full_like(mask, scales), trust)
    notes.update(canvas=canvas, free=free, light=light, coat=coat, trust=trust / len(SCALES))
    out = draw(model, vae, canvas, [trust], prompt, seeds=(seed,))[0]

    def keep(new, old, on, by):
        """The new picture with the colours of the old one, as means over +- `by` cells. Not close to the rim of `on`:
        there an edge may have moved."""
        mean = lambda z: torch.stack([soft(c * on, by) for c in z]) / soft(on, by).clamp_min(1e-3)
        return new + soft(shrunk(on, NEAR), NEAR) * (mean(old) - mean(new))
    result = paste(canvas, keep(out, canvas, own, WIDE), free)
    result = paste(result, keep(out, canvas, own, NEAR), coat)
    return paste(result, keep(canvas, out, 1 - o, WIDE), light).clamp(-1, 1)


# ------------------------------------------------------------------------------------------------ the method


def imagine(model, vae, image, mask, prompt, in_place, new=(), seed=0):
    """The sketches: (copied scales, number, picture).
    In place: everything outside the mask is copied completely. For a new scene around an object, the words of the
    object are taken out of the prompt: it is already there, and the model would draw its own "white horse" behind it.
    Else the whole picture is drawn again: careful sketches start from the source, free ones from a step back."""
    far, old_place = image, mask
    if not in_place:
        with torch.autocast('cuda', enabled=False):
            far, old_place = step_back(image, clean_plate(image, closed(grown(mask, NEAR))), mask)
    keep = lambda c: torch.where(mask > .5, c, len(SCALES)) if in_place else c
    if in_place and kept_objects(mask):
        own = words_of(model, vae, image, 1 - mask, prompt, new)
        prompt = prompt[[n for n in range(len(prompt)) if n not in own]]
    out = []
    for start, plan in ((image, CAREFUL), (far, FREE)):
        todo = [(c, k) for c, many in plan for k in range(many)]
        for j in range(0, len(todo), 4):
            some = todo[j:j + 4]
            drawn = draw(model, vae, start, [keep(c) for c, _ in some], prompt, seeds=[seed + k for _, k in some],
                         stop=SKETCH)
            out += [(c, k, z) for (c, k), z in zip(some, drawn)]
    return out, far, old_place


def choose(tries, careful=True):
    """tries: [(copied scales, how clearly the sketch shows the edit, how well the object fits into the picture 0..1)].
    The most careful level where the edit is visible, and there the best sketch (clear x fitting). Visible: clearer than
    noise, and at least two thirds as good as the best sketch of all. Sketches that do not fit at all count only if all
    are like that. Nowhere visible: the best one of the careful sketches, so that at least nothing is lost.
    Not careful: nothing of the old picture is taken from the sketch anyway (only the hat, only the new scene around the
    object). Then it is simply the best sketch."""
    good = [clear * fits for _, clear, fits in tries] if any(t[2] for t in tries) else [t[1] for t in tries]
    ok = [i for i, t in enumerate(tries) if not careful or (t[1] >= NOISE and good[i] >= VISIBLE * max(good))]
    level = max((tries[i][0] for i in ok), default=0)
    ok = [i for i in ok if not careful or tries[i][0] == level] or [i for i, t in enumerate(tries) if t[0] > 2]
    return max(ok, key=lambda i: good[i])


def shown(edit, area, top=0.05):
    """How clearly does a picture show the edit? The mean of its edit map in the clearest places of the area."""
    d = F.avg_pool2d(edit[None, None], 5, 1, 2, count_include_pad=False)[0, 0][coarse(area) > .5]
    return float(d.sort(descending=True)[0][:max(4, int(top * d.numel()))].mean()) if d.numel() else 0.0


def tried(model, vae, eyes, image, mask, texts, stays, thing, new=(), seed=0):
    """The sketches, and for `choose` what they show: (copied scales, how clear, how well the object fits).
    It fits into a drawing of the whole picture if the picture does not cut it off. An object that is replaced in place
    should stand where the old one stood: which share of the old place does it fill? (Not a tomato on a stalk.)"""
    olds, tries = objects(mask), []
    sketches, far, old_place = imagine(model, vae, image, mask, texts[0], not stays, new, seed)
    for start, old, free in ((image, mask, False), (far, old_place, True)):
        some = [z for c, _, z in sketches if (c <= 2) == free]
        for z, edit in zip(some, edit_maps(model, vae, [start] + some, texts)):
            with torch.autocast('cuda', enabled=False):
                obj = mask if not thing else torch.stack(eyes.follow(image, olds, z)).amax(0) if stays else \
                    now(eyes, image, mask, z)
            clear = shown(edit, torch.maximum(obj, old) if stays else mask) if float(obj.sum()) > 500 else -1e9
            fits = float(along_rim(obj) <= .02) if stays else float((obj * mask).sum() / mask.sum())
            tries.append((sketches[len(tries)][0], clear, fits) if clear > -1e9 else (0, clear, 1.))     # no object
    return sketches, tries


def compare_prompts(source, target, tokenizer):
    """What does the target prompt change? Returns the `words` of `simple_edit`: the places of its new words among the
    tokens; 'adds' (no word is gone), 'moves' (only the action is another one: all lost words end in -ing) or 'swaps';
    the places of the lost words and of the other ones in the source prompt. tokenizer: the one of the text encoder."""
    def split(text):
        """[word in lower case, places of its tokens]; small words do not count."""
        out = []
        for k, x in enumerate(tokenizer.convert_ids_to_tokens(tokenizer(text).input_ids)[:-1]):
            if x.startswith('\u2581') or x in ',.;' or not out:
                out.append(['', []])
            out[-1][0] += x.strip('\u2581,.;').lower()
            out[-1][1].append(k)
        return [(w, k) for w, k in out if w and w not in SKIP]
    old, new, one = split(source), split(target), lambda w: w[:-1] if len(w) > 3 and w[-1] == 's' != w[-2] else w
    known, gone = {one(w) for w, _ in old}, {w for w, _ in old} - {w for w, _ in new}
    still = {one(w) for w, _ in new}
    return ([k for w, places in new if one(w) not in known for k in places],
            'adds' if not gone else 'moves' if all(w.endswith('ing') for w in gone) else 'swaps',
            [k for w, places in old if one(w) not in still for k in places],
            [k for w, places in old if one(w) in still for k in places])


@torch.no_grad()
def simple_edit(model, vae, eyes, image, mask, source_prompt, target_prompt, retain_object, *,
                words=((), 'swaps', (), ()), seed=0, notes=None):
    """image [3,H,W] in -1..1, mask [H,W] 0/1: the object or the place that changes, prompts: text features [n,c].
    retain_object: the object stays the same one and gets a new pose. words: from `compare_prompts`, the places of the
    new words, whether the prompt adds something, moves the object or swaps something, the places of the lost words and
    of the other ones in the source prompt.
    Returns the edited picture."""
    notes, texts = {} if notes is None else notes, [target_prompt, source_prompt]
    with torch.autocast('cuda', enabled=False):
        if along_rim(mask) >= HALF:                              # the background: everything but the objects that stay
            mask = 1 - sum(kept_objects(mask), mask * 0)
    if words[1] == 'swaps' and not retain_object:                # only the flowers, not the vase
        mask = replaced(model, vae, image, mask, source_prompt, *words[2:])
    with torch.autocast('cuda', enabled=False):
        thing = retain_object or (along_rim(mask) < HALF and is_thing(eyes, image, mask))

    def best(free):
        """Sketch and choose. free: the whole picture may change, otherwise only the inside of the mask."""
        sketches, tries = tried(model, vae, eyes, image, mask, texts, free, thing, words[0], seed)
        copied, k, sketch = sketches[choose(tries, free or (words[1] != 'adds' and not kept_objects(mask)))]
        notes.update(tries=tries, pick=(copied, k), imagined=sketch, thing=thing, stays=free)
        notes.update({f'sketch{c}{n}': z for c, n, z in sketches})
        return sketch, copied > 2 or not free                    # the second: it shows the same place as the source

    if retain_object or (thing and words[1] == 'moves'):         # A: the same object in a new pose
        made = new_pose(model, vae, eyes, image, mask, texts, *best(True), () if retain_object else words[0], notes)
    else:                                                        # B: something new
        made = joined(model, vae, eyes, image, mask, texts, *best(True), words[0], notes) \
            if thing and words[1] == 'adds' else None
        if made is None:
            made = in_place(model, vae, eyes, image, mask, texts, best(False)[0], words, thing, notes)
    return finish(model, vae, image, mask, target_prompt, *made, notes, seed=seed)
