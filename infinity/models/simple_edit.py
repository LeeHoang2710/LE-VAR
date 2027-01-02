"""Draw it in the photo: image editing with a next-scale model. Nothing is trained.

An edit looks unreal when things are cut out, resized and pasted. So the model draws the edit inside the real photo, and then
it is helped with the only thing it cannot know: how exactly this dog looks.

The model draws 13 scales, from rough (place, pose, main colour) to fine (fur, face, texture). So how much of the photo is
kept is a number of copied scales, and it can be another number at every place: 13 = this place stays as it is, 1 = only the
main colours stay. Every picture of the method is made by this one step, `draw`, with another map. Five steps:

  1. Sketch    How can the edit look in this photo? At the old place few scales are copied, further away more and more
               (`room`). So size, ground, shadow and light fit. (`sketched`)
  2. Choose    The most careful sketch in which the edit is clearly visible. The model itself says how clearly: how much
               better is the picture explained by the target prompt than by the source prompt? A new pose must also show
               the same animal (`alike`), and only once (`crowded`). (`chosen`)
  3. Join      Only the object with its shadow is needed, up to the line where sketch and photo look the same (`join`).
               A moved object enters an empty stage: the old one is taken out first (`clean_plate`), the new one gets its
               real size (`real_size`) and its shadow fades out. A thing that is only added (a hat) is cut out, the real
               object stays (`new_thing`).
  4. Identity  If the object stays the same one: SAM 2 and DINO find for every part of it the same part in the photo.
               It gets its colours and, as a hint, its real coat (`new_pose`).
  5. Paint     The model paints the changed region once more, in one piece. While it paints the fur, it looks at the same
               part of the object in the photo: self-attention values come from there (`painted`, `looked_at`).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.sparse.linalg import spsolve
from torch.nn.functional import scaled_dot_product_attention as sdpa

from infinity.models.basic import apply_rotary_emb
from infinity.models.clean_plate import clean_plate
from infinity.models.mln_mask import _chunks, _reset_kv_cache, bits_to_tokens, ca_probs, encode_text, pack_kv
from infinity.models.space_var_editor import _codes_from_bits, _upsample_codes

SCALES = [(1, 1), (2, 2), (4, 4), (6, 6), (8, 8), (12, 12), (16, 16), (20, 20), (24, 24), (32, 32), (40, 40), (48, 48),
          (64, 64)]
GUIDE = 4.0                             # how strongly a drawing follows the prompt
SKETCH = 10                             # scales of a sketch
POSES = ((5, 2), (4, 2), (3, 4), (2, 4), (1, 4))    # (copied scales, number of sketches) of a new pose, drawn at its place
FIRST, THEN = ((2, 4),), ((3, 4),)      # of a new thing: first free ones, they show its colour
SCENE = ((1, 4),)                       # of a new scene: nothing but the main light of the old one
ROOM = 0.7, 0.35                        # how far from the old place a new pose, a new thing may reach, in its sizes
HALF = 0.5                              # "most of it", used wherever something has to be clear or visible
MOST = 0.8                              # "nearly all of it"
VISIBLE, NOISE = 2 / 3, 10              # the edit is visible if it is this much as clear as in the clearest sketch; a lower
                                        # score than this is only noise
LOOK, LOOK_AT = 0.85, (9, 10, 11)       # share of the values that come from the photo, and at which scales: pattern
                                        # and fur; the finest edges (eyes) are free
AREA = 0.15                             # what changed ground costs, compared with a visible line
BODY, EARTH = 8, 10                     # copied scales of the last painting: the object, and the ground of the sketch
LOSS = 0.2                              # the real coat may take away this share of the edit, not more
SKIP = set('a an the of with on in and is are to its at by from between into next photo it'.split())
CELLS = 64                              # cells per side: of the finest scale, and of a close-up (its parts, for DINO)
THIN, NEAR, WIDE = 0.5, 1.5, 3          # widths of all strips, soft borders and means, in cells
REACH, ENOUGH, FITS = (1.5, 3, 5), 2, 2 # moving the coat, in parts: how far matches count, how many, how exact


# ------------------------------------------------------------------------------------------------ the drawing model


_ROOM = [0]                             # cells of all scales that will be drawn: the size of the memory block


def _attention(sa, x, sched, rope, si, look=None):
    """Self-attention over all scales so far. Keys and values are kept in one block of memory. look: (cells,
    their cells in the photo, seen): the values of the photo are written into the empty list `seen`, block after block;
    later these cells take most of their values from there."""
    B, L, C = x.shape
    start = sum(h * w for _, h, w in sched[:si])
    qkv = F.linear(x, sa.mat_qkv.weight, torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias)))
    q, k, v = qkv.view(B, L, 3, sa.num_heads, sa.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    q = F.normalize(q, dim=-1, eps=1e-12) * sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
    k = F.normalize(k, dim=-1, eps=1e-12)
    if look is not None:
        here, there, seen, writes = look
        if writes:
            seen.append(v[:, :, there])
        else:
            v = v.clone()
            v[:, :, here] = (1 - LOOK) * v[:, :, here] + LOOK * seen.pop(0)
    q, k = apply_rotary_emb(q, k, sched, rope, sa.pad_to_multiplier, sa.rope2d_normalized_by_hw, si)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if sa.cached_k is None:
        sa.cached_k, sa.cached_v = (z.new_empty(B, z.shape[1], _ROOM[0], z.shape[3]) for z in (k, v))
    sa.cached_k[:, :, start:start + L], sa.cached_v[:, :, start:start + L] = k, v
    k, v = sa.cached_k[:, :, :start + L], sa.cached_v[:, :, :start + L]
    return sa.proj(sdpa(q, k, v, scale=sa.scale).transpose(1, 2).reshape(B, L, C))


def _forward(model, x, gss, sched, si, text, first=None, look=None):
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
def looked_at(model, vae, photo, prompt, origin, known):
    """What do the places of the moved object see where they come from in the photo? The model reads the photo; from scale
    9 on the attention values of these places are kept. origin [H,W,2] in -1..1, known [H,W]: where it can be trusted."""
    sched, dev, up = [(1, h, w) for h, w in SCALES], photo.device, vae.quantizer.z_interplote_up
    bits, out, total = vae.encode(photo[None], scale_schedule=sched)[3], [], 0
    _, text, gss, x, _ = _start(model, (prompt,), 1, sched, len(SCALES))
    try:
        for si, (_, h, w) in enumerate(sched):
            look = None
            if si + 1 in LOOK_AT:
                there = F.grid_sample(origin.permute(2, 0, 1)[None], _centres(h, w, dev), align_corners=False)[0]
                cx, cy = (((there[j] + 1) / 2 * n).long().clamp(0, n - 1) for j, n in ((0, w), (1, h)))
                on = (F.adaptive_avg_pool2d(known[None, None], (h, w)).flatten() > HALF).nonzero()[:, 0]
                look = (on, (cy * w + cx).flatten()[on], [], True) if len(on) else None
            _forward(model, x.float(), gss, sched, si, text, look=look)
            out.append(look and (*look[:3], False))
            if si + 1 < len(sched):
                total = total + _upsample_codes(_codes_from_bits(vae, bits[si].to(dev).reshape(1, 1, h, w, -1).float()), sched[-1], up)
                x = bits_to_tokens(model, total, sched[si + 1], up)
    finally:
        _reset_kv_cache(model, False)
    return out


def _centres(h, w, dev):
    y, x = ((torch.arange(n, device=dev).float() + .5) / n * 2 - 1 for n in (h, w))
    return torch.stack([x[None].expand(h, w), y[:, None].expand(h, w)], -1)[None]


@torch.no_grad()
def draw(model, vae, canvas, keeps, prompt, *, seeds=(0,), stop=len(SCALES), tau=0.5, look=None):
    """The one drawing step, for several drawings at once. canvas [3,H,W] in -1..1, prompt: features [n,c].
    keeps: for every drawing, how many of the first scales are copied from the canvas: one number, or a map [H,W] with a
    number for every place (13 = this place stays as it is). The prompt draws the other scales.
    look: see `looked_at`: what the places of the object see in the photo, for every scale.
    Returns a list of pictures."""
    dev, sched, K = canvas.device, [(1, h, w) for h, w in SCALES], len(seeds)
    up, down = vae.quantizer.z_interplote_up, vae.quantizer.z_interplote_down
    codes = lambda b: _codes_from_bits(vae, b.float())
    keep = torch.stack([torch.as_tensor(k, device=dev).float().expand(canvas.shape[1:]) for k in keeps])[:, None]
    split = lambda z: [codes(b.to(dev).reshape(1, 1, h, w, -1)) for b, (_, h, w) in
                       zip(vae.encode(z[None], scale_schedule=sched)[3], sched)]
    known = split(canvas)
    goal, total = sum(_upsample_codes(c, sched[-1], up) for c in known), 0
    texts = (prompt, model.cfg_uncond[:prompt.shape[0]].to(prompt))
    cond, text, gss, x, _ = _start(model, texts, K, sched, stop)
    rng = [torch.Generator().manual_seed(int(s)) for s in seeds]
    try:
        for si, (_, h, w) in enumerate(sched):
            x, _ = _forward(model, x.float(), gss, sched, si, text, look=None if look is None else look[si])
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


def words_of(model, vae, image, obj, prompt, new, names=False):
    """The words of the prompt that belong to the object: the model reads them more inside it than outside. New words
    never do. names: only the words that name it ("goat", "cat"), they are by far the strongest."""
    reads, more = {}, 0
    how_likely(model, vae, [image], [prompt], reads=reads)
    for k in (8, 9, 10):
        o = F.adaptive_avg_pool2d(obj[None, None], reads[k].shape[1:])[0, 0]
        mean = lambda on: (reads[k] * on).sum((1, 2)) / on.sum()
        more = more + mean(o) / mean(1 - o) / 3
    more = {n: m for n, m in enumerate(more.tolist()) if m > 1 and n not in set(new)}
    return {n for n, m in more.items() if not names or m > HALF * max(more.values())}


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


def away(mask):
    """The distance of every place to the mask."""
    return torch.from_numpy(ndimage.distance_transform_edt((mask < .5).cpu().numpy())).to(mask)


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


def moved_coat(source, mask, obj, M, size=160, most=200, stays=0.75):
    """The real coat in the new pose: every place of the sketched object gets the source pixels of its part, moved,
    turned and resized like the matches around it (near ones first, then wider ones). It is real only where the moved
    part comes from a place that looks like this part. What has hardly moved does not move at all.
    Returns the moved pixels, where they are real, and where they come from (-1..1)."""
    H, dev, cell = source.shape[-1], source.device, M['cell']
    p, q = M['p'][M['sure']], M['q'][M['sure']]
    if len(p) < 10:
        return source, torch.zeros_like(mask), _centres(H, H, dev)[0]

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
    g = F.interpolate(g, size=(H, H), mode='bilinear').permute(0, 2, 3, 1)
    look = lambda z, how: F.grid_sample(z[None], g, mode=how, padding_mode='zeros', align_corners=False)[0]
    on = (F.interpolate(on, size=(H, H), mode='bilinear')[0, 0] > .9) & (look(mask[None], 'bilinear')[0] > .9)
    w, ok = field(M['p'])
    right = (_looks(M, w) >= MOST * M['best']) & ok & M['known']
    return look(source, 'bicubic').clamp(-1, 1), on.float() * _most_of(M, right, obj), g[0]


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


def transfer(z, size, shift, pad='border'):
    """new place = size * old place + shift (pixels, x + iy)"""
    H, W = z.shape[-2:]
    x = ((torch.arange(W).to(z) + .5 - shift.real) / size / W * 2 - 1)[None].expand(H, W)
    y = ((torch.arange(H).to(z) + .5 - shift.imag) / size / H * 2 - 1)[:, None].expand(H, W)
    return F.grid_sample(z[None], torch.stack([x, y], -1)[None], padding_mode=pad, align_corners=False)[0]


# ------------------------------------------------------------------------------------------------ the canvas


def found(eyes, image, olds, sketch):
    """The old objects in the sketch: cut out and matched with the photo."""
    each = eyes.follow(image, olds, sketch)
    return each, [match(eyes, sketch, o, image, m) if float(o.sum()) > 500 else None for o, m in zip(each, olds)]


FINE = 128                              # the grid on which pictures are joined


def go_on(off, known):
    """off [n,n,3] is known at some places. At the others it goes on as smoothly as possible (Laplace's equation)."""
    n, idx, ask = off.shape[0], -np.ones(known.shape, int), ~known
    N = int(ask.sum())
    if not N or N == ask.size:
        return off * 0 if N else off
    idx[ask] = np.arange(N)
    y, x = np.nonzero(ask)
    D, b, I, J = np.full(N, 1e-6), np.zeros((N, 3)), [], []
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        Y, X = y + dy, x + dx
        ok = (Y >= 0) & (Y < n) & (X >= 0) & (X < n)
        D, Y, X = D + ok, Y.clip(0, n - 1), X.clip(0, n - 1)
        k, u = ok & known[Y, X], ok & ~known[Y, X]
        b[k] += off[Y[k], X[k]]
        I.append(idx[y[u], x[u]]), J.append(idx[Y[u], X[u]])
    I, J = np.concatenate(I), np.concatenate(J)
    out = off.copy()
    out[ask] = spsolve((sparse.diags(D) - sparse.csr_matrix((np.ones(len(I)), (I, J)), (N, N))).tocsc(), b).reshape(N, 3)
    return out


def best_line(a, b, must, keep):
    """The region around `must` with its border where the pictures a and b look the same: a minimum cut. Changed ground
    costs a little, too, so that the region does not grow without a reason; what has to stay (keep) is not for sale.
    Pictures [n,n,3], must and keep [n,n]."""
    n = a.shape[0]
    d, at, S, T = np.sqrt(((a - b) ** 2).sum(-1)), np.arange(n * n).reshape(n, n), n * n, n * n + 1
    rows, cols, cap = [np.full(must.sum(), S)], [at[must]], [np.full(must.sum(), 10 ** 8)]
    for p, q in (((slice(None), slice(0, -1)), (slice(None), slice(1, None))),
                 ((slice(0, -1), slice(None)), (slice(1, None), slice(None)))):
        w = ((d[p] + d[q] + .04) * 1000).ravel()
        rows += [at[p].ravel(), at[q].ravel()]
        cols += [at[q].ravel(), at[p].ravel()]
        cap += [w, w]
    cost = AREA * d * 1000
    cost[[0, -1]] = cost[:, [0, -1]] = cost[keep] = 10 ** 8
    rows, cols, cap = rows + [at[~must]], cols + [np.full((~must).sum(), T)], cap + [cost[~must]]
    net = sparse.csr_matrix((np.concatenate(cap).astype('i4'), (np.concatenate(rows), np.concatenate(cols))), (n * n + 2,) * 2)
    left = net - maximum_flow(net, S, T).flow
    left.data[left.data < 0] = 0
    left.eliminate_zeros()
    r = np.zeros(n * n + 2, bool)
    r[breadth_first_order(left, S, return_predecessors=False)] = True
    return ndimage.binary_fill_holes(r[:-2].reshape(n, n))


def join(image, sketch, tint, obj, mask, keep=None, fade=1):
    """The object comes with its surroundings: hair, shadow and ground were drawn together and stay together. Sketch and
    photo are joined along the line around the old and the new object where both look the same. The light of the
    sketch's ground is changed smoothly so that it fits the photo; the object gets its own colours (tint)."""
    H = image.shape[-1]
    small = lambda z: F.adaptive_avg_pool2d(z[None], FINE)[0].permute(1, 2, 0).float().cpu().numpy()
    big = lambda z: F.interpolate(torch.from_numpy(z).to(image).permute(2, 0, 1)[None], size=(H, H), mode='bicubic')[0]
    a, b = small(image), small(sketch)
    must = ndimage.binary_dilation(small(torch.maximum(obj, mask)[None])[..., 0] > .1)

    def light(known, by, like=None):
        """source - sketch where it is known, as means over +- `by` cells, smoothly going on everywhere else. What is far
        from the light `like` is a thing or a shadow, not light: it counts little."""
        w = known * 1. if like is None else known / (((a - b - like) ** 2).sum(-1) + .04)
        mean = ndimage.gaussian_filter((a - b) * w[..., None], (by, by, 0)) / (ndimage.gaussian_filter(w, by)[..., None] + 1e-6)
        return go_on(mean, known)
    around = ~ndimage.binary_dilation(must, iterations=2)
    around = around if around.any() else ~must
    wide = light(around, FINE / 10, light(around, FINE / 10))
    keep = np.zeros_like(must) if keep is None else ndimage.binary_erosion(small(keep[None])[..., 0] > .9) & ~must
    region = best_line(a, b + wide, must, keep)
    near = light(~region, 4, wide) if not region.all() else wide
    k = (big(ndimage.gaussian_filter(region * 1., 1.)[..., None])[0] * 2 - .5).clamp(0, 1)
    own = soft((obj > .5).float(), THIN / 3)
    w = k * fade
    return (w * (sketch + own * tint + (1 - own) * big(near)) + (1 - w) * image).clamp(-1, 1), k


def real_size(image, mask, stage, sketch, obj, Ms):
    """The animal did not come nearer: it must be as large as it was. How much larger did the model draw it? The same two
    parts of its body (eye and ear) are this much further apart. The sketch is made smaller or larger by this, around the
    middle of the old ground line: so its feet stay on the ground. None: its size is right, or the picture cuts it off."""
    ratios = []
    for M in Ms:
        if M is not None and int(M['sure'].sum()) >= 10:
            p, q = M['p'][M['sure']], M['q'][M['sure']]
            a, b = (p[:, None] - p).abs(), (q[:, None] - q).abs()
            near = (a > 2 * M['cell']) & (a < M['win'][2] / 4)
            ratios.append((b / a.clamp_min(1))[near])
    size = float(torch.cat(ratios).median()) if ratios and len(torch.cat(ratios)) else 1.
    if abs(size - 1) < .05 or along_rim(mask) > .002 or along_rim(obj) > .002:
        return size, None
    y, x = (mask > .5).nonzero().T
    foot = float(x.min() + x.max()) / 2, float(y.max())
    for v, at in zip((obj > .5).nonzero().T.flip(0), foot):          # but never so large that the picture cuts it off
        for end, rim in ((float(v.min()), .02 * len(mask)), (float(v.max()), .98 * len(mask))):
            if (end - at) * (rim - at) > 0:
                size = min(size, max((rim - at) / (end - at), 1.))
    shift = (1 - size) * complex(*foot)
    there = transfer(torch.ones_like(mask)[None], size, shift, 'zeros')[0] > .99
    return size, torch.where(there, transfer(sketch, size, shift), stage)


def new_pose(model, vae, eyes, image, mask, texts, sketch, new, notes):
    """The object stays the same and moves. Its shape comes from the sketch, its identity from the photo: first the
    colours, part by part, then the real coat itself, moved onto the new pose. The coat is only a hint for the painting,
    it is not kept as it is. new: places of new words that may name a thing beside the object (the fish that a bear
    eats): it comes along."""
    olds, none = objects(mask), mask * 0
    with torch.autocast('cuda', enabled=False):
        each, Ms = found(eyes, image, olds, sketch)
        stage = clean_plate(image, mask, grow=WIDE / CELLS)      # the photo without the object and its shadow
        size, sized = real_size(image, mask, stage, sketch, torch.stack(each).amax(0), Ms)
        if sized is not None:
            sketch = sized
            each, Ms = found(eyes, image, olds, sketch)
    obj = torch.stack(each + beside(model, vae, eyes, sketch, torch.stack(each).amax(0), texts[0], new)).amax(0)
    with torch.autocast('cuda', enabled=False):
        body = sketch
        for o, M in zip(each, Ms):
            body = tinted(body, o, M)
        own, reach = (obj > .5).float(), 2 * WIDE * len(mask) / CELLS       # its shadow fades out in front of the stage
        plain, region = join(stage, sketch, body - sketch, obj, none, 1 - grown(own, 2 * WIDE), (1 - away(own) / reach).clamp_min(0))
        region = torch.maximum(region, grown(mask, WIDE))
        coat, real, origin = image, none, _centres(*mask.shape, mask.device)[0]
        for o, m, M in zip(each, olds, Ms):
            if M is not None:
                c, r, g = moved_coat(image, m, (o > .5).float(), M)
                origin = torch.where(r[..., None] > .5, g, origin)
                coat, real = torch.where(r > .5, c, coat), torch.maximum(real, r)
        real = no_crumbs(real, of=obj) * shrunk((obj > .5).float(), THIN)
    before, after = edit_maps(model, vae, [image, plain, paste(plain, coat, real)], texts)
    lost = undone(before, after, obj)                            # no open eyes on a cat that sleeps now
    real = real * (1 - lost)
    notes.update(size=size, stage=stage, obj=obj, body=body, region=region, plain=plain, lost=lost, real=real)
    return paste(plain, coat, real), obj, region, (image, texts[1], origin, real)


def new_things(model, vae, eyes, image, sketch, prompt, new, where):
    """What did the new words bring into the place of the mask? First: what is read there more than in the photo? If
    things that can be cut out explain most of it (a hat, slices of pepperoni), these are new. Else an old thing has
    changed (the water in a vase is green now): then the words name this one (where)."""
    more = read_map(model, vae, sketch, prompt, new, before=image)
    with torch.autocast('cuda', enabled=False):
        things, more = named_things(eyes, sketch, more), more.clamp_min(0)
        known = float((coarse(torch.stack(things).amax(0)) * more).sum()) if things else 0.
        return things if known > HALF * float(more.sum()) else named_things(eyes, sketch, where)


def beside(model, vae, eyes, sketch, own, prompt, words):
    """Which things did the model draw outside the object because of these words? The fish that a bear eats is a thing.
    The grass is not: it is larger than the object or runs on to the rim of the picture."""
    if not len(words):
        return []
    where = read_map(model, vae, sketch, prompt, words)
    with torch.autocast('cuda', enabled=False):
        return [t for t in named_things(eyes, sketch, where) if float((t * own).sum()) < HALF * float(t.sum())
                and along_rim(t) < .01 and float(t.sum()) < float(own.sum())]


def now(eyes, image, mask, sketch, where=None):
    """What has become of the old object in a sketch? SAM 2 follows it. It can lose it when it is another thing now (a
    basket that became a bowl). Then it is the thing that the new words name (where), or else the whole place."""
    obj = torch.stack(eyes.follow(image, objects(mask), sketch)).amax(0)
    lost = lambda: float((obj * mask).sum()) < .05 * float(mask.sum())
    if lost() and where is not None:
        obj = torch.stack([obj, *named_things(eyes, sketch, where)]).amax(0)
    return mask if lost() else obj


def beside_same(eyes, image, mask, sketch, things):
    """Where do the new things of a sketch belong in the photo? Beside the same parts of the object (a cup at the paw):
    the way from the ten nearest parts to the places they match. Returns the shift of every thing, x + iy."""
    Ms = found(eyes, image, objects(mask), sketch)[1]
    p, q = (torch.cat([mask[:0, 0] + 0j] + [M[k][M['sure']] for M in Ms if M is not None]) for k in 'pq')
    out = []
    for t in things:
        y, x = (t > .5).nonzero()[::20].T.float()
        near = (p[:, None] - torch.complex(x, y)).abs().amin(1).argsort()[:10] if len(p) >= 10 else []
        d = (q - p)[near]
        d = [float(d.real.median()), float(d.imag.median())] if len(near) else [0., 0.]
        for k, v in enumerate((x, y)):                               # the picture must not cut the new thing
            lo, hi = float(v.min()), float(v.max())
            d[k] = min(max(d[k], min(0., .02 * len(mask) - lo)), max(0., .98 * len(mask) - hi))
        out.append(complex(*d))
    return out


def new_thing(model, vae, eyes, image, mask, texts, sketch, words, thing, notes):
    """Something new is in the sketch. If the prompt only adds things (a hat, a cup), they are cut out and joined with
    the photo, the object keeps every pixel. If nothing can be cut out (a peeled banana), or if it is the object itself
    (a torn bear): None, then the object has changed like in a new pose. Else the whole old place has changed."""
    new, change, *_ = words
    where, none = read_map(model, vae, sketch, texts[0], new), mask * 0
    # a mask without an object is the place of the new thing itself: above the cat's head is the hat, the cat stays
    keep = None if thing else 1 - mask
    near = (room(mask, 0, ROOM[1]) < len(SCALES)).float() if thing else grown(mask, NEAR)
    things = [t for t in new_things(model, vae, eyes, image, sketch, texts[0], new, where)
              if float((t * near).sum()) > HALF * float(t.sum())] if change == 'adds' else []
    if change == 'adds' and thing and (not things or any(float((t * mask).sum()) > HALF * float(mask.sum()) for t in things)):
        return None
    with torch.autocast('cuda', enabled=False):
        if things:
            canvas, obj, region = image, none, none
            for t, d in zip(things, beside_same(eyes, image, mask, sketch, things) if thing else [0j] * len(things)):
                t = (transfer(t[None], 1., d, 'zeros')[0] > .5).float()
                near = 1 - grown(t, WIDE)                        # room for its shadow, not more
                canvas, r = join(canvas, transfer(sketch, 1., d), 0, t, none, near if thing else torch.maximum(near, keep))
                obj, region = torch.maximum(obj, t), torch.maximum(region, r)
        else:
            obj = now(eyes, image, mask, sketch, where)
            canvas, region = join(image, sketch, 0, obj, mask, keep)
    notes.update(obj=obj, region=region, where=where, things=len(things), real=none)
    return canvas, obj, region, None


def new_scene(image, mask, sketch, notes):
    """The scene around an object changes. Everything is taken from the sketch, and the real object stands in front."""
    with torch.autocast('cuda', enabled=False):
        kept = shrunk(1 - mask, THIN)
        edge = soft(1 - mask, THIN / 4)
        canvas = edge * image + (1 - edge) * sketch
    notes.update(obj=mask * 0, real=kept, region=1 - kept)
    return canvas, mask * 0, 1 - kept, None


def painted(model, vae, canvas, obj, region, prompt, look, notes, seed=0):
    """The model paints the canvas once more, in one piece. The photo around the region stays, the ground of the sketch
    gets the fine scales that a sketch does not have, and the object is free from scale 9 on: fur, face and edges."""
    o = grown((obj > .3).float(), THIN)
    trust = torch.where(region > .02, torch.full_like(obj, EARTH), torch.full_like(obj, len(SCALES)))
    trust = torch.where(o * (region > .02) > .5, torch.full_like(obj, BODY), trust)
    out = draw(model, vae, canvas, [trust], prompt, seeds=(seed,), look=look and looked_at(model, vae, *look))[0]
    for on in (o, 1 - o):                                        # painting may shift the colours: back to the canvas
        mean = lambda z: torch.stack([soft(c * on, WIDE) for c in z]) / soft(on, WIDE).clamp_min(1e-3)
        out = out + soft(on, THIN) * (mean(canvas) - mean(out))
    notes.update(canvas=canvas, trust=trust / len(SCALES))
    return paste(canvas, out, (region > .02).float()).clamp(-1, 1)


# ------------------------------------------------------------------------------------------------ the method


def room(mask, copied, reach):
    """Where may the model draw, and how free? At the old place only the `copied` scales stay. The further away, the
    more is kept, and from a distance of `reach` times the size of the object on everything. So the model always sees
    the real place, and draws the object there with the right size, on the right ground, with its shadow."""
    return (copied + (len(SCALES) - copied) * away(mask) / (reach * float(mask.sum().clamp_min(1)) ** .5)).clamp(max=len(SCALES))


def coloured(image, mask, sketch, where):
    """The old object in the colour of the new one: the mean colour of the places where the new words are read most
    clearly in a free sketch. Its light and shape stay. (Milk becomes juice: else the glass would stay white.)"""
    w = fine((where > HALF * where.max()).float(), mask) * grown(mask, NEAR) * (where.max() > 0)
    if float(w.sum()) < 500:
        return image
    mean = lambda z, on: (z * on).sum((1, 2), keepdim=True) / on.sum()
    return (image + soft(mask, THIN) * (mean(sketch, w) - mean(image, mask))).clamp(-1, 1)


def imagine(model, vae, image, prompt, keep, plan, seed=0):
    """Sketches: (copied scales, number, picture). keep(copied): the map of the copied scales. plan: see POSES."""
    todo, out = [(c, k) for c, many in plan for k in range(many)], []
    for j in range(0, len(todo), 4):
        some = todo[j:j + 4]
        drawn = draw(model, vae, image, [keep(c) for c, _ in some], prompt, seeds=[seed + k for _, k in some], stop=SKETCH)
        out += [(c, k, z) for (c, k), z in zip(some, drawn)]
    return out


def choose(rows, simply=False):
    """The most careful level where the edit is visible, and there the best sketch: how clear (above the noise) x how
    fitting. Visible: at least two thirds as good as the best sketch of all. simply: the best one (a new scene: nothing
    old is taken from it)."""
    fits = [r[3] for r in rows] if any(r[3] for r in rows) else [1] * len(rows)
    good = [max(r[2] - NOISE, 0) * f for r, f in zip(rows, fits)]
    if not any(good):                                            # no sketch shows the edit: at least lose nothing
        return max(range(len(rows)), key=lambda i: (rows[i][0], rows[i][2] * fits[i]))
    ok = [i for i in range(len(rows)) if simply or good[i] >= VISIBLE * max(good)]
    level = max(rows[i][0] for i in ok)
    return max((i for i in ok if simply or rows[i][0] == level), key=lambda i: good[i])


def alike(eyes, image, mask, sketch, obj):
    """Is it still the same animal? Every part of the one looks for its best partner in the other, both ways: the mean
    likeness. A distorted body or another breed finds worse partners."""
    def parts(z, o):
        win, side = window(o), 448
        f = F.normalize(eyes.parts(crop(z, win, side).clamp(-1, 1)), dim=-1)
        return f[F.adaptive_avg_pool2d(crop(o[None], win, side)[None], int(len(f) ** .5)).flatten() > .6]
    if float(obj.sum()) < 500:
        return 0.0
    s = parts(image, mask) @ parts(sketch, obj).T
    return float(s.amax(1).mean() + s.amax(0).mean()) / 2 if s.numel() else 0.0


def crowded(model, vae, eyes, image, mask, prompt, new, sketch, least=0.1):
    """Did the model draw the object a second time (a third animal next to a goat and a cat)? Something with its name
    stands beside it, at least a tenth as large."""
    own = words_of(model, vae, image, mask, prompt, new, names=True)
    with torch.autocast('cuda', enabled=False):
        obj = torch.stack(eyes.follow(image, objects(mask), sketch)).amax(0)
    return any(float(t.sum()) > least * float(mask.sum()) for t in beside(model, vae, eyes, sketch, obj, prompt, own))


def chosen(model, vae, eyes, image, mask, prompt, new, rows, way):
    """The place of the chosen sketch in rows. A crowded pose is dropped and the next one is taken."""
    left = list(range(len(rows)))
    while True:
        i = left[choose([rows[j] for j in left], way == 'scene')]
        if way != 'pose' or len(left) == 1 or not crowded(model, vae, eyes, image, mask, prompt, new, rows[i][4]):
            return i
        left.remove(i)


def shown(edit, area, top=0.05):
    """How clearly does a picture show the edit? The mean of its edit map in the clearest places of the area."""
    d = F.avg_pool2d(edit[None, None], 5, 1, 2, count_include_pad=False)[0, 0][coarse(area) > .5]
    return float(d.sort(descending=True)[0][:max(4, int(top * d.numel()))].mean()) if d.numel() else 0.0


def posed(model, vae, eyes, image, mask, texts, sketches):
    """The marks of the new poses: how clear the edit is, and how well it fits: is it still the same animal (0 if the
    picture cuts it off)?"""
    rows = []
    for (c, k, z), edit in zip(sketches, edit_maps(model, vae, [image] + [z for *_, z in sketches], texts)):
        with torch.autocast('cuda', enabled=False):
            obj = torch.stack(eyes.follow(image, objects(mask), z)).amax(0)
            fits = float(along_rim(obj) <= along_rim(mask) + .02) * alike(eyes, image, mask, z, (obj > .5).float())
        rows.append((c, k, shown(edit, torch.maximum(obj, mask)) if float(obj.sum()) > 500 else -1e9, fits, z))
    return rows


def sketched(model, vae, eyes, image, mask, texts, way, thing, words, seed=0):
    """The sketches with two marks for `choose`: (copied scales, number, how clear the edit is, how well it fits,
    picture). A pose fits as well as the object is still the same one (0 if the picture cuts it off more than before); a
    new object, if it fills the place of the old one (not a tomato on a stalk); an added thing, if the picture does not
    cut it."""
    rows, (new, change, *_) = [], words

    if way == 'pose':
        reach = lambda c: ROOM[0] * (2 if c == 1 else 1)         # a pose without a layout needs more room
        near = imagine(model, vae, image, texts[0], lambda c: room(mask, c, reach(c)), POSES, seed)
        return posed(model, vae, eyes, image, mask, texts, near)

    def marked(sketches):
        for (c, k, z), edit in zip(sketches, edit_maps(model, vae, [image] + [z for *_, z in sketches], texts)):
            with torch.autocast('cuda', enabled=False):
                obj = now(eyes, image, mask, z) if thing and change == 'swaps' else mask
            fits = float((obj * mask).sum() / mask.sum())
            if way == 'thing' and change == 'adds':
                added = named_things(eyes, z, read_map(model, vae, z, texts[0], new))
                fits = float(all(along_rim(t) < .01 for t in added))
            rows.append((c, k, shown(edit, mask), fits, z))
    prompt, keep = texts[0], lambda c: room(mask, c, ROOM[1])
    if way == 'scene':                       # the object that stays is already there: its words would draw a second one
        own = words_of(model, vae, image, 1 - mask, prompt, new)
        prompt, keep = prompt[[n for n in range(len(prompt)) if n not in own]], \
            lambda c: torch.where(mask > .5, c, len(SCALES))
    if way == 'scene':
        marked(imagine(model, vae, image, prompt, keep, SCENE, seed))
        return rows
    marked(imagine(model, vae, image, prompt, keep, FIRST, seed))
    if change == 'swaps':
        best = max(rows, key=lambda r: r[2])[4]
        image_ = coloured(image, mask, best, read_map(model, vae, best, texts[0], new))
    else:
        image_ = image
    marked(imagine(model, vae, image_, prompt, keep, THEN, seed))
    return rows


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
def prepared(model, vae, eyes, image, mask, source_prompt, retain_object, words):
    """What has to be done? Returns the mask, whether it holds an object, and the way: 'pose', 'thing' or 'scene'."""
    with torch.autocast('cuda', enabled=False):
        if along_rim(mask) >= HALF:                              # the background: everything but the objects that stay
            mask = 1 - sum(kept_objects(mask), mask * 0)
    if words[1] == 'swaps' and not retain_object:                # only the flowers, not the vase
        mask = replaced(model, vae, image, mask, source_prompt, *words[2:])
    with torch.autocast('cuda', enabled=False):
        thing = retain_object or (along_rim(mask) < HALF and is_thing(eyes, image, mask))
    return mask, thing, 'scene' if not retain_object and kept_objects(mask) else \
        'pose' if words[1] != 'adds' and (retain_object or (thing and words[1] == 'moves')) else 'thing'


@torch.no_grad()
def composed(model, vae, eyes, image, mask, texts, way, thing, sketch, words, notes, seed=0):
    """From the chosen sketch to the finished picture."""
    made = new_scene(image, mask, sketch, notes) if way == 'scene' else \
        new_thing(model, vae, eyes, image, mask, texts, sketch, words, thing, notes) if way == 'thing' else None
    canvas, obj, region, look = made or new_pose(model, vae, eyes, image, mask, texts, sketch, words[0], notes)
    return painted(model, vae, canvas, obj, region, texts[0], look, notes, seed)


@torch.no_grad()
def simple_edit(model, vae, eyes, image, mask, source_prompt, target_prompt, retain_object, *,
                words=((), 'swaps', (), ()), seed=0, notes=None):
    """image [3,H,W] in -1..1, mask [H,W] 0/1: the object or the place that changes, prompts: text features [n,c].
    retain_object: the object stays the same one and gets a new pose. words: from `compare_prompts`, the places of the
    new words, whether the prompt adds something, moves the object or swaps something, the places of the lost words and
    of the other ones in the source prompt.
    Returns the edited picture."""
    notes, texts = {} if notes is None else notes, [target_prompt, source_prompt]
    mask, thing, way = prepared(model, vae, eyes, image, mask, source_prompt, retain_object, words)
    rows = sketched(model, vae, eyes, image, mask, texts, way, thing, words, seed)
    row = rows[chosen(model, vae, eyes, image, mask, target_prompt, words[0], rows, way)]
    notes.update(rows=rows, pick=row[:2], imagined=row[4], way=way)
    return composed(model, vae, eyes, image, mask, texts, way, thing, row[4], words, notes, seed)
