"""Scale-role editing on Infinity: three regions, and one job per group of scales.

Regions, updated at every scale from 3 to `object_end`, before that scale is written:
  object      where the target prompt draws the object now (attention to its words)
  uncovered   inside the mask, but no longer object
  background  everything else: always returns to the source
The editable area is mask + object, so nothing else can be redrawn.

  scales 1..source_scales    scene    copy the source bits
  scales ..fit_end           shape    keep a source bit while the target prompt agrees with it
  scales ..K                 detail   sample from the target prompt
Source look: edited cells attend to their own prefix and to matching source cells in one softmax, so
the model chooses. Source cells keep their position encoding; without it the output is noise.

Passes: T (target prompt, edited prefix), N (empty prompt, edited prefix), S (source prompt, source
prefix); D (source prompt, edited prefix) while carrying. Target images are never an input. See docs/SCALE_ROLE_EDIT.md.
"""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as sdpa

from infinity.models.basic import apply_rotary_emb
from infinity.models.object_cutout import fill_gaps
from infinity.models.mln_mask import (_chunks, _reset_kv_cache, _sample_bits, bits_to_tokens,
                                      ca_probs, encode_text, pack_kv)
from infinity.models.space_var_editor import (_codes_from_bits, _source_fit_gate,
                                              _token_probs_to_vae_bits, _upsample_codes,
                                              _vae_bits_to_token_bits)


@dataclass
class ScaleRoleConfig:
    # all scale numbers are 1-based
    source_scales: int = 3          # copied from the source; 0 for colour edits, 4 blocks new poses
    # regions
    grow_added: float = 0.15        # the same when retain_object is false
    grow: float = 0.15              # how far the object may leave the mask, share of image width
    object_start: int = 3           # first scale that looks for the object; above 3, the canvas is open before
    object_end: int = 8             # last one; the regions are frozen afterwards
    object_threshold: float = 0.45  # object-word attention that counts as object, 0..1
    object_low: float = 0.2         # weaker cells joined to the object also count (thin legs, tails)
    margin: float = 0.02            # editable rim around mask + object, share of image width
    attn_blocks: Sequence[int] = tuple(range(3, 16))  # 0-based blocks for the object words
    # source look
    look: float = 1.0               # weight of source-object cells (retain_object only); 1 = equal
    look_start: int = 3             # first scale that reads the source object
    look_position: float = 1.0      # share of the position angles used when reading the source, before
    look_position_late: float = 1.0 # and from split_start (SynPS): 1 = same place, 0 = content only
    look_blocks: Sequence[int] = tuple(range(32))  # blocks that read the source
    plate_start: int = 5            # first scale at which uncovered cells return to the plate
    first_fit: float = 0.0          # fit_scale of the first free scale; 0 = same as the others
    tone: float = 0.0               # pull the object's mean features to the source object's, 0..1
    tone_scales: Sequence[int] = (5, 6, 7, 8)
    inner_scales: int = 0           # inside the mask, copy the source up to this scale
    match_blocks: Sequence[int] = (5, 6, 7, 8, 13, 14, 15)  # blocks whose attention finds the same part
    sampled: Sequence[int] = ()     # scales <= fit_end that draw bits at random (different drafts)
    refine_from: int = 8            # second pass: first scale drawn again on top of the placed draft
    # carry the source object into the new pose; second pass only
    carry: float = 0.0              # 1 = on. Bits then lead to the source object moved along the matches
    carry_from: int = 8             # first scale that uses it
    match_scales: Sequence[int] = (7, 8, 9)     # scales whose Q (edit) and K (source) give the matches
    match_position: float = 0.4     # share of the position angles used for matching
    same_colour: float = 45.0       # no carrying where source and drawing differ more than this (0..255, smoothed)
    keep_edit: float = 2.5          # no carrying where the two prompts disagree this much (x median)
    edit_scales: Sequence[int] = (6, 7, 8, 9, 10)   # scales that measure the disagreement
    look_background: float = 1.0    # weight of source-background cells for uncovered cells
    split_start: int = 6            # before this scale the regions are too coarse to tell apart:
                                    # the whole area reads the object, nothing reads background
    # bits
    fit_end: int = 7                # last scale that may keep source bits
    source_rho: float = 0.80
    fit_scale: float = 0.05
    cfg: float = 4.0
    away: float = 0.0               # push away from the source prompt; falls to 0 at the last scale
    tau: float = 0.5
    top_k: int = 900
    top_p: float = 0.97
    seed: int = 0
    stop_scale: int = 0             # quick trials: decode after this scale (0 = all)


def _grid(m: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.adaptive_avg_pool2d(m[None, None].float(), (h, w))[0, 0]


def _smooth_up(m: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(m[None, None].float(), size=(h, w), mode='bilinear',
                         align_corners=False)[0, 0]


def _dilate(m: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return m
    return F.max_pool2d(m[None, None].float(), 2 * r + 1, stride=1, padding=r)[0, 0]


def _rescale(x: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
    """0 = typical outside value (or the low end inside if there is no outside), 1 = high end inside."""
    x = x.float()
    if not bool(inside.any()):
        return torch.zeros_like(x)
    ref = x[~inside] if int((~inside).sum()) >= 4 else x[inside]
    lo = ref.median() if ref.numel() == int((~inside).sum()) else ref.min()
    hi = torch.quantile(x[inside], 0.95)
    return ((x - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)


def _touching(area: torch.Tensor, core: torch.Tensor) -> torch.Tensor:
    """Connected parts of `area` that touch `core`."""
    from scipy.ndimage import label
    lab, _ = label(area.cpu().numpy() > 0, structure=np.ones((3, 3)))
    keep = np.unique(lab[(core.cpu().numpy() > 0) & (lab > 0)])
    return torch.from_numpy(np.isin(lab, keep) & (lab > 0)).to(area.device).float()


def find_object(att, canvas, core, high, low=None):
    """Object region (0/1) from a 0..1 attention map: strong cells, plus weaker cells joined to them,
    without holes. Strong parts must touch the mask."""
    from scipy.ndimage import binary_fill_holes
    strong = _touching((att > high).float() * canvas, core)
    if low is not None and low < high and bool(strong.any()):
        strong = _touching((att > low).float() * canvas, strong)
    return torch.from_numpy(binary_fill_holes(strong.cpu().numpy() > 0)).to(att.device).float()


class _Look:
    """Which source cells each edited cell may read: [(weight per edited cell [L], source cells)].

    Source cells are positions in the cached prefix of all scales so far.
    """

    def __init__(self, banks, turn=None, start=0):
        self.turn, self.start = turn, start              # extra rotation for source reading
        self.banks = [(w, b) for w, b in banks if float(w.max()) > 0 and b.numel()]


def _turn(sched, weight, head_dim, device):
    """cos/sin [2, cells, head_dim/2] that change full position angles into weight * angles."""
    if weight == 1:
        return None
    half = head_dim // 2
    freq = 1.0 / (10000.0 ** (torch.arange(0, half, 2, device=device).float() / half))
    _, H, W = sched[-1]
    out = []
    for _, h, w in sched:
        y = (torch.arange(h, device=device) * (H / h)).round()
        x = (torch.arange(w, device=device) * (W / w)).round()
        ang = torch.cat([(y[:, None] * freq)[:, None].expand(h, w, -1),
                         (x[:, None] * freq)[None].expand(h, w, -1)], -1)
        out.append(ang.reshape(h * w, -1))
    ang = torch.cat(out) * (weight - 1)
    return torch.stack([ang.cos(), ang.sin()])


def _rotate(x, cs):
    a, b = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    c, s = cs.to(x.dtype)
    return torch.stack([c * a - s * b, s * a + c * b], -1).reshape(x.shape)


def match_flow(att, h, w, obj, src, sigma=0.05):
    """Smooth motion field from attention matches. att [L,L]: edited cell -> source cell; obj, src [h,w].

    Returns the matched source position of each cell [h,w,2] (y, x in cells) and a confidence [h,w]:
    the share of neighbours that match both ways and move together."""
    yx = torch.stack(torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij'), -1).reshape(-1, 2).to(att)
    o, c = obj.reshape(-1) > 0.5, src.reshape(-1) > 0.5
    if not bool(o.any()) or not bool(c.any()):
        return yx.view(h, w, 2), obj.new_zeros(h, w)
    a = att * o[:, None] * c[None]
    a = a / a.sum(1, keepdim=True).clamp_min(1e-12)
    fwd, back = a.argmax(1), (a / a.sum(0, keepdim=True).clamp_min(1e-12)).argmax(0)
    ok = (o & ((yx[back[fwd]] - yx).norm(dim=1) <= 1.5)).to(att)
    near = (torch.cdist(yx, yx[fwd]) <= 1.5).T.to(att) * a        # sub-cell position around the best match
    pos = near @ yx / near.sum(1, keepdim=True).clamp_min(1e-12)
    move = pos - yx
    k = torch.exp(-torch.cdist(yx, yx) ** 2 / (2 * (sigma * w) ** 2))
    wt = k * ok[None]
    for _ in range(4):                                           # neighbours that disagree lose their vote
        flow = wt @ move / wt.sum(1, keepdim=True).clamp_min(1e-6)
        agree = torch.exp(-torch.cdist(flow, move) ** 2 / (2 * (0.06 * w) ** 2))
        wt = k * ok[None] * agree
    conf = wt.sum(1) / (k * o[None]).sum(1).clamp_min(1e-6) * o
    # A part that turned to the other side matches as a mirror image: its old look does not fit any more.
    # Local linear map (edit -> source) of the two-way matches: keep turns and mild stretches only.
    near = torch.exp(-torch.cdist(yx, yx) ** 2 / (2 * (1.5 * sigma * w) ** 2)) * ok[None]
    near = near / near.sum(1, keepdim=True).clamp_min(1e-6)
    e, z = yx - (near @ yx)[:, None], pos - (near @ pos)[:, None]
    eye = torch.eye(2).to(att)
    exx = torch.einsum('ij,ija,ijb->iab', near, e, e) + 0.05 * eye
    ezx = torch.einsum('ij,ija,ijb->iab', near, z, e) + 0.05 * eye
    m = (ezx @ torch.linalg.inv(exx.float()).to(ezx)).float()
    det = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
    low = torch.linalg.svdvals(m)[:, 1] * det.sign()
    conf = conf * ((low - 0.3) / 0.2).clamp(0, 1)
    return (yx + flow).view(h, w, 2), conf.view(h, w)


def _self_attention(sa, x, sched, rope_grid, si, look: Optional[_Look], match=None):
    if getattr(sa, 'using_flash', False):
        raise RuntimeError('scale-role editing expects the non-flash attention layout')
    B, L, C = x.shape
    qkv = F.linear(x, weight=sa.mat_qkv.weight,
                   bias=torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias))
                   ).view(B, L, 3, sa.num_heads, sa.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)               # [B,H,L,c]
    if sa.cos_attn:
        mul = sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
        q = F.normalize(q, dim=-1, eps=1e-12).mul(mul).contiguous()
        k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
        v = v.contiguous()
    else:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    q, k = apply_rotary_emb(q, k, sched, rope_grid, sa.pad_to_multiplier,
                            sa.rope2d_normalized_by_hw, si)
    if match is not None and B > 2:                              # where is each edited cell in the source?
        t = match['turn']
        a = _rotate(q[:1], t) @ _rotate(k[2:3], t).transpose(-1, -2) * sa.scale
        match['sum'] = match.get('sum', 0) + a.softmax(-1).mean((0, 1)).float()
    if sa.caching:
        if sa.cached_k is None:
            sa.cached_k, sa.cached_v = k, v
        else:
            k = torch.cat((sa.cached_k, k), dim=2)
            v = torch.cat((sa.cached_v, v), dim=2)
            if si < len(sched) - 1:                              # nothing reads the last scale's cache
                sa.cached_k, sa.cached_v = k, v
            else:
                sa.cached_k = sa.cached_v = None
    if look is None or not look.banks or B < 3:
        out = sdpa(query=q, key=k, value=v, scale=sa.scale, attn_mask=None, dropout_p=0)
    else:
        # T and N read the same source cells; otherwise guidance would multiply the source look.
        ks, vs = [k[:2]], [v[:2]]
        bias = [q.new_zeros(L, k.shape[2])]
        for weight, cells in look.banks:
            ks.append(k[2:3, :, cells].expand(2, -1, -1, -1))
            vs.append(v[2:3, :, cells].expand(2, -1, -1, -1))
            b = torch.where(weight > 1e-3, weight.clamp_min(1e-3).log(), float('-inf'))
            bias.append(b.to(q.dtype)[:, None].expand(L, cells.numel()))
        qe = q[:2]
        if look.turn is not None:
            # Two position codes in one softmax: own cells use the first half, source cells the second.
            qe = torch.cat([qe, _rotate(qe, look.turn[:, look.start:look.start + L])], -1)
            ks = [torch.cat([ks[0], torch.zeros_like(ks[0])], -1)] + [
                torch.cat([torch.zeros_like(kk), _rotate(kk, look.turn[:, c])], -1)
                for kk, (_, c) in zip(ks[1:], look.banks)]
        ke, ve, be = torch.cat(ks, 2), torch.cat(vs, 2), torch.cat(bias, 1)
        del ks, vs, bias
        out = torch.cat([
            torch.cat([sdpa(query=qe[:, :, a:a + 512], key=ke, value=ve, scale=sa.scale,   # in pieces:
                            attn_mask=be[None, None, a:a + 512], dropout_p=0)              # less memory
                       for a in range(0, L, 512)], 2),
            sdpa(query=q[2:], key=k[2:], value=v[2:], scale=sa.scale, attn_mask=None, dropout_p=0)])
    out = out.transpose(1, 2).reshape(B, L, C)
    return sa.proj_drop(sa.proj(out))


def _forward(model, x, gss, sched, rope_grid, si, packed, look, words=None, kvp_t=None, blocks=(),
             match=None):
    """One scale through all blocks. Returns features and the object-word attention [L] or None."""
    att, n_att, li = None, 0, 0
    for ci, chunk in enumerate(_chunks(model)):
        if ci == 0 or not model.add_lvl_embeding_only_first_block:
            x = model.add_lvl_embeding(x, si, sched, need_to_pad=0)
        for blk in chunk:
            with torch.autocast('cuda', enabled=False):
                g1, g2, s1, s2, b1, b2 = (blk.ada_gss + gss).float().unbind(2)
            h = _self_attention(blk.sa, blk.ln_wo_grad(x.float()) * s1.add(1) + b1,
                                sched, rope_grid, si, look if look and li in look.blocks else None,
                                match if match and li in match['blocks'] else None)
            x = x + blk.drop_path(h.float() * g1)
            xn = blk.ca_norm(x)
            if words and li in blocks:
                a = ca_probs(blk, xn[0:1], kvp_t).mean(0)[:, list(words)].sum(-1)
                att, n_att = (a if att is None else att + a), n_att + 1
            x = x + blk.ca(xn, packed).float() * blk.ca_gamma
            x = x + blk.drop_path(blk.ffn(blk.ln_wo_grad(x.float()) * s2.add(1) + b2).float() * g2)
            li += 1
    return x, (att / n_att if n_att else None)


def _drop_source_row(model):
    for chunk in _chunks(model):
        for blk in chunk:
            if blk.sa.cached_k is not None:
                blk.sa.cached_k, blk.sa.cached_v = blk.sa.cached_k[:2], blk.sa.cached_v[:2]


@torch.no_grad()
def scale_role_edit(model, vae, sched, vae_sched, src_bits, src_text, tgt_text, mask_hw,
                    cfg: ScaleRoleConfig, *, retain_object: bool, object_words: Sequence[int],
                    background_edit: bool = False, recon=None, plate_bits=None, back_image=None, cutout=None,
                    draft_bits=None, draft_mask=None, images=None):
    """Edit one image. `object_words`: token positions of the edited object in the target prompt.

    plate_bits: tokens of the source with the old object removed (clean_plate). Cells inside the mask
    that the new object does not cover return to it; without it they are drawn by the model.
    draft_bits, draft_mask: second pass. Tokens of the placed draft are copied before refine_from,
    and the object region is fixed to draft_mask.
    cutout: optional function (image, outline, attention) -> sharp object mask, used after object_end.
    images: (source, placed draft) [3,H,W] in -1..1, for cfg.carry.
    recon: decoded source from an earlier run, to skip one decode.
    background_edit: the mask is the background, so the whole mask is redrawn, nothing outside it,
    and no source look is used.
    """
    dev = src_bits[0].device
    n = len(sched)
    _, fh, fw = vae_sched[-1]
    up_mode, down_mode = vae.quantizer.z_interplote_up, vae.quantizer.z_interplote_down
    mask = (mask_hw.to(dev).float() > 0.5).float()
    H, W = mask.shape
    if not bool(mask.any()):
        raise ValueError('empty edit mask')
    core = (_grid(mask, 128, 128) > 0).float()                   # regions live on a 128x128 grid
    canvas = _dilate(core, int(round((cfg.grow if retain_object else cfg.grow_added) * 128)))
    rim = 0 if background_edit else int(round(cfg.margin * 128))
    obj = core.clone()                                           # until attention says otherwise
    # Until the first look, leave the object room to settle.
    if draft_bits is not None:
        obj = (_grid(draft_mask.to(dev).float(), 128, 128) > 0.3).float()
        d_codes = [_codes_from_bits(vae, draft_bits[k].to(dev).reshape(1, 1, h, w, -1))
                   for k, (_, h, w) in enumerate(vae_sched)]
    area = (_dilate(obj, 1) if draft_bits is not None else
            canvas.clone() if cfg.object_start > max(3, cfg.source_scales + 1) else _dilate(core, rim))
    retain = bool(retain_object) and not background_edit
    w_bg = 0.0 if background_edit else float(cfg.look_background)

    kv_t = tgt_text[0]
    lt = int(tgt_text[1][0])
    kv_n = model.cfg_uncond[:lt].to(device=dev, dtype=kv_t.dtype)
    enc = [tuple(t.float() for t in encode_text(model, kv)) for kv in (kv_t, kv_n, src_text[0])]
    cond = torch.cat([c for c, _ in enc])
    kvps = [k for _, k in enc]
    away = float(cfg.away)
    carrying = draft_bits is not None and retain and cfg.carry > 0 and images is not None
    if carrying:                                                 # fourth row D: source prompt, edited prefix
        away = 0.0
        cond, kvps = torch.cat([cond, cond[2:3]]), kvps + [kvps[2]]
    if away > 0:
        cond, kvps = torch.cat([cond, cond[2:3]]), kvps + [kvps[2]]
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    packed = pack_kv(kvps)
    words = [int(i) for i in object_words if 0 <= int(i) < lt]

    codes = [_codes_from_bits(vae, src_bits[k].to(dev).reshape(1, 1, h, w, -1))
             for k, (_, h, w) in enumerate(vae_sched)]
    ups = [_upsample_codes(c, vae_sched[-1], up_mode) for c in codes]
    src_total = torch.stack(ups).sum(0)

    base = src_total                                             # what non-object cells return to
    if plate_bits is not None:
        plate = torch.stack([_upsample_codes(_codes_from_bits(
            vae, plate_bits[k].to(dev).reshape(1, 1, h, w, -1)), vae_sched[-1], up_mode)
            for k, (_, h, w) in enumerate(vae_sched)]).sum(0)
        near = (_grid(_dilate(core, 4), fh, fw) > 0).to(plate).view(1, 1, 1, fh, fw)
        if draft_bits is not None:                               # the placed draft already is the full scene
            near = torch.ones_like(near)
        base = src_total + near * (plate - src_total)

    def decode(z):
        im = ((vae.decode(z.squeeze(-3)) + 1) / 2)[0].permute(1, 2, 0)
        return im.float().mul(255).clamp(0, 255)

    def carried_source(field, say):
        """The source object moved along the motion field: features to reach, and where to use them."""
        size = lambda z, a, b: F.interpolate(z, size=(a, b), mode='bilinear', align_corners=False)

        def warp(z, a, b):
            xy = (size(field[0].permute(2, 0, 1)[None], a, b) * 2 - 1).permute(0, 2, 3, 1).flip(-1)
            return F.grid_sample(z.float(), xy, mode='bilinear', padding_mode='border', align_corners=False)

        g = ((size(field[1].permute(2, 0, 1)[None], fh, fw) - 0.25) / 0.35).clamp(0, 1)
        inner = -F.max_pool2d(-_grid(mask, 128, 128)[None, None], 3, 1, 1)
        g = g * ((warp(inner, fh, fw) - 0.5) / 0.4).clamp(0, 1)   # only from inside the source object
        if say is not None:                                      # the edit itself stays as drawn
            on = _grid(obj, fh, fw)[None, None] > 0.5
            g = g * (1 - (say / say[on].median().clamp_min(1e-6) - cfg.keep_edit) / 0.5).clamp(0, 1)
        g, a = cfg.carry * g, size(cfg.carry * g, H, W)
        src_im, draft_im = (z[None].to(dev).float() for z in images)
        moved, q = warp(src_im, H, W), max(1, W // 64)
        soft = lambda z: F.avg_pool2d(z, 2 * q + 1, 1, q, count_include_pad=False)
        far = soft((soft(moved) - soft(draft_im)).abs().amax(1, keepdim=True)) * 127.5
        same = ((cfg.same_colour - far) / (0.3 * cfg.same_colour) + 1).clamp(0, 1)
        g, a = g * F.interpolate(same, size=(fh, fw), mode='area'), a * same
        got = vae.encode((a * moved + (1 - a) * draft_im).clamp(-1, 1), scale_schedule=vae_sched)[3]
        return sum(_upsample_codes(_codes_from_bits(vae, got[k].to(dev).reshape(1, 1, h, w, -1)), vae_sched[-1],
                                   up_mode) for k, (_, h, w) in enumerate(vae_sched)), g

    sharp = shade = None
    before = sum(a * b for _, a, b in sched[:cfg.object_end - 1])
    here = sched[cfg.object_end - 1][1] * sched[cfg.object_end - 1][2]
    match = dict(blocks=set(cfg.match_blocks),
                 turn=_turn(sched, 0.3, _chunks(model)[0][0].sa.head_dim, dev)[:, before:before + here])
    dim = _chunks(model)[0][0].sa.head_dim
    turns = [_turn(sched, w, dim, dev) for w in (cfg.look_position, cfg.look_position_late)]
    seen = None                                                  # running attention map
    m_turn = _turn(sched, min(cfg.match_position, 0.999), dim, dev) if carrying else None
    field = say = want = weight = None                           # matches, prompt disagreement, carried source
    info, maps = [], {}
    summed = summed_src = None
    _reset_kv_cache(model, True)
    x = cond.unsqueeze(1) + model.pos_start.expand(cond.shape[0], 1, -1)
    try:
        for si, (_, ph, pw) in enumerate(sched):
            scale = si + 1
            _, vh, vw = vae_sched[si]
            L = ph * pw
            rows = x.shape[0]
            finding = (draft_bits is None and not background_edit and bool(words) and scale > cfg.source_scales
                       and cfg.object_start <= scale <= cfg.object_end)
            look = None
            if rows > 2 and scale > cfg.source_scales and not background_edit:
                cells = lambda m, keep: torch.cat([keep(_grid(m, a, b)).reshape(-1)
                                                   for _, a, b in sched[:scale]]).nonzero()[:, 0]
                split = scale >= cfg.split_start
                on = float(cfg.look) if retain and scale >= cfg.look_start else 0.0
                bg = w_bg if split else 0.0
                look = _Look([
                    (on * _grid(obj if split else area, ph, pw).reshape(-1),
                     cells(mask, lambda g: g > 0.5)),
                    (bg * _grid(core * (1 - obj), ph, pw).reshape(-1),
                     cells(core, lambda g: g == 0))],
                    turns[split], sum(a * b for _, a, b in sched[:si]))
                look.blocks = set(cfg.look_blocks)
            start = sum(a * b for _, a, b in sched[:si])
            matching = match if scale == cfg.object_end and retain else None
            if carrying:
                matching = dict(blocks=set(cfg.match_blocks), turn=m_turn[:, start:start + L]) if (
                    scale in cfg.match_scales) else None
            x, att = _forward(model, x.float(), gss[:rows], sched, model.rope2d_freqs_grid, si,
                              packed, look, words if finding else None, kvps[0], cfg.attn_blocks,
                              matching)
            if carrying and matching is not None:
                fl, cf = match_flow(matching['sum'], ph, pw, (_grid(obj, ph, pw) > 0.4).float(),
                                    (_grid(mask, ph, pw) > 0.4).float())
                field = ((fl + 0.5) / torch.tensor([ph, pw], device=dev), cf[..., None])
                want = None

            if att is not None:
                now = _smooth_up(_rescale(att.reshape(ph, pw), _grid(canvas, ph, pw) > 0), 128, 128)
                seen = now if seen is None else 0.4 * seen + 0.6 * now
                found = find_object(seen, canvas, core, cfg.object_threshold, cfg.object_low)
                if bool(found.any()):
                    obj = found
                    drawn = (obj if plate_bits is not None and scale >= cfg.plate_start
                             else torch.maximum(core, obj))
                    area = _dilate(drawn, rim)
                maps[scale] = dict(attention=seen.cpu().numpy(), object=obj.cpu().numpy(),
                                   area=area.cpu().numpy())

            if carrying and scale in cfg.edit_scales:            # same picture, two prompts: where is the edit?
                two = model.get_logits(x, cond[:rows]).float()[[0, 3]].reshape(2, L, -1, 2).softmax(-1)[..., 1]
                d = F.interpolate((two[0] - two[1]).abs().mean(-1).view(1, 1, ph, pw), size=(fh, fw), mode='bilinear',
                                  align_corners=False)
                say, want = d if say is None else say + d, None

            r_vae = src_bits[si].to(dev).reshape(1, 1, vh, vw, -1)
            summed_src = ups[si] if summed_src is None else summed_src + ups[si]
            rec = dict(scale=scale, grid=[ph, pw])

            if draft_bits is not None and scale < cfg.refine_from:
                rec['job'] = 'draft'
                codes_edit = d_codes[si]
            elif scale <= cfg.source_scales:
                rec['job'] = 'scene'
                codes_edit = codes[si]
            else:
                lg = model.get_logits(x, cond[:rows]).float()
                nb = lg.shape[-1] // 2
                tau = max(float(cfg.tau), 1e-8)
                mix = cfg.cfg * lg[0:1] + (1 - cfg.cfg) * lg[1:2]
                if away > 0 and rows > 3:
                    mix = mix + away * (1 - si / (n - 1)) * (lg[0:1] - lg[3:4])
                mix = mix / tau
                r = _vae_bits_to_token_bits(r_vae, model).to(dev).float().reshape(L, nb)
                p1 = lambda row: lg[row].reshape(L, nb, 2).softmax(-1)[..., 1]
                gate = _source_fit_gate(
                    p1(0), p1(2), r, cfg.first_fit if cfg.first_fit > 0
                    and scale == cfg.source_scales + 1 else cfg.fit_scale) if rows > 2 else None
                if scale <= cfg.fit_end and gate is not None:
                    rec['job'] = 'shape'
                    # Object cells outside the mask hold only background bits: nothing to keep.
                    fresh = (_grid(obj * (1 - core), ph, pw) > 0.5).float().reshape(-1, 1)
                    g = torch.maximum(gate, fresh)
                    q = mix.reshape(L, nb, 2).softmax(-1)[..., 1]
                    anchor = torch.where(r > 0.5, cfg.source_rho, 1 - cfg.source_rho)
                    bits = anchor + g * (q - anchor)
                    if scale in cfg.sampled:
                        gen = torch.Generator().manual_seed(1000 * int(cfg.seed) + si)
                        bits = (torch.rand(bits.shape, generator=gen).to(dev) < bits).float()
                else:
                    rec['job'] = 'detail'
                    bits = _sample_bits(mix, ph, pw, nb, tau=1.0, top_k=int(cfg.top_k),
                                        top_p=float(cfg.top_p), seed=int(cfg.seed) + si).float()
                codes_new = _codes_from_bits(vae, _token_probs_to_vae_bits(
                    bits.reshape(L, nb), model, ph, pw))
                if carrying and scale >= cfg.carry_from and field is not None:
                    if want is None:
                        want, weight = carried_source(field, say)
                    gap = F.interpolate(want - summed, size=(1, vh, vw), mode=down_mode)   # bits that close it
                    carried = _codes_from_bits(vae, (gap.permute(0, 2, 3, 4, 1) > 0).float())
                    g = F.interpolate(weight, size=(vh, vw), mode='area').reshape(1, 1, 1, vh, vw)
                    codes_new = codes_new + g * (carried - codes_new)

                # Background: the bits that close the remaining gap to the source.
                rest = base if summed is None else base - summed
                rest = F.interpolate(rest, size=(1, vh, vw), mode=down_mode)
                back = _codes_from_bits(vae, (rest.permute(0, 2, 3, 4, 1) > 0).float())
                cell = (_grid(area, ph, pw) > 0).float()
                cell = F.interpolate(cell[None, None], size=(vh, vw), mode='nearest')
                cell = cell.reshape(1, 1, 1, vh, vw).to(back)
                codes_edit = cell * codes_new + (1 - cell) * back
                if scale <= cfg.inner_scales:                    # keep the body, free the surroundings
                    keep = F.interpolate((_grid(mask, ph, pw) > 0.5).float()[None, None],
                                         size=(vh, vw), mode='nearest').reshape(1, 1, 1, vh, vw)
                    codes_edit = keep * codes[si] + (1 - keep) * codes_edit
                rec['object'] = round(float(obj.mean()), 4)
                rec['area'] = round(float(area.mean()), 4)
                rec['outside_mask'] = round(float((obj * (1 - core)).mean()), 4)
            up = _upsample_codes(codes_edit, vae_sched[-1], up_mode)
            summed = up if summed is None else summed + up
            if retain and cfg.tone > 0 and scale in cfg.tone_scales:
                ob = (_grid(obj * area, fh, fw) > 0.5).to(summed).view(1, 1, 1, fh, fw)
                ms = (_grid(mask, fh, fw) > 0.5).to(summed).view(1, 1, 1, fh, fw)
                mean = lambda z, m: (z * m).sum((-1, -2), keepdim=True) / m.sum().clamp_min(1)
                summed = summed + cfg.tone * ob * (mean(summed_src, ms) - mean(summed, ob))
            if cutout is not None and plate_bits is not None and scale == cfg.object_end and seen is not None:
                back_image = decode(base) if back_image is None else back_image.to(dev).float()
                draft = decode(base + (_grid(area, fh, fw) > 0).to(summed) * (summed - base))
                sharp = cutout(draft.round().to(torch.uint8).cpu().numpy(), obj.cpu(), seen.cpu())
                if sharp is not None:
                    sharp = fill_gaps(sharp.to(dev), draft, back_image, obj)
                    obj = (_grid(sharp, 128, 128) > 0.3).float()
                    area = _dilate(obj, 1)
                    # keep shadows, drop light halos: only darkening is taken over to the background
                    lum = lambda z: F.avg_pool2d((z.mean(-1) * (1 - sharp))[None, None], 31, 1, 15,
                                                 count_include_pad=False)[0, 0]
                    shade = ((lum(draft) + 4) / (lum(back_image) + 4)).clamp(0.45, 1)
                    shade = torch.where(shade > 0.93, torch.ones_like(shade), shade)
                    # a shadow lies around the feet: nothing above the lower quarter of the object
                    ys = sharp.amax(1).nonzero()[:, 0].float()
                    top, bottom = float(ys.min()), float(ys.max())
                    row = torch.arange(H, device=dev).float()
                    foot = ((row - (bottom - 0.3 * (bottom - top))) / (0.1 * (bottom - top) + 1)).clamp(0, 1)
                    shade = 1 - (1 - shade) * foot[:, None]
                    shade = F.avg_pool2d(shade[None, None], 31, 1, 15, count_include_pad=False)[0, 0]
                rec['cutout'] = sharp is not None
            info.append(rec)
            if scale == n or (cfg.stop_scale and scale >= cfg.stop_scale):
                break
            tok = bits_to_tokens(model, summed, vae_sched[si + 1], up_mode)
            keep_s = (scale + 1 <= cfg.fit_end or retain or w_bg > 0)
            if rows > 2 and keep_s:
                tok_s = bits_to_tokens(model, summed_src, vae_sched[si + 1], up_mode)
                x = torch.cat([tok, tok, tok_s] + [tok] * (rows > 3))
            else:
                if rows > 2:
                    _drop_source_row(model)
                    packed = pack_kv(kvps[:2])
                x = torch.cat([tok, tok])
    finally:
        _reset_kv_cache(model, False)

    # Finish: the source everywhere outside the area, first in features, then in pixels.
    g_feat = (_grid(area, fh, fw) > 0).to(summed)
    out = base + g_feat.view(1, 1, 1, fh, fw) * (summed - base)

    recon = decode(src_total) if recon is None else recon.to(dev).float()
    if plate_bits is None:
        back_image = recon
    else:
        back_image = decode(base) if back_image is None else back_image.to(dev).float()
    edited = decode(out)
    h, w = edited.shape[:2]
    soft = _smooth_up(area, h, w)[..., None].to(edited)
    if background_edit:                                          # exact mask, never the object
        soft = F.interpolate(mask[None, None], size=(h, w), mode='nearest')[0, 0][..., None].to(edited)
    if draft_bits is not None:
        sharp = draft_mask.to(edited).float()
        shade = torch.ones_like(sharp)
    if sharp is not None:
        soft = F.max_pool2d(sharp[None, None], 7, 1, 3)
        soft = F.avg_pool2d(soft, 7, 1, 3, count_include_pad=False)[0, 0][..., None].to(edited)
        back_image = back_image * shade[..., None]
    edited = edited * soft + back_image * (1 - soft)
    to8 = lambda t: t.round().to(torch.uint8).cpu().numpy()
    extra = dict(field=field, weight=weight, say=say, sharp=sharp, shade=shade, draft=edited, match=match.get('sum'), back_f=back_image,
                 grid=sched[cfg.object_end - 1][1:])
    return dict(extra=extra, edited=to8(edited), recon=to8(recon), back=to8(back_image), cutout=sharp is not None, scales=info, maps=maps,
                area=(soft[..., 0].cpu().numpy() * 255).astype(np.uint8))


@torch.no_grad()
def prompt_fit(model, vae, sched, bits, texts, last=10):
    """How well does a picture fit each prompt, judged by the model itself? No drawing, one pass.

    The picture's own bits are fed in, scale by scale, and the model says how likely they are under each prompt.
    bits: tokens of the picture; texts: list of text features.
    Returns the mean log-probability per bit at each place, [prompts, 64, 64], averaged over scales 2..last."""
    dev, where = bits[0].device, 0
    enc = [tuple(t.float() for t in encode_text(model, t[0])) for t in texts]
    n, cond, kvps = len(enc), torch.cat([c for c, _ in enc]), [k for _, k in enc]
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    packed, up, total = pack_kv(kvps), vae.quantizer.z_interplote_up, 0
    _reset_kv_cache(model, True)
    x = cond.unsqueeze(1) + model.pos_start.expand(n, 1, -1)
    try:
        for si, (_, h, w) in enumerate(sched[:last]):
            x, _ = _forward(model, x.float(), gss, sched, model.rope2d_freqs_grid, si, packed, None)
            r = bits[si].to(dev).reshape(1, 1, h, w, -1)
            if si:
                lg = model.get_logits(x, cond).float().reshape(n, h * w, -1, 2).log_softmax(-1)
                t = _vae_bits_to_token_bits(r, model).to(dev).long().reshape(1, h * w, -1, 1).expand(n, -1, -1, 1)
                lp = lg.gather(-1, t)[..., 0].mean(-1).view(1, n, h, w)
                where = where + F.interpolate(lp, size=(64, 64), mode='bilinear', align_corners=False)[0]
            total = total + _upsample_codes(_codes_from_bits(vae, r), sched[-1], up)
            if si + 1 < min(last, len(sched)):
                x = bits_to_tokens(model, total, sched[si + 1], up).repeat(n, 1, 1)
    finally:
        _reset_kv_cache(model, False)
    return where / (min(last, len(sched)) - 1)
