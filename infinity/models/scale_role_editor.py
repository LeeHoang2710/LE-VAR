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
prefix). Target images are never an input. See docs/SCALE_ROLE_EDIT.md.
"""
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as sdpa

from infinity.models.basic import apply_rotary_emb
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
    grow: float = 0.15              # how far the object may leave the mask, share of image width
    object_start: int = 3           # first scale that looks for the object; above 3, the canvas is open before
    object_end: int = 8             # last one; the regions are frozen afterwards
    object_threshold: float = 0.45  # object-word attention that counts as object, 0..1
    margin: float = 0.02            # editable rim around mask + object, share of image width
    attn_blocks: Sequence[int] = tuple(range(3, 16))  # 0-based blocks for the object words
    # source look
    look: float = 1.0               # weight of source-object cells (retain_object only); 1 = equal
    look_start: int = 3             # first scale that reads the source object
    look_background: float = 1.0    # weight of source-background cells for uncovered cells
    split_start: int = 6            # before this scale the regions are too coarse to tell apart:
                                    # the whole area reads the object, nothing reads background
    # bits
    fit_end: int = 7                # last scale that may keep source bits
    source_rho: float = 0.80
    fit_scale: float = 0.05
    cfg: float = 4.0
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


def find_object(att: torch.Tensor, canvas: torch.Tensor, core: torch.Tensor, threshold: float):
    """Object region (128x128, 0/1) from a smoothed 0..1 attention map; parts must touch the mask."""
    return _touching((att > threshold).float() * canvas, core)


class _Look:
    """Which source cells each edited cell may read: [(weight per edited cell [L], source cells)].

    Source cells are positions in the cached prefix of all scales so far.
    """

    def __init__(self, banks):
        self.banks = [(w, b) for w, b in banks if float(w.max()) > 0 and b.numel()]


def _self_attention(sa, x, sched, rope_grid, si, look: Optional[_Look]):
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
    if sa.caching:
        if sa.cached_k is None:
            sa.cached_k, sa.cached_v = k, v
        else:
            k = sa.cached_k = torch.cat((sa.cached_k, k), dim=2)
            v = sa.cached_v = torch.cat((sa.cached_v, v), dim=2)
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
        out = torch.cat([
            sdpa(query=q[:2], key=torch.cat(ks, 2), value=torch.cat(vs, 2), scale=sa.scale,
                 attn_mask=torch.cat(bias, 1)[None, None], dropout_p=0),
            sdpa(query=q[2:], key=k[2:], value=v[2:], scale=sa.scale, attn_mask=None, dropout_p=0)])
    out = out.transpose(1, 2).reshape(B, L, C)
    return sa.proj_drop(sa.proj(out))


def _forward(model, x, gss, sched, rope_grid, si, packed, look, words=None, kvp_t=None, blocks=()):
    """One scale through all blocks. Returns features and the object-word attention [L] or None."""
    att, n_att, li = None, 0, 0
    for ci, chunk in enumerate(_chunks(model)):
        if ci == 0 or not model.add_lvl_embeding_only_first_block:
            x = model.add_lvl_embeding(x, si, sched, need_to_pad=0)
        for blk in chunk:
            with torch.autocast('cuda', enabled=False):
                g1, g2, s1, s2, b1, b2 = (blk.ada_gss + gss).float().unbind(2)
            h = _self_attention(blk.sa, blk.ln_wo_grad(x.float()) * s1.add(1) + b1,
                                sched, rope_grid, si, look)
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
                    background_edit: bool = False):
    """Edit one image. `object_words`: token positions of the edited object in the target prompt.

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
    canvas = _dilate(core, int(round(cfg.grow * 128)))
    rim = 0 if background_edit else int(round(cfg.margin * 128))
    obj = core.clone()                                           # until attention says otherwise
    # Until the first look, leave the object room to settle.
    area = canvas.clone() if cfg.object_start > max(3, cfg.source_scales + 1) else _dilate(core, rim)
    retain = bool(retain_object) and not background_edit
    w_bg = 0.0 if background_edit else float(cfg.look_background)

    kv_t = tgt_text[0]
    lt = int(tgt_text[1][0])
    kv_n = model.cfg_uncond[:lt].to(device=dev, dtype=kv_t.dtype)
    enc = [tuple(t.float() for t in encode_text(model, kv)) for kv in (kv_t, kv_n, src_text[0])]
    cond = torch.cat([c for c, _ in enc])
    kvps = [k for _, k in enc]
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    packed = pack_kv(kvps)
    words = [int(i) for i in object_words if 0 <= int(i) < lt]

    codes = [_codes_from_bits(vae, src_bits[k].to(dev).reshape(1, 1, h, w, -1))
             for k, (_, h, w) in enumerate(vae_sched)]
    ups = [_upsample_codes(c, vae_sched[-1], up_mode) for c in codes]
    src_total = torch.stack(ups).sum(0)

    seen = None                                                  # running attention map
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
            finding = (not background_edit and bool(words) and scale > cfg.source_scales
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
                     cells(core, lambda g: g == 0))])
            x, att = _forward(model, x.float(), gss[:rows], sched, model.rope2d_freqs_grid, si,
                              packed, look, words if finding else None, kvps[0], cfg.attn_blocks)

            if att is not None:
                now = _smooth_up(_rescale(att.reshape(ph, pw), _grid(canvas, ph, pw) > 0), 128, 128)
                seen = now if seen is None else 0.4 * seen + 0.6 * now
                found = find_object(seen, canvas, core, cfg.object_threshold)
                if bool(found.any()):
                    obj = found
                    area = _dilate(torch.maximum(core, obj), rim)
                maps[scale] = dict(attention=seen.cpu().numpy(), object=obj.cpu().numpy(),
                                   area=area.cpu().numpy())

            r_vae = src_bits[si].to(dev).reshape(1, 1, vh, vw, -1)
            summed_src = ups[si] if summed_src is None else summed_src + ups[si]
            rec = dict(scale=scale, grid=[ph, pw])

            if scale <= cfg.source_scales:
                rec['job'] = 'scene'
                codes_edit = codes[si]
            else:
                lg = model.get_logits(x, cond[:rows]).float()
                nb = lg.shape[-1] // 2
                tau = max(float(cfg.tau), 1e-8)
                mix = (cfg.cfg * lg[0:1] + (1 - cfg.cfg) * lg[1:2]) / tau
                r = _vae_bits_to_token_bits(r_vae, model).to(dev).float().reshape(L, nb)
                p1 = lambda row: lg[row].reshape(L, nb, 2).softmax(-1)[..., 1]
                gate = _source_fit_gate(p1(0), p1(2), r, cfg.fit_scale) if rows > 2 else None
                if scale <= cfg.fit_end and gate is not None:
                    rec['job'] = 'shape'
                    # Object cells outside the mask hold only background bits: nothing to keep.
                    fresh = (_grid(obj * (1 - core), ph, pw) > 0.5).float().reshape(-1, 1)
                    g = torch.maximum(gate, fresh)
                    q = mix.reshape(L, nb, 2).softmax(-1)[..., 1]
                    anchor = torch.where(r > 0.5, cfg.source_rho, 1 - cfg.source_rho)
                    bits = anchor + g * (q - anchor)
                else:
                    rec['job'] = 'detail'
                    bits = _sample_bits(mix, ph, pw, nb, tau=1.0, top_k=int(cfg.top_k),
                                        top_p=float(cfg.top_p), seed=int(cfg.seed) + si).float()
                codes_new = _codes_from_bits(vae, _token_probs_to_vae_bits(
                    bits.reshape(L, nb), model, ph, pw))

                # Background: the bits that close the remaining gap to the source.
                rest = src_total if summed is None else src_total - summed
                rest = F.interpolate(rest, size=(1, vh, vw), mode=down_mode)
                back = _codes_from_bits(vae, (rest.permute(0, 2, 3, 4, 1) > 0).float())
                cell = (_grid(area, ph, pw) > 0).float()
                cell = F.interpolate(cell[None, None], size=(vh, vw), mode='nearest')
                cell = cell.reshape(1, 1, 1, vh, vw).to(back)
                codes_edit = cell * codes_new + (1 - cell) * back
                rec['object'] = round(float(obj.mean()), 4)
                rec['area'] = round(float(area.mean()), 4)
                rec['outside_mask'] = round(float((obj * (1 - core)).mean()), 4)
            up = _upsample_codes(codes_edit, vae_sched[-1], up_mode)
            summed = up if summed is None else summed + up
            info.append(rec)
            if scale == n or (cfg.stop_scale and scale >= cfg.stop_scale):
                break
            tok = bits_to_tokens(model, summed, vae_sched[si + 1], up_mode)
            keep_s = (scale + 1 <= cfg.fit_end or retain or w_bg > 0)
            if rows > 2 and keep_s:
                tok_s = bits_to_tokens(model, summed_src, vae_sched[si + 1], up_mode)
                x = torch.cat([tok, tok, tok_s])
            else:
                if rows > 2:
                    _drop_source_row(model)
                    packed = pack_kv(kvps[:2])
                x = torch.cat([tok, tok])
    finally:
        _reset_kv_cache(model, False)

    # Finish: the source everywhere outside the area, first in features, then in pixels.
    g_feat = (_grid(area, fh, fw) > 0).to(summed)
    out = src_total + g_feat.view(1, 1, 1, fh, fw) * (summed - src_total)

    def decode(z):
        im = ((vae.decode(z.squeeze(-3)) + 1) / 2)[0].permute(1, 2, 0)
        return im.float().mul(255).clamp(0, 255)

    recon, edited = decode(src_total), decode(out)
    h, w = edited.shape[:2]
    soft = _smooth_up(area, h, w)[..., None].to(edited)
    if background_edit:                                          # exact mask, never the object
        soft = F.interpolate(mask[None, None], size=(h, w), mode='nearest')[0, 0][..., None].to(edited)
    edited = edited * soft + recon * (1 - soft)
    to8 = lambda t: t.round().to(torch.uint8).cpu().numpy()
    return dict(edited=to8(edited), recon=to8(recon), scales=info, maps=maps,
                area=(soft[..., 0].cpu().numpy() * 255).astype(np.uint8))
