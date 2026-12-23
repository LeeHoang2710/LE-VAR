"""
edit3, second pass: keep the new object, restore the background (docs/EDIT3_BASELINE.md, "Mask refinement").

Pass 1 (baseline_edit, retain off, loose blend region) gives the new object, its residuals at every scale and the
cross-attention maps of the object word. object_mask() turns the maps into the new object's mask T.
Pass 2 (fill_background) rebuilds the residual pyramid from three regions, on the finest VAE grid, at every scale:

    T            the residuals of pass 1                     (the new object, unchanged)
    outside M_0  the residuals of the source                 (real source background, wherever the source shows it)
    M_0 minus T  newly sampled under the NULL prompt         (vacated: the old object hid the background here)

The vacated queries read the source BACKGROUND K/V (source keys outside M_0). bg_kv:
    'none'  own K/V only (what the null prompt + the surrounding context give)
    'soft'  own K/V + source background K/V in one softmax
    'excl'  the same, but own keys on the new object are hidden, so the fill does not continue the object
    'hard'  source background K/V only (+ the own SOS key)
"""
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from infinity.models.cpam_editor import _bits_to_tokens, _box_max, _encode_text, _otsu, _pack
from infinity.models.edit3_baseline import BaselineConfig, ROW_S, _State, _block, _frac
from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_

BG_KV = ('none', 'soft', 'excl', 'hard')


def object_heat(ca_maps: List[torch.Tensor], hw: Tuple[int, int], scales: Tuple[int, int]) -> torch.Tensor:
    """Mean of the per-scale cross-attention maps (each min-max normalised) of scales [lo, hi] (0-based) at hw."""
    acc = 0.0
    for m in ca_maps[scales[0]:scales[1] + 1]:
        m = (m.float() - m.min()) / (m.max() - m.min()).clamp_min(1e-8)
        acc = acc + F.interpolate(m[None, None], size=hw, mode='bicubic', align_corners=False)[0, 0].clamp(0, 1)
    return acc / (scales[1] - scales[0] + 1)


def object_mask(heat: torch.Tensor, region: torch.Tensor, image: np.ndarray = None, grabcut: bool = True,
                dilate: float = 0.03) -> torch.Tensor:
    """New-object mask T [H, W] {0,1}: Otsu on the heat inside the region pass 1 could change, largest component,
    optionally snapped to the image edges of the pass-1 result (GrabCut seeded by the heat), then dilated."""
    import cv2
    H, W = heat.shape
    inside = region > 0
    thr = _otsu(heat[inside])
    m = ((heat > thr) & inside).cpu().numpy().astype(np.uint8)
    if grabcut and image is not None:
        h, reg = heat.cpu().numpy(), inside.cpu().numpy()
        s = 512 / max(H, W)                                    # GrabCut at 512 px
        size = (int(round(W * s)), int(round(H * s)))
        rs = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_NEAREST)
        hs, rg, ms = rs(h), rs(reg.astype(np.uint8)), rs(m)
        fg_v, bg_v = np.quantile(hs[ms > 0], 0.6), thr * 0.6
        seed = np.where(ms > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        seed[hs >= fg_v] = cv2.GC_FGD
        seed[(hs < bg_v) | (rg == 0)] = cv2.GC_BGD
        im = cv2.resize(image[..., ::-1].copy(), size, interpolation=cv2.INTER_AREA)
        cv2.setRNGSeed(0)
        cv2.grabCut(im, seed, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        g = np.isin(seed, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.resize(g, (W, H), interpolation=cv2.INTER_NEAREST)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        m = (lab == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    holes, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = cv2.drawContours(np.zeros_like(m), holes, -1, 1, cv2.FILLED)
    t = torch.from_numpy(m).to(heat.device).float()
    k = int(dilate * float(t.sum()) ** 0.5) | 1
    return _box_max(t, k).view(H, W) if k > 1 else t


def grow_mask(t: torch.Tensor, heat: torch.Tensor, region: torch.Tensor, m0: torch.Tensor, image: np.ndarray,
              background: np.ndarray, near: float = 0.5, close: float = 0.3, diff: float = 18.0) -> torch.Tensor:
    """Add to T the object parts the cross-attention misses (flat faces of a box, a mane): only what equals the
    restored background, or is far from T, is surely background; GrabCut decides the rest, then the mask is closed
    over changed pixels and its holes are filled. near / close: distances as a fraction of sqrt(area(T));
    diff: 0-255 difference (blurred, max over RGB) from which a pixel counts as changed."""
    import cv2
    H, W = t.shape
    side, tn, reg = float(t.sum()) ** 0.5, t.cpu().numpy() > 0, region.cpu().numpy() > 0
    if side < 1:
        return t
    d = cv2.GaussianBlur(np.abs(image.astype(np.float32) - background.astype(np.float32)).max(-1), (0, 0), 4)
    changed = d > diff
    around = _box_max(t, int(near * side) | 1).cpu().numpy() > 0
    h = heat.cpu().numpy()
    seed = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    seed[changed & (m0.cpu().numpy() > 0)] = cv2.GC_PR_FGD
    seed[tn] = cv2.GC_PR_FGD
    seed[tn & (h > np.quantile(h[tn], 0.6))] = cv2.GC_FGD
    seed[~reg | (~changed & ~tn) | ~around] = cv2.GC_BGD
    s = 512 / max(H, W)
    size = (int(round(W * s)), int(round(H * s)))
    rs = lambda a: cv2.resize(a.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    sd = rs(seed)
    cv2.setRNGSeed(0)
    cv2.grabCut(cv2.resize(image[..., ::-1].copy(), size, interpolation=cv2.INTER_AREA), sd, None,
                np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    g = np.isin(sd, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) | rs(tn)
    k = int(close * side * s) | 1
    c = cv2.copyMakeBorder(g, k, k, k, k, cv2.BORDER_CONSTANT)
    c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k]
    g = g | (c & rs(changed & reg))
    _, lab, stats, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
    g = (lab == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    outer, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    g = cv2.drawContours(np.zeros_like(g), outer, -1, 1, cv2.FILLED)
    return torch.from_numpy(cv2.resize(g, (W, H), interpolation=cv2.INTER_NEAREST)).to(t.device).float()


def smooth_fill(img: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """[1, 3, H, W] image with the hole ([H, W] {0,1}) filled by a push-pull pyramid from the pixels around it:
    the low frequencies of the background, no texture. Pixels outside the hole are unchanged."""
    x, w = img.float(), (1 - hole.float())[None, None]
    levels = [(x * w, w)]
    while min(levels[-1][1].shape[-2:]) > 1:
        a, b = levels[-1]
        levels.append((F.avg_pool2d(a, 2, ceil_mode=True), F.avg_pool2d(b, 2, ceil_mode=True)))
    a, b = levels[-1]
    out = a / b.clamp_min(1e-6)
    for a, b in reversed(levels[:-1]):
        up = F.interpolate(out, size=a.shape[-2:], mode='bilinear', align_corners=False)
        c = b.clamp(0, 1)
        out = c * (a / b.clamp_min(1e-6)) + (1 - c) * up
    return out.to(img.dtype)


@torch.no_grad()
def shift_fill(img: torch.Tensor, m0: torch.Tensor, vac: torch.Tensor, step: int = 8, ring: int = 3,
               dy_cost: float = 0.3, cover_cost: float = 0.15, min_cover: float = 0.08,
               max_patches: int = 12) -> torch.Tensor:
    """[1, 3, H, W] image with the old object (m0) removed, with real texture in the vacated part.
    Every connected part of vac is filled with translated copies of the image's own background, never reading m0.
    Greedy: take the offset whose surroundings match best (1/step grid; vertical offsets and low coverage are
    penalised), paste what it covers, repeat on the rest (one copy when the background is wide enough). The mismatch
    at the border is spread smoothly over the copy (membrane blending). What no copy reaches, and the rest of m0,
    keeps smooth_fill."""
    import cv2
    H, W = m0.shape
    h, w = H // step, W // step
    pool = lambda m: F.adaptive_max_pool2d(m.float()[None, None], (h, w))[0, 0] > 0
    src, src_bad = img.float(), pool(m0)
    small_src = F.interpolate(src, size=(h, w), mode='area')[0]                                   # [3, h, w]
    out, hole = src.clone(), m0 > 0                                                               # hole: not yet known
    n, lab = cv2.connectedComponents((vac > 0).cpu().numpy().astype(np.uint8), connectivity=8)
    dy, dx = torch.meshgrid(torch.arange(-h + 1, h, device=img.device), torch.arange(-w + 1, w, device=img.device),
                            indexing='ij')
    offs = torch.stack((dy.flatten(), dx.flatten()), -1)

    def usable(y, x):                                                                             # source cell is background
        ok = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        y, x = y.clamp(0, h - 1), x.clamp(0, w - 1)
        return ok & ~src_bad[y, x], y, x

    for c in range(1, n):
        part = torch.from_numpy(lab == c).to(img.device)
        for _ in range(max_patches):
            part = part & hole
            if float(part.sum()) < 4 * step * step:
                break
            p, hole_s = pool(part), pool(hole)
            rg = (_box_max(p, 2 * ring + 1) > 0) & ~hole_s                                         # known border
            if int(rg.sum()) < 4:
                break
            small = F.interpolate(out, size=(h, w), mode='area')[0]
            (py, px), (ry, rx) = torch.where(p), torch.where(rg)
            best, best_off = float('inf'), None
            for o in offs.split(2048):
                cover = usable(py[None] + o[:, :1], px[None] + o[:, 1:])[0].float().mean(1)
                keep = cover >= min_cover
                o, cover = o[keep], cover[keep]
                if len(o) == 0:
                    continue
                val, ty, tx = usable(ry[None] + o[:, :1], rx[None] + o[:, 1:])
                d = (small_src[:, ty, tx] - small[:, ry, rx][:, None]).abs().mean(0)              # [offsets, border]
                cost = ((d * val).sum(1) / val.sum(1).clamp_min(1) + dy_cost * o[:, 0].abs() / h
                        + cover_cost * (1 - cover))
                cost = cost.masked_fill(val.float().mean(1) < 0.15, float('inf'))
                i = int(cost.argmin())
                if float(cost[i]) < best:
                    best, best_off = float(cost[i]), o[i]
            if best_off is None:
                break
            sy, sx = int(best_off[0]) * step, int(best_off[1]) * step
            yy, xx = torch.arange(H, device=img.device) + sy, torch.arange(W, device=img.device) + sx
            inb = ((yy >= 0) & (yy < H))[:, None] & ((xx >= 0) & (xx < W))[None]
            yy, xx = yy.clamp(0, H - 1), xx.clamp(0, W - 1)
            moved, good = src[:, :, yy][:, :, :, xx], inb & (m0[yy][:, xx] <= 0)
            use = part & good
            if not bool(use.any()):
                break
            near = (_box_max(use.float(), 2 * ring * step + 1) > 0) & ~hole & good
            if bool(near.any()):
                moved = moved + smooth_fill((out - moved) * near, 1 - near.float())
            out = torch.where(use[None, None], moved, out)
            hole = hole & ~use
    return smooth_fill(out, hole.float()).clamp(-1, 1).to(img.dtype)


@torch.no_grad()
def fill_background(model, vae, scale_schedule, src_bits, codes_obj: List[torch.Tensor], t_hw: torch.Tensor,
                    m0_hw: torch.Tensor, cfg: BaselineConfig, bg_kv: str = 'excl', bg_cfg: float = 1.0,
                    fill_start: int = 0, null_len: int = 8, out_bits: List[torch.Tensor] = None) -> dict:
    """
    :param src_bits: bits of the source, best with the old object already smoothed out (smooth_fill, then encode):
        then no source key at any scale contains the old object
    :param out_bits: bits of the untouched source, used outside M_0 (None = src_bits). Re-encoding the filled image
        shifts the background colour, so only the vacated area may come from it
    :param fill_start: vacated tokens take the residuals of src_bits at scales < fill_start (0-based) and are
        sampled from fill_start on
    :param codes_obj: residuals of pass 1 per scale, on the finest grid (baseline_edit()['codes'])
    :param t_hw / m0_hw: [H, W] {0,1} new object T / where the source object was
    :param bg_cfg: guidance of the vacated tokens: row E (reads source background) against row U (does not); 1 = off
    """
    assert bg_kv in BG_KV, bg_kv
    device, n = t_hw.device, len(scale_schedule)
    up_mode = vae.quantizer.z_interplote_up
    vae_ss = [(t, 2 * h, 2 * w) for t, h, w in scale_schedule] if model.apply_spatial_patchify else list(scale_schedule)
    _, fh, fw = vae_ss[-1]
    w_t = _frac(t_hw, fh, fw).view(1, 1, 1, fh, fw)
    w_v = (1 - w_t) * _frac(m0_hw, fh, fw).view(1, 1, 1, fh, fw)
    w_s = 1 - w_t - w_v
    vac_hw = ((m0_hw > 0) & (t_hw <= 0)).float()

    cond, kvp = _encode_text(model, model.cfg_uncond[:null_len].to(device))
    cond = cond.float().expand(3, -1)                          # rows: E (reads source background), U, S: all null
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()
    st = _State(BaselineConfig(retain_rows='e', log_src_mass=cfg.log_src_mass), scale_schedule, model.rope2d_freqs_grid, gss, _pack([kvp] * 3))
    rng = None
    if cfg.seed is not None:
        model.rng.manual_seed(cfg.seed)
        rng = model.rng
    tau = cfg.tau if isinstance(cfg.tau, (list, tuple)) and len(cfg.tau) == n else \
        [float(cfg.tau[0] if isinstance(cfg.tau, (list, tuple)) else cfg.tau)] * n
    chunks = [list(c.module) for c in model.block_chunks] if model.num_block_chunks > 1 else [list(model.blocks)]

    last = cond.unsqueeze(1) + model.pos_start.expand(3, 1, -1)
    summed_e = summed_s = 0.0
    k_bg, k_own, src_mass = [], [], []
    for b in model.unregistered_blocks:
        b.sa.kv_caching(True)
    try:
        for si, (_, h, w) in enumerate(scale_schedule):
            st.si = si
            st.q_idx = (_frac(vac_hw, h, w).flatten() > 0).nonzero(as_tuple=True)[0]
            k_bg.append(_frac(m0_hw, h, w).flatten() <= 0)     # source background only
            k_own.append(_frac(t_hw, h, w).flatten() < 0.5)    # own keys that are not the new object
            st.retain_scale = bg_kv != 'none'
            st.key_mask = torch.cat(k_bg)
            st.key_mask[0] = True                              # SOS
            st.own_mask = None
            if bg_kv in ('excl', 'hard'):
                st.own_mask = torch.cat(k_own)
                if bg_kv == 'hard':
                    st.own_mask[:] = False
                st.own_mask[0] = True
            st.mass_sum, st.mass_cnt = 0.0, 0
            layer_idx = 0
            for ci, chunk in enumerate(chunks):
                if ci == 0 or not model.add_lvl_embeding_only_first_block:
                    last = model.add_lvl_embeding(last, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    last = _block(blk, last, st, layer_idx)
                    layer_idx += 1
            src_mass.append(st.mass_sum / st.mass_cnt if st.mass_cnt else float('nan'))
            logits = model.get_logits(last[:2], cond[:2]).float().mul(1 / tau[si])
            logits = bg_cfg * logits[:1] + (1 - bg_cfg) * logits[1:2]
            idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits.reshape(1, -1, 2), rng=rng, top_k=cfg.top_k, top_p=cfg.top_p, num_samples=1)[:, :, 0]
            idx = idx.reshape(1, h, w, -1)
            if model.apply_spatial_patchify:
                idx = F.pixel_shuffle(idx.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
            bits_v = idx.unsqueeze(1)
            bits_s = src_bits[si].to(device).reshape(bits_v.shape).to(bits_v.dtype)
            codes_v = vae.quantizer.lfq.indices_to_codes(bits_v, label_type='bit_label')
            codes_s = vae.quantizer.lfq.indices_to_codes(bits_s, label_type='bit_label')
            bits_o = bits_s if out_bits is None else out_bits[si].to(device).reshape(bits_v.shape).to(bits_v.dtype)
            codes_o = vae.quantizer.lfq.indices_to_codes(bits_o, label_type='bit_label')
            if si != n - 1:
                codes_v = F.interpolate(codes_v, size=vae_ss[-1], mode=up_mode)
                codes_s = F.interpolate(codes_s, size=vae_ss[-1], mode=up_mode)
                codes_o = F.interpolate(codes_o, size=vae_ss[-1], mode=up_mode)
            if si < fill_start:
                codes_v = codes_s
            dt = codes_v.dtype
            summed_e = summed_e + w_t.to(dt) * codes_obj[si].to(dt) + w_v.to(dt) * codes_v + w_s.to(dt) * codes_o
            summed_s = summed_s + codes_s
            if si != n - 1:
                tok_e = _bits_to_tokens(model, summed_e, vae_ss[si + 1], up_mode)
                tok_s = _bits_to_tokens(model, summed_s, vae_ss[si + 1], up_mode)
                last = torch.cat((tok_e, tok_e, tok_s), dim=0)
    finally:
        for b in model.unregistered_blocks:
            b.sa.kv_caching(False)
    img = (vae.decode(summed_e.squeeze(-3)) + 1) / 2
    return dict(edited=img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy(),
                src_mass=src_mass)
