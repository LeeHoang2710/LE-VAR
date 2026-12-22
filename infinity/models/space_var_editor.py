"""SPACE-VAR: Scale-Phase Anchor-Context Editing for Infinity (VAR).

Training-free editor with a fixed three-phase scale schedule (1-based scales):
  Phase 1 (scales 1..anchor_end): optional anchor prefix copied exactly from
      source; default anchor_end=0 (no source copy, edit starts at scale 1).
  Phase 2 (anchor_end+1..edit_end, default 1..7): contrast-gated mutual
      attention (CGMA, adapted from CPAM/MasaCtrl) + soft differential edit
      (SDE) using source-vs-target prompt probability contrast on the shared prefix.
  Phase 3 (edit_end+1..K, default 8..13): target-prompt CFG refinement with a
      position-wise residual gate retaining the source residual outside the mask.

All scales are written through a mask-gated residual field so background
outside the mask is preserved exactly (up to VAE decode boundary effects).
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as slow_attn

from infinity.models.basic import apply_rotary_emb
from infinity.models.mln_mask import (
    _block_forward, _chunks, _reset_kv_cache, _sample_bits,
    bits_to_tokens, encode_text, pack_kv,
)


@dataclass
class SpaceVarConfig:
    anchor_end: int = 0                 # 1-based inclusive last source-anchored scale (0 = edit from scale 1)
    edit_end: int = 7                   # 1-based inclusive last differential-edit scale
    eta_schedule: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    edit_mode: str = 'target'            # 'target' = target-prompt CFG probability inside mask; 'differential' = anchored Q_t - Q_s
    source_rho: float = 0.80            # source-bit anchor probability (0.5 = no source prior)
    conf_margin: float = 0.0            # disabled by default; >0 reverts bits with |Q-0.5| < margin to anchor
    coarse_mask_full: int = 2           # first N scales (1-based) use full edit gate (no coarse mask shrinkage)
    use_soft_edit: bool = True          # continuous expected-bit edit state
    use_cgma: bool = True               # contrast-gated mutual attention
    cgma_lambda: float = 0.25
    cgma_start_scale: int = 3           # 1-based first scale where CGMA is active (0/1 = scale 1)
    cgma_layer_start: int = 14          # 0-based inclusive block (late blocks only)
    cgma_layer_end: int = -1            # 0-based inclusive; -1 = all remaining blocks
    cgma_rows: str = 'e'                # 'e' (target row only) or 'eu' (target+null)
    use_retain_flag: bool = True        # use retain_object flag for CGMA inside mask
    retain_object: bool = True
    use_residual_gate: bool = True
    gate_dilate: int = 0                # pixels at mask resolution (0 = off)
    gate_blur: int = 0                  # odd box blur kernel (0 = off)
    probe_editability: bool = True
    cfg: float = 4.0
    tau: float = 0.5
    top_k: int = 900
    top_p: float = 0.97
    seed: int = 0


# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------
def _resample(vals: Sequence[float], n: int) -> List[float]:
    vals = [float(v) for v in vals] if vals else [1.0]
    if n <= 0:
        return []
    if len(vals) == n:
        return vals
    if len(vals) == 1:
        return vals * n
    # linear interpolation over the schedule index
    out = []
    for i in range(n):
        x = i * (len(vals) - 1) / max(n - 1, 1)
        lo = int(np.floor(x))
        hi = min(lo + 1, len(vals) - 1)
        t = x - lo
        out.append(vals[lo] * (1 - t) + vals[hi] * t)
    return out


def apply_confidence_margin(q: torch.Tensor, anchor: torch.Tensor,
                            margin: float) -> torch.Tensor:
    """Bits with ``|q - 0.5| < margin`` are uncertain and revert to the source anchor."""
    if margin and float(margin) > 0:
        uncertain = (q - 0.5).abs() < float(margin)
        q = torch.where(uncertain, anchor, q)
    return q


class MaskPyramid:
    """Soft mask resampled to each token grid and the final VAE latent grid."""

    def __init__(self, mask_hw: torch.Tensor, gate_dilate: int = 0, gate_blur: int = 0):
        m = mask_hw.detach().float()
        if m.ndim == 3:
            m = m.mean(0)
        m = m.clamp(0, 1)
        if gate_dilate and int(gate_dilate) > 0:
            k = int(gate_dilate) * 2 + 1
            m = F.max_pool2d(m[None, None], k, stride=1, padding=k // 2)[0, 0]
        if gate_blur and int(gate_blur) > 1:
            k = int(gate_blur)
            if k % 2 == 0:
                k += 1
            m = F.avg_pool2d(m[None, None], k, stride=1, padding=k // 2, count_include_pad=False)[0, 0]
        self.mask = m

    def at(self, h: int, w: int) -> torch.Tensor:
        if tuple(self.mask.shape) == (int(h), int(w)):
            return self.mask
        return F.adaptive_avg_pool2d(self.mask[None, None], (int(h), int(w)))[0, 0].clamp(0, 1)

    def final(self, vh: int, vw: int) -> torch.Tensor:
        return self.at(vh, vw)


def _vae_bits_to_token_bits(bits_vae: torch.Tensor, model) -> torch.Tensor:
    """[1,1,vh,vw,d] VAE-grid bit labels -> [L, d_tok] long token labels."""
    b = bits_vae[:, 0].float()                                  # [1, vh, vw, d]
    if model.apply_spatial_patchify:
        b = F.pixel_unshuffle(b.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return b.reshape(-1, b.shape[-1]).round().long()


def _token_probs_to_vae_bits(q_tok: torch.Tensor, model, pn_h: int, pn_w: int) -> torch.Tensor:
    """[L, d_tok] soft bit probabilities (0..1) -> [1,1,vh,vw,d] VAE-grid bit values."""
    x = q_tok.reshape(1, pn_h, pn_w, -1)
    if model.apply_spatial_patchify:
        x = F.pixel_shuffle(x.permute(0, 3, 1, 2).float(), 2).permute(0, 2, 3, 1)
    return x.unsqueeze(1)                                       # [1,1,vh,vw,d]


def _codes_from_bits(vae, bits_vae: torch.Tensor) -> torch.Tensor:
    return vae.quantizer.lfq.indices_to_codes(bits_vae, label_type='bit_label')


def _upsample_codes(codes: torch.Tensor, final_size, up_mode: str) -> torch.Tensor:
    fsize = tuple(int(x) for x in final_size)
    if tuple(codes.shape[-3:]) == fsize:
        return codes
    return F.interpolate(codes, size=fsize, mode=up_mode)


# -----------------------------------------------------------------------------
# attention / block forward
# -----------------------------------------------------------------------------
def _self_attention_mix(sa, x, scale_schedule, rope_grid, si, cgma=None):
    """Infinity self-attention with optional MasaCtrl/CPAM source-KV mixing.

    cgma: None or dict(gamma=[L] float, rows=[row indices], src_row=int)
    """
    if getattr(sa, 'using_flash', False):
        raise RuntimeError('SPACE-VAR expects non-flash self-attention layout')
    B, L, C = x.shape
    qkv = F.linear(
        input=x, weight=sa.mat_qkv.weight,
        bias=torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias)),
    ).view(B, L, 3, sa.num_heads, sa.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)          # [B,H,L,c]
    if sa.cos_attn:
        scale_mul = sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
        q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul).contiguous()
        k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
        v = v.contiguous()
    else:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    q, k = apply_rotary_emb(q, k, scale_schedule, rope_grid,
                            sa.pad_to_multiplier, sa.rope2d_normalized_by_hw, si)
    if sa.caching:
        if sa.cached_k is None:
            sa.cached_k, sa.cached_v = k, v
        else:
            k = sa.cached_k = torch.cat((sa.cached_k, k), dim=2)
            v = sa.cached_v = torch.cat((sa.cached_v, v), dim=2)
    oup = slow_attn(query=q, key=k, value=v, scale=sa.scale,
                    attn_mask=None, dropout_p=0)                # [B,H,L,c]
    if cgma is not None and cgma.get('gamma') is not None:
        gamma = cgma['gamma'].to(device=oup.device, dtype=oup.dtype).view(1, 1, L, 1)
        src_row = int(cgma['src_row'])
        k_src = k[src_row:src_row + 1]
        v_src = v[src_row:src_row + 1]
        for r in cgma['rows']:
            qr = q[r:r + 1]
            sr = slow_attn(query=qr, key=k_src, value=v_src, scale=sa.scale,
                           attn_mask=None, dropout_p=0)
            g = gamma.clamp(0, 1)
            oup[r:r + 1] = (1.0 - g) * oup[r:r + 1] + g * sr
    oup = oup.transpose(1, 2).reshape(B, L, C)
    return sa.proj_drop(sa.proj(oup))


def _block_forward_edit(blk, x, gss, scale_schedule, rope_grid, si,
                        packed_ca, cgma=None):
    with torch.autocast('cuda', enabled=False):
        g = (blk.ada_gss + gss).float()
        gamma1, gamma2, scale1, scale2, shift1, shift2 = g.unbind(2)
    x_sa = blk.ln_wo_grad(x.float()) * scale1.add(1) + shift1
    x_sa = _self_attention_mix(blk.sa, x_sa, scale_schedule, rope_grid, si, cgma)
    x = x + blk.drop_path(x_sa.float() * gamma1)
    xn = blk.ca_norm(x)
    ca_out = blk.ca(xn, packed_ca).float()
    x = x + ca_out.float() * (blk.ca_gamma if torch.is_tensor(blk.ca_gamma) else blk.ca_gamma)
    x_ffn = blk.ln_wo_grad(x.float()) * scale2.add(1) + shift2
    x = x + blk.drop_path(blk.ffn(x_ffn).float() * gamma2)
    return x


def _forward_scale_edit(model, stage, gss, scale_schedule, rope_grid, si,
                        packed_ca, cgma_block: Optional[Dict[int, dict]]):
    chunks = _chunks(model)
    layer_idx = 0
    for chunk_idx, chunk in enumerate(chunks):
        if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                or not model.add_lvl_embeding_only_first_block):
            stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
        for blk in chunk:
            cg = None if cgma_block is None else cgma_block.get(layer_idx)
            stage = _block_forward_edit(blk, stage, gss, scale_schedule, rope_grid,
                                        si, packed_ca, cg)
            layer_idx += 1
    return stage


def _forward_scale_plain(model, stage, gss, scale_schedule, rope_grid, si, packed_ca):
    chunks = _chunks(model)
    for chunk_idx, chunk in enumerate(chunks):
        if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                or not model.add_lvl_embeding_only_first_block):
            stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
        for blk in chunk:
            def ca_fn(b, xn):
                return b.ca(xn, packed_ca).float()
            stage = _block_forward(blk, stage, gss, scale_schedule, rope_grid, si, ca_fn)
    return stage


# -----------------------------------------------------------------------------
# editability probe (teacher-forced source prefix, source vs target prompt)
# -----------------------------------------------------------------------------
@torch.no_grad()
def probe_editability(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                      cond_tgt, kvp_tgt, cond_src, kvp_src,
                      masks: MaskPyramid, start_si: int, end_si: int):
    """Per-scale prompt-contrast editability maps on the teacher-forced source prefix.

    Returns dict si -> [h,w] float map in [0,1] (0 outside mask).
    """
    n = len(scale_schedule)
    end_si = min(int(end_si), n - 1)
    if start_si > end_si:
        return {}
    device = src_bits[0].device
    conn = torch.cat([cond_tgt.float(), cond_src.float()], dim=0)
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(conn.float()).float().contiguous()
    packed = pack_kv([kvp_tgt.float(), kvp_src.float()])
    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up
    final_size = vae_scale_schedule[-1]
    maps: Dict[int, torch.Tensor] = {}
    _reset_kv_cache(model, True)
    stage = conn.unsqueeze(1) + model.pos_start.expand(2, 1, -1)
    summed = None
    try:
        for si in range(end_si + 1):
            pn_h, pn_w = int(scale_schedule[si][1]), int(scale_schedule[si][2])
            stage = stage.float()
            stage = _forward_scale_plain(model, stage, gss, scale_schedule, rope_grid, si, packed)
            if start_si <= si <= end_si:
                logits = model.get_logits(stage, conn).float()        # [2,L,2*n_bits]
                L = int(logits.shape[1])
                n_bits = int(logits.shape[-1] // 2)
                p1 = logits.reshape(2, L, n_bits, 2).softmax(-1)[..., 1]
                diff = (p1[0] - p1[1]).abs().mean(-1).reshape(pn_h, pn_w)
                m_tok = masks.at(pn_h, pn_w).to(diff.device, diff.dtype)
                hi = (diff * (m_tok > 0).to(diff.dtype)).max() if (m_tok > 0).any() else diff.max()
                hi = float(hi.item()) if torch.is_tensor(hi) else float(hi)
                if hi > 1e-8:
                    e = (diff / hi).clamp(0, 1) * (m_tok > 0).to(diff.dtype)
                else:
                    e = torch.zeros_like(diff)
                maps[si] = e.detach()
            if si == end_si:
                break
            _, vh, vw = vae_scale_schedule[si]
            bits_vae = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            codes = _codes_from_bits(vae, bits_vae)
            up = _upsample_codes(codes, final_size, up_mode)
            summed = up if summed is None else summed + up
            if si != n - 1:
                tok = bits_to_tokens(model, summed, vae_scale_schedule[si + 1], up_mode)
                stage = torch.cat([tok, tok], dim=0)
    finally:
        _reset_kv_cache(model, False)
    return maps


# -----------------------------------------------------------------------------
# main editor
# -----------------------------------------------------------------------------
@torch.no_grad()
def space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                   src_text_cond, tgt_text_cond, mask_hw,
                   cfg: SpaceVarConfig, retain_object: Optional[bool] = None):
    """Run SPACE-VAR editing.

    Returns dict(edited=uint8 HxWx3, recon=uint8 HxWx3, scales=info list,
                 editability={si: np.ndarray}, masks={si: np.ndarray}).
    """
    device = src_bits[0].device
    n = len(scale_schedule)
    anchor_end = max(0, min(int(cfg.anchor_end), n))
    edit_end = max(anchor_end, min(int(cfg.edit_end), n))
    edit_si_start = anchor_end                 # si of 1-based scale anchor_end+1
    edit_si_end = edit_end                     # exclusive: si < edit_end are edit scales
    retain_flag = bool(cfg.retain_object if retain_object is None else retain_object)
    if not cfg.use_retain_flag:
        retain_flag = True

    masks = MaskPyramid(mask_hw.to(device), cfg.gate_dilate, cfg.gate_blur)
    final_size = vae_scale_schedule[-1]
    _, fh, fw = final_size
    up_mode = vae.quantizer.z_interplote_up
    rope_grid = model.rope2d_freqs_grid

    # ---- text rows: [target edit, null cfg, source-prompt on edit prefix, source-prompt on source prefix]
    lt = int(tgt_text_cond[1][0])
    kv_tgt_raw = tgt_text_cond[0]
    kv_null_raw = model.cfg_uncond[:lt].to(device=device, dtype=kv_tgt_raw.dtype)
    if src_text_cond is None:
        kv_src_raw = model.cfg_uncond[:lt].to(device=device, dtype=kv_tgt_raw.dtype)
    else:
        kv_src_raw = src_text_cond[0]
    cond_tgt, kvp_tgt = encode_text(model, kv_tgt_raw)
    cond_null, kvp_null = encode_text(model, kv_null_raw)
    cond_src, kvp_src = encode_text(model, kv_src_raw)
    cond_tgt, cond_null, cond_src = cond_tgt.float(), cond_null.float(), cond_src.float()
    kvp_tgt, kvp_null, kvp_src = kvp_tgt.float(), kvp_null.float(), kvp_src.float()
    cond_rows = torch.cat([cond_tgt, cond_null, cond_src, cond_src], dim=0)
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond_rows.float()).float().contiguous()
    packed_rows = pack_kv([kvp_tgt, kvp_null, kvp_src, kvp_src])

    # ---- editability probe (only needed for CGMA gate inside mask when retain flag true)
    editability: Dict[int, torch.Tensor] = {}
    need_probe = bool(cfg.use_cgma and cfg.probe_editability and retain_flag
                      and edit_si_start < edit_si_end)
    if need_probe:
        editability = probe_editability(
            model, vae, scale_schedule, vae_scale_schedule, src_bits,
            cond_tgt, kvp_tgt, cond_src, kvp_src, masks,
            edit_si_start, edit_si_end - 1)

    total_blocks = len([b for ch in _chunks(model) for b in ch])
    cgma_l0 = max(0, int(cfg.cgma_layer_start))
    cgma_l1 = total_blocks - 1 if int(cfg.cgma_layer_end) < 0 else min(total_blocks - 1, int(cfg.cgma_layer_end))
    cgma_layers = set(range(cgma_l0, cgma_l1 + 1)) if cgma_l1 >= cgma_l0 else set()
    cgma_rows = [0] if str(cfg.cgma_rows) == 'e' else [0, 1]
    eta_vals = _resample(cfg.eta_schedule, max(edit_si_end - edit_si_start, 1))

    # ---- phase loop
    _reset_kv_cache(model, True)
    stage = cond_rows.unsqueeze(1) + model.pos_start.expand(4, 1, -1)
    summed_edit = None
    summed_src = None
    scales_info: List[dict] = []
    editability_np: Dict[int, np.ndarray] = {}
    mask_np: Dict[int, np.ndarray] = {}

    try:
        for si, pn in enumerate(scale_schedule):
            pn_h, pn_w = int(pn[1]), int(pn[2])
            _, vh, vw = vae_scale_schedule[si]
            stage = stage.float()

            in_anchor = si < anchor_end
            in_edit = (edit_si_start <= si < edit_si_end)
            in_refine = si >= edit_si_end

            # current-scale mask and editability
            m_tok = masks.at(pn_h, pn_w).float()
            mask_np[si] = m_tok.detach().float().cpu().numpy()
            # Coarse grids (1x1, 2x2) cannot spatially separate edit/background:
            # using their area-averaged mask would shrink the edit force too much,
            # so the first `coarse_mask_full` scales use a full edit gate. The
            # residual gate still restores source outside the real mask later.
            coarse_full = si < int(cfg.coarse_mask_full)
            m_eff = torch.ones_like(m_tok) if coarse_full else m_tok
            if in_edit and need_probe and si in editability:
                e_tok = editability[si].to(device=device, dtype=torch.float32)
            elif in_edit and retain_flag and cfg.probe_editability:
                e_tok = m_eff.clone()          # fallback: mask-only gate
            else:
                e_tok = None
            if in_edit and e_tok is not None:
                editability_np[si] = e_tok.detach().float().cpu().numpy()

            # CGMA per-layer config for this scale
            cgma_block = None
            cgma_on_scale = (si + 1) >= int(cfg.cgma_start_scale)
            if cfg.use_cgma and in_edit and cgma_on_scale and cgma_layers and cfg.cgma_lambda > 0:
                if retain_flag and e_tok is not None:
                    gamma = float(cfg.cgma_lambda) * (1.0 - m_eff * e_tok)
                else:
                    gamma = float(cfg.cgma_lambda) * (1.0 - m_eff)
                gamma = gamma.clamp(0, 1).reshape(-1).to(device)
                cgma_block = {
                    li: dict(gamma=gamma, rows=cgma_rows, src_row=3)
                    for li in cgma_layers
                }
                if not need_probe and retain_flag and e_tok is not None:
                    # when probe disabled, use mask-only gamma inside
                    gamma = (float(cfg.cgma_lambda) * (1.0 - m_eff)).clamp(0, 1).reshape(-1).to(device)
                    cgma_block = {li: dict(gamma=gamma, rows=cgma_rows, src_row=3)
                                  for li in cgma_layers}

            stage = _forward_scale_edit(
                model, stage, gss, scale_schedule, rope_grid, si,
                packed_rows, cgma_block)

            # source residual for this scale (always exact source)
            bits_src_vae = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            codes_src = _codes_from_bits(vae, bits_src_vae)
            up_src = _upsample_codes(codes_src, final_size, up_mode)
            summed_src = up_src if summed_src is None else summed_src + up_src

            info = dict(si=si, scale=si + 1, grid=[pn_h, pn_w],
                        phase='anchor' if in_anchor else ('edit' if in_edit else 'refine'),
                        eta=0.0)
            if in_anchor:
                # copy source residual exactly
                c_out = up_src
                summed_edit = c_out if summed_edit is None else summed_edit + c_out
                info['edit_frac'] = 0.0
            elif in_edit:
                logits_rows = model.get_logits(stage, cond_rows).float()   # [4,L,2*n_bits]
                L = int(logits_rows.shape[1])
                n_bits = int(logits_rows.shape[-1] // 2)
                tau = max(float(cfg.tau), 1e-8)
                w_cfg = float(cfg.cfg)
                logits_cfg = w_cfg * (logits_rows[0:1] / tau) + (1.0 - w_cfg) * (logits_rows[1:2] / tau)
                qE = logits_rows[0].reshape(L, n_bits, 2).softmax(-1)[..., 1]
                qC = logits_rows[2].reshape(L, n_bits, 2).softmax(-1)[..., 1]
                q_cfg = logits_cfg.reshape(L, n_bits, 2).softmax(-1)[..., 1]
                D = qE - qC
                src_tok = _vae_bits_to_token_bits(bits_src_vae, model).to(D.device).float()
                if src_tok.numel() != D.numel():
                    raise RuntimeError('source/token bit layout mismatch')
                src_tok = src_tok.reshape(D.shape)
                rho = float(cfg.source_rho)
                A = torch.where(src_tok > 0.5,
                                torch.full_like(qE, rho),
                                torch.full_like(qE, 1.0 - rho))
                eta = float(eta_vals[max(0, min(len(eta_vals) - 1, si - edit_si_start))])
                m_flat = m_eff.to(D.device, D.dtype).reshape(-1, 1)
                if str(cfg.edit_mode) == 'target':
                    w_edit = (eta * m_flat).clamp(0.0, 1.0)
                    Q_edit = A + w_edit * (q_cfg - A)
                else:
                    Q_edit = (A + eta * m_flat * D).clamp(0.0, 1.0)
                Q_edit = apply_confidence_margin(Q_edit, A, cfg.conf_margin)
                if cfg.use_soft_edit:
                    q_vae_bits = _token_probs_to_vae_bits(Q_edit, model, pn_h, pn_w)
                    codes_edit = _codes_from_bits(vae, q_vae_bits)
                    edit_bits_vis = (Q_edit > 0.5).float()
                else:
                    if str(cfg.edit_mode) == 'target':
                        bits_tok = _sample_bits(
                            logits_cfg, pn_h, pn_w, n_bits, tau=1.0,
                            top_k=int(cfg.top_k), top_p=float(cfg.top_p),
                            seed=int(cfg.seed) + si)
                        bits_vae = _token_probs_to_vae_bits(bits_tok.float(), model, pn_h, pn_w)
                        codes_edit = _codes_from_bits(vae, bits_vae)
                        edit_bits_vis = bits_tok.float().reshape(Q_edit.shape)
                    else:
                        hard = (Q_edit > 0.5).float()
                        q_vae_bits = _token_probs_to_vae_bits(hard, model, pn_h, pn_w)
                        codes_edit = _codes_from_bits(vae, q_vae_bits)
                        edit_bits_vis = hard
                up_edit = _upsample_codes(codes_edit, final_size, up_mode)
                if cfg.use_residual_gate:
                    g5 = masks.final(fh, fw).to(up_edit.device, up_edit.dtype).view(1, 1, 1, fh, fw)
                    c_out = up_src + g5 * (up_edit - up_src)
                else:
                    c_out = up_edit
                summed_edit = c_out if summed_edit is None else summed_edit + c_out
                edit_tok_frac = (edit_bits_vis != src_tok).float().mean().item()
                info.update(eta=eta, edit_frac=float(edit_tok_frac),
                            contrast_mean=float(D.abs().mean().item()))
            else:
                # target-prompt CFG sampling at refinement scales
                logits_rows = model.get_logits(stage[:2], cond_rows[:2]).float()
                L = int(logits_rows.shape[1])
                n_bits = int(logits_rows.shape[-1] // 2)
                w = float(cfg.cfg)
                tau = max(float(cfg.tau), 1e-8)
                logits_e = logits_rows[0:1] / tau
                logits_u = logits_rows[1:2] / tau
                logits_cfg = w * logits_e + (1.0 - w) * logits_u
                bits_tok = _sample_bits(
                    logits_cfg, pn_h, pn_w, n_bits,
                    tau=1.0, top_k=int(cfg.top_k), top_p=float(cfg.top_p),
                    seed=int(cfg.seed) + si)
                bits_vae = _token_probs_to_vae_bits(bits_tok.float(), model, pn_h, pn_w)
                codes_edit = _codes_from_bits(vae, bits_vae)
                up_edit = _upsample_codes(codes_edit, final_size, up_mode)
                if cfg.use_residual_gate:
                    g5 = masks.final(fh, fw).to(up_edit.device, up_edit.dtype).view(1, 1, 1, fh, fw)
                    c_out = up_src + g5 * (up_edit - up_src)
                else:
                    c_out = up_edit
                summed_edit = c_out if summed_edit is None else summed_edit + c_out
                info['edit_frac'] = float(((bits_tok.float() > 0.5) !=
                                           _vae_bits_to_token_bits(bits_src_vae, model).float()
                                           .reshape(bits_tok.shape)).float().mean().item())
            scales_info.append(info)

            if si != n - 1:
                tok_edit = bits_to_tokens(model, summed_edit, vae_scale_schedule[si + 1], up_mode)
                if (si == edit_si_end - 1) and (edit_si_end < n) and stage.shape[0] == 4:
                    # CGMA and differential edit are finished: keep only target E and null U rows
                    for ch in _chunks(model):
                        for blk in ch:
                            sa = blk.sa
                            if getattr(sa, 'cached_k', None) is not None:
                                sa.cached_k = sa.cached_k[:2]
                                sa.cached_v = sa.cached_v[:2]
                    gss = gss[:2]
                    cond_rows = cond_rows[:2]
                    packed_rows = pack_kv([kvp_tgt, kvp_null])
                    stage = torch.cat([tok_edit, tok_edit], dim=0)
                elif gss.shape[0] == 2:
                    # already in refinement mode: keep only E and U rows at every later scale
                    stage = torch.cat([tok_edit, tok_edit], dim=0)
                else:
                    tok_src = bits_to_tokens(model, summed_src, vae_scale_schedule[si + 1], up_mode)
                    # rows E,U,C share the gated edit prefix; row S is teacher-forced source
                    stage = torch.cat([tok_edit, tok_edit, tok_edit, tok_src], dim=0)
    finally:
        _reset_kv_cache(model, False)

    assert summed_edit is not None
    # source reconstruction for reference
    recon_img = vae.decode(summed_src.squeeze(-3))
    recon = ((recon_img + 1) / 2)[0].permute(1, 2, 0).mul(255).clamp(0, 255)
    recon = recon.to(torch.uint8).cpu().numpy()
    img = vae.decode(summed_edit.squeeze(-3))
    img = ((img + 1) / 2)
    edited = img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return dict(edited=edited, recon=recon, scales=scales_info,
                editability=editability_np, masks=mask_np)
