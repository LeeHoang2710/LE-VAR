"""SPACE-VAR — simple unified version for PIE-Bench (Infinity, VAR).

One pipeline for all 700 cases; no retain_object branch.

  Scales 1-7 (edit), gate_mode='shift' (new default):
      s_k(i,b) = |Q_target_cfg(i,b) - r_src(i,b)|   # target-CFG flip demand
      w_k(i,b) = clip(M_eff(i) * s_k(i,b), 0, 1)
      Q_edit   = A + w_k * (Q_target_cfg - A)
      A = 0.8/0.2 source anchor. No contrast e=|Q_t-Q_s| and no source-on-edit
      row C are needed; edit rows are E(target), U(null), S(source prefix).
  Scales 1-7 (edit), gate_mode='contrast' (previous best-result version):
      e = |Q_t-Q_s|; gate = min(1, e/contrast_gate);
      w = clip(M_eff * edit_strength * gate, 0, 1); edit rows E,U,C,S.
  Scales 8-13 (refine): target-prompt CFG sampling.
  All scales:           residual gate writes source residual outside the edit mask.

CPAM/MasaCtrl attention (CGMA, unchanged simple version):
  A teacher-forced source row S supplies source K/V. On edit scales, target-row E
  self-attention is mixed with source attention using one mask-only gate:
      out_E = (1-Gamma)*Attn(q_E; K_E, V_E) + Gamma*Attn(q_E; K_S, V_S)
      Gamma  = lambda * (1 - M_eff)          # outside mask = lambda, inside = 0
  Scales 1-2 have M_eff=1, so Gamma=0 there. Same rule for all cases
  (no retain_object branch), no probe, no demand map, no layer schedule.
  The demand-gated CGMA and self-expanding mask are intentionally NOT enabled.

Definitions:
  * Q_target_cfg: target-prompt CFG bit probability (class 1), given the current prefix.
  * Q_target_raw / Q_source_raw: raw target/source prompt bit probabilities on the
    same edited prefix (used only by gate_mode='contrast').
  * s = |Q_target_cfg - r_src|: per-bit target-CFG flip demand (gate_mode='shift').
  * A: source-bit anchor probability (0.8 if source bit 1, 0.2 if 0).
  * M: mask gate. Scales 1-2 (1x1, 2x2) use M=1 because a coarse token cannot
    spatially separate object/background; scales 3-7 use the area-pooled mask.
  * Continuous soft edit is used by default: 2*Q_edit-1 -> BSQ continuous code.
    With use_soft_edit=False: hard decision Q_edit > 0.5.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as slow_attn

from infinity.models.basic import apply_rotary_emb
from infinity.models.mln_mask import (
    _chunks, _reset_kv_cache, _sample_bits,
    bits_to_tokens, encode_text, pack_kv,
)


@dataclass
class SpaceVarConfig:
    edit_end: int = 7                   # 1-based last edit scale; scales edit_end+1..K refine
    source_rho: float = 0.80            # source-bit anchor probability
    gate_mode: str = 'shift'            # 'shift', 'contrast' (previous best) or 'fit'
    full_cells: bool = False            # edit weight 1 for every cell the mask touches
    edit_strength: float = 0.5          # contrast mode only: blend strength
    contrast_gate: float = 0.05         # contrast/fit modes: gate scale
    use_soft_edit: bool = True          # continuous expected-bit edit state
    use_residual_gate: bool = True
    closed_loop: bool = False           # re-encode cells outside the mask toward the source
    source_scales: int = 0              # closed loop only: copy this many first scales
    pixel_gate: bool = False            # keep the decoded source at every pixel outside the mask
    stop_scale: int = 0                 # quick trials: decode after this 1-based scale (0 = all)
    use_dynamic_mask: bool = True       # expand target support outside source mask
    dyn_start: int = 3                  # 1-based first scale where dynamic support applies
    dyn_tau: float = 0.50               # token demand threshold for demand expansion
    dyn_dilate: int = 16                # pixels at mask resolution: target growth halo
    gate_dilate: int = 0                # pixels at mask resolution (0 = off)
    gate_blur: int = 0                  # odd box blur kernel (0 = off)
    use_cgma: bool = True               # CPAM/MasaCtrl source-attention mixing
    cgma_lambda: float = 0.25           # source-attention strength outside mask
    cfg: float = 4.0
    tau: float = 0.5
    top_k: int = 900
    top_p: float = 0.97
    seed: int = 0


class MaskPyramid:
    """Soft edit mask resampled to each token grid and final VAE grid."""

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
            m = F.avg_pool2d(m[None, None], k, stride=1, padding=k // 2,
                             count_include_pad=False)[0, 0]
        self.mask = m

    def at(self, h: int, w: int) -> torch.Tensor:
        if tuple(self.mask.shape) == (int(h), int(w)):
            return self.mask
        return F.adaptive_avg_pool2d(self.mask[None, None], (int(h), int(w)))[0, 0].clamp(0, 1)

    def final(self, vh: int, vw: int) -> torch.Tensor:
        return self.at(vh, vw)


def _source_fit_gate(q_t, q_ref, src_tok, scale: float):
    """How much worse the source bit fits the edit than it fitted the original image.

    q_t: P(bit=1 | target prompt, edited prefix); q_ref: P(bit=1 | source prompt, source prefix).
    Returns 0 where the source bit still fits (keep it) and 1 where it no longer does.
    """
    fit_ref = torch.where(src_tok > 0.5, q_ref, 1.0 - q_ref)
    fit_t = torch.where(src_tok > 0.5, q_t, 1.0 - q_t)
    drop = (fit_ref - fit_t).clamp_min(0.0)
    return (drop / float(scale)).clamp(0.0, 1.0) if float(scale) > 0 else (drop > 0).to(drop)


def _keep_outside(edited, recon, mask):
    """Both decoded from the VAE; the 1-px blend stays inside the given mask."""
    m = mask.detach().float()
    if tuple(m.shape) != tuple(edited.shape[:2]):
        m = F.interpolate(m[None, None], size=edited.shape[:2], mode='nearest')[0, 0]
    m = (m > 0.5).float()
    k = (m * F.avg_pool2d(m[None, None], 3, 1, 1, count_include_pad=False)[0, 0]).cpu().numpy()[..., None]
    return np.round(edited * k + recon * (1.0 - k)).astype(np.uint8)


def _token_target_support(u, tau: float):
    """Demand map in [0,1]; exactly 0 below tau so background stays exact source."""
    tau = float(tau)
    denom = max(1.0 - tau, 1e-6)
    return ((u - tau) / denom).clamp(0.0, 1.0)


def _expand_support(mask, support):
    """Union-like soft expansion: original mask is kept; support opens outside it."""
    return (mask + (1.0 - mask) * support).clamp(0.0, 1.0)


def _support_to_grid(support, h: int, w: int):
    """Upsample token demand map [h0,w0] or [N,h0,w0] to final VAE grid."""
    if support.dim() == 2:
        return F.interpolate(support[None, None].float(), size=(h, w),
                             mode='bilinear', align_corners=False)[0, 0]
    return F.interpolate(support[:, None].float(), size=(h, w),
                         mode='bilinear', align_corners=False)[:, 0]


def _vae_bits_to_token_bits(bits_vae: torch.Tensor, model) -> torch.Tensor:
    """[1,1,vh,vw,d] VAE-grid bit labels -> [L, d_tok] token labels."""
    b = bits_vae[:, 0].float()
    if model.apply_spatial_patchify:
        b = F.pixel_unshuffle(b.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return b.reshape(-1, b.shape[-1]).round().long()


def _vae_bits_to_token_bits_batched(bits_vae: torch.Tensor, model) -> torch.Tensor:
    """[N,1,vh,vw,d] VAE-grid bit labels -> [N, L, d_tok] token labels."""
    b = bits_vae[:, 0].float()
    if model.apply_spatial_patchify:
        b = F.pixel_unshuffle(b.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return b.reshape(b.shape[0], -1, b.shape[-1]).round().long()


def _token_probs_to_vae_bits(q_tok: torch.Tensor, model, pn_h: int, pn_w: int) -> torch.Tensor:
    """[L, d_tok] or [N, L, d_tok] soft bit probabilities -> VAE-grid values."""
    if q_tok.dim() == 2:
        q_tok = q_tok.unsqueeze(0)
    n = int(q_tok.shape[0])
    x = q_tok.reshape(n, pn_h, pn_w, -1)
    if model.apply_spatial_patchify:
        x = F.pixel_shuffle(x.permute(0, 3, 1, 2).float(), 2).permute(0, 2, 3, 1)
    return x.unsqueeze(1)


def _codes_from_bits(vae, bits_vae: torch.Tensor) -> torch.Tensor:
    return vae.quantizer.lfq.indices_to_codes(bits_vae, label_type='bit_label')


def _upsample_codes(codes: torch.Tensor, final_size, up_mode: str) -> torch.Tensor:
    fsize = tuple(int(x) for x in final_size)
    if tuple(codes.shape[-3:]) == fsize:
        return codes
    return F.interpolate(codes, size=fsize, mode=up_mode)


def _self_attention_mix(sa, x, scale_schedule, rope_grid, si, cgma=None):
    """Infinity self-attention with optional CPAM/MasaCtrl source-KV mixing."""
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
        rows = [int(r) for r in cgma.get('rows', [0])]
        if 'src_rows' in cgma:
            src_rows = [int(r) for r in cgma['src_rows']]
        else:
            src_rows = [int(cgma['src_row'])] * len(rows)
        g = cgma['gamma'].to(device=oup.device, dtype=oup.dtype).clamp(0, 1).reshape(-1, L)
        if g.shape[0] == 1 and len(rows) > 1:
            g = g.expand(len(rows), L)
        if g.shape[0] != len(rows) or len(src_rows) != len(rows):
            raise RuntimeError('CGMA gamma/src_rows batch mismatch')
        for j, r in enumerate(rows):
            sr_idx = src_rows[j]
            k_src = k[sr_idx:sr_idx + 1]
            v_src = v[sr_idx:sr_idx + 1]
            sr = slow_attn(query=q[r:r + 1], key=k_src, value=v_src, scale=sa.scale,
                           attn_mask=None, dropout_p=0)
            gj = g[j:j + 1].view(1, 1, L, 1)
            oup[r:r + 1] = (1.0 - gj) * oup[r:r + 1] + gj * sr
    oup = oup.transpose(1, 2).reshape(B, L, C)
    return sa.proj_drop(sa.proj(oup))


def _block_forward_edit(blk, x, gss, scale_schedule, rope_grid, si, packed_ca, cgma=None):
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


def _forward_scale_edit(model, stage, gss, scale_schedule, rope_grid, si, packed_ca,
                        cgma_block=None):
    chunks = _chunks(model)
    layer_idx = 0
    for chunk_idx, chunk in enumerate(chunks):
        if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                or not model.add_lvl_embeding_only_first_block):
            stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
        for blk in chunk:
            cg = None if cgma_block is None else cgma_block.get(layer_idx)
            stage = _block_forward_edit(blk, stage, gss, scale_schedule, rope_grid, si,
                                        packed_ca, cg)
            layer_idx += 1
    return stage


@torch.no_grad()
def space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                   src_text_cond, tgt_text_cond, mask_hw,
                   cfg: SpaceVarConfig):
    """Run the simple unified SPACE-VAR editor.

    Returns dict(edited=uint8 HxWx3, recon=uint8 HxWx3, scales=info list, masks={si: np.ndarray}).
    The retain_object flag is intentionally not used: the same rule applies to all cases.
    """
    device = src_bits[0].device
    if cfg.source_scales and not cfg.closed_loop:
        raise ValueError('source_scales needs closed_loop')
    n = len(scale_schedule)
    edit_end = max(1, min(int(cfg.edit_end), n))
    edit_si_end = edit_end                   # si < edit_end are edit scales (1-based 1..edit_end)

    masks = MaskPyramid(mask_hw.to(device), cfg.gate_dilate, cfg.gate_blur)
    masks_prop = MaskPyramid(mask_hw.to(device), int(cfg.dyn_dilate), cfg.gate_blur)
    final_size = vae_scale_schedule[-1]
    _, fh, fw = final_size
    dyn_fin = masks.final(fh, fw).to(device=device, dtype=torch.float32)
    dyn_start_si = max(0, int(cfg.dyn_start) - 1)
    up_mode = vae.quantizer.z_interplote_up
    rope_grid = model.rope2d_freqs_grid
    total_blocks = len([b for ch in _chunks(model) for b in ch])

    # Edit rows: contrast mode E(target), U(null), C(source-on-edit-prefix), S(source prefix);
    # shift mode E(target), U(null), S(source prefix).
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
    gate_mode = str(cfg.gate_mode).lower()
    if gate_mode not in ('shift', 'contrast', 'fit'):
        raise ValueError(f'unknown gate_mode: {cfg.gate_mode}')
    use_contrast = gate_mode == 'contrast'
    use_fit = gate_mode == 'fit'
    # Row S (source prefix) is needed by CGMA source attention and by the fit gate.
    use_cgma = bool(cfg.use_cgma) and float(cfg.cgma_lambda) > 0
    use_source_row = use_cgma or use_fit
    # contrast: E(target), U(null), C(source-on-edit-prefix) [, S(source prefix)]
    # shift:    E(target), U(null) [, S(source prefix)]
    row_conds = [cond_tgt, cond_null]
    row_kvs = [kvp_tgt, kvp_null]
    if use_contrast:
        row_conds.append(cond_src)
        row_kvs.append(kvp_src)
    if use_source_row:
        row_conds.append(cond_src)
        row_kvs.append(kvp_src)
    cond_rows = torch.cat(row_conds, dim=0)
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond_rows.float()).float().contiguous()
    packed_rows = pack_kv(row_kvs)
    src_row = (len(row_conds) - 1) if use_source_row else -1

    src_total = None
    for k, (_, h_k, w_k) in enumerate(vae_scale_schedule):
        up_k = _upsample_codes(_codes_from_bits(
            vae, src_bits[k].to(device).reshape(1, 1, h_k, w_k, -1)), final_size, up_mode)
        src_total = up_k if src_total is None else src_total + up_k

    _reset_kv_cache(model, True)
    stage = cond_rows.unsqueeze(1) + model.pos_start.expand(cond_rows.shape[0], 1, -1)
    summed_edit = None
    summed_src = None
    scales_info: List[dict] = []
    mask_np: Dict[int, np.ndarray] = {}

    try:
        for si, pn in enumerate(scale_schedule):
            pn_h, pn_w = int(pn[1]), int(pn[2])
            _, vh, vw = vae_scale_schedule[si]
            stage = stage.float()

            m_tok = masks.at(pn_h, pn_w).float()
            mask_np[si] = m_tok.detach().float().cpu().numpy()
            # 1x1 and 2x2 cannot separate edit/background; use a full edit gate there.
            m_eff = torch.ones_like(m_tok) if si < 2 else m_tok
            if cfg.full_cells and si >= 2:
                # The residual gate already limits the write to the mask at the final grid,
                # so a partly covered cell does not need a weaker edit as well.
                m_eff = (m_tok > 0).float()

            in_edit = si < edit_si_end
            cgma_block = None
            if use_cgma and in_edit:
                # Optional source-attention mixing (disabled for IMBA SPACE-VAR).
                gamma = (float(cfg.cgma_lambda) *
                         (1.0 - m_eff.to(device=device, dtype=torch.float32))).clamp(0.0, 1.0)
                if float(gamma.max().item()) > 0:
                    gamma = gamma.reshape(-1).to(device)
                    cgma_block = {li: dict(gamma=gamma, rows=[0], src_row=src_row)
                                  for li in range(total_blocks)}

            stage = _forward_scale_edit(
                model, stage, gss, scale_schedule, rope_grid, si, packed_rows,
                cgma_block if stage.shape[0] > 2 else None)

            bits_src_vae = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            codes_src = _codes_from_bits(vae, bits_src_vae)
            up_src = _upsample_codes(codes_src, final_size, up_mode)
            summed_src = up_src if summed_src is None else summed_src + up_src

            info = dict(si=si, scale=si + 1, grid=[pn_h, pn_w],
                        phase='edit' if in_edit else 'refine')
            if in_edit:
                # shift mode only needs E/U logits (Q_cfg); contrast also needs C (Q_s).
                if use_contrast:
                    logits_rows = model.get_logits(stage[:3], cond_rows[:3]).float()
                elif use_fit:
                    pick = [0, 1, src_row]
                    logits_rows = model.get_logits(stage[pick], cond_rows[pick]).float()
                else:
                    logits_rows = model.get_logits(stage[:2], cond_rows[:2]).float()
                L = int(logits_rows.shape[1])
                n_bits = int(logits_rows.shape[-1] // 2)
                tau = max(float(cfg.tau), 1e-8)
                w_cfg = float(cfg.cfg)
                logits_cfg = w_cfg * (logits_rows[0:1] / tau) + (1.0 - w_cfg) * (logits_rows[1:2] / tau)
                q_cfg = logits_cfg.reshape(L, n_bits, 2).softmax(-1)[..., 1]
                src_tok = _vae_bits_to_token_bits(bits_src_vae, model).to(device).float()
                if src_tok.numel() != q_cfg.numel():
                    raise RuntimeError('source/token bit layout mismatch')
                src_tok = src_tok.reshape(q_cfg.shape)

                # Source anchor A: fixed prior at the exact source bit.
                rho = float(cfg.source_rho)
                A = torch.where(src_tok > 0.5,
                                torch.full_like(q_cfg, rho),
                                torch.full_like(q_cfg, 1.0 - rho))
                s_demand = (q_cfg - src_tok).abs()
                core_w = m_eff.to(device=device, dtype=q_cfg.dtype)
                m_for_w = core_w
                use_dyn_now = bool(cfg.use_dynamic_mask and si >= dyn_start_si)
                if use_dyn_now:
                    u_tok = s_demand.mean(dim=-1).reshape(pn_h, pn_w)
                    support_tok = _token_target_support(u_tok, cfg.dyn_tau)
                    m_src_tok = m_tok.to(device=device, dtype=q_cfg.dtype)
                    core_w = m_eff.to(m_src_tok) if cfg.full_cells else m_src_tok
                    m_prop_tok = masks_prop.at(pn_h, pn_w).to(device=device, dtype=q_cfg.dtype)
                    halo_tok = (m_prop_tok - m_src_tok).clamp(0.0, 1.0)
                    sup_tok = torch.maximum(halo_tok, support_tok.to(device=device, dtype=q_cfg.dtype))
                    m_for_w = _expand_support(m_src_tok, sup_tok)
                    support_fin = _support_to_grid(
                        support_tok.to(device=device, dtype=torch.float32), fh, fw)
                    m_src_fin = masks.final(fh, fw).to(device=device, dtype=torch.float32)
                    m_prop_fin = masks_prop.final(fh, fw).to(device=device, dtype=torch.float32)
                    halo_fin = (m_prop_fin - m_src_fin).clamp(0.0, 1.0)
                    sup_fin = torch.maximum(halo_fin, support_fin)
                    m_dyn_fin = _expand_support(m_src_fin, sup_fin)
                    dyn_fin = torch.maximum(dyn_fin, m_dyn_fin)
                    info['dyn_support_mean'] = float(support_tok.mean().item())
                    info['dyn_mask_mean'] = float(dyn_fin.mean().item())
                m_core_flat = core_w.reshape(-1, 1)
                outside_flat = (m_for_w - core_w).clamp(0.0, 1.0).reshape(-1, 1)
                if use_contrast:
                    q_t = logits_rows[0].reshape(L, n_bits, 2).softmax(-1)[..., 1]
                    q_s = logits_rows[2].reshape(L, n_bits, 2).softmax(-1)[..., 1]
                    # Previous best-result gate: prompt contrast e = |Q_t - Q_s|.
                    e = (q_t - q_s).abs()
                    gate = ((e / float(cfg.contrast_gate)).clamp(0.0, 1.0)
                            if float(cfg.contrast_gate) > 0 else 1.0)
                    w = (m_core_flat * float(cfg.edit_strength) * gate).clamp(0.0, 1.0)
                    info['contrast_mean'] = float(e.mean().item())
                elif use_fit:
                    q_t = logits_rows[0].reshape(L, n_bits, 2).softmax(-1)[..., 1]
                    q_ref = logits_rows[2].reshape(L, n_bits, 2).softmax(-1)[..., 1]
                    gate = _source_fit_gate(q_t, q_ref, src_tok, cfg.contrast_gate)
                    w = (m_core_flat * float(cfg.edit_strength) * gate).clamp(0.0, 1.0)
                    info['misfit_mean'] = float(gate.mean().item())
                else:
                    # New self-gated bit update: target-CFG flip demand s = |Q_cfg - r_src|.
                    s = s_demand
                    w = (m_core_flat * s).clamp(0.0, 1.0)
                    info['shift_mean'] = float(s.mean().item())
                if use_dyn_now:
                    # Outside the source mask, let target CFG generate directly (no source anchor)
                    w = torch.maximum(w, outside_flat)
                Q_edit = A + w * (q_cfg - A)
                if not cfg.use_soft_edit:
                    Q_edit = (Q_edit > 0.5).float()
                q_vae_bits = _token_probs_to_vae_bits(Q_edit, model, pn_h, pn_w)
                codes_edit = _codes_from_bits(vae, q_vae_bits)
                info['edit_frac'] = float(((Q_edit > 0.5).float() != src_tok).float().mean().item())
            else:
                logits_rows = model.get_logits(stage[:2], cond_rows[:2]).float()
                L = int(logits_rows.shape[1])
                n_bits = int(logits_rows.shape[-1] // 2)
                tau = max(float(cfg.tau), 1e-8)
                w_cfg = float(cfg.cfg)
                logits_cfg = w_cfg * (logits_rows[0:1] / tau) + (1.0 - w_cfg) * (logits_rows[1:2] / tau)
                bits_tok = _sample_bits(
                    logits_cfg, pn_h, pn_w, n_bits, tau=1.0,
                    top_k=int(cfg.top_k), top_p=float(cfg.top_p),
                    seed=int(cfg.seed) + si)
                bits_vae = _token_probs_to_vae_bits(bits_tok.float(), model, pn_h, pn_w)
                codes_edit = _codes_from_bits(vae, bits_vae)
                info['edit_frac'] = float(((bits_tok.float() > 0.5) !=
                                           _vae_bits_to_token_bits(bits_src_vae, model).float()
                                           .reshape(bits_tok.shape)).float().mean().item())

            if cfg.closed_loop:
                # Same step as the tokenizer's encoder: outside the mask, encode what is still
                # missing to reach the source, given everything written so far.
                rest = src_total if summed_edit is None else src_total - summed_edit
                rest = F.interpolate(rest, size=(1, vh, vw), mode=vae.quantizer.z_interplote_down)
                codes_back = _codes_from_bits(vae, (rest.permute(0, 2, 3, 4, 1) > 0).float())
                cell = (torch.ones_like(m_tok) if si < 2 else (m_tok > 0).float())
                if si < int(cfg.source_scales):
                    cell = torch.zeros_like(m_tok)
                cell = F.interpolate(cell[None, None], size=(vh, vw), mode='nearest')
                cell = cell.reshape(1, 1, 1, vh, vw).to(codes_edit)
                codes_edit = cell * codes_edit + (1.0 - cell) * codes_back
            up_edit = _upsample_codes(codes_edit, final_size, up_mode)
            if cfg.closed_loop:
                c_out = up_edit
            elif cfg.use_residual_gate:
                res_mask = dyn_fin if cfg.use_dynamic_mask else masks.final(fh, fw)
                g5 = res_mask.to(up_edit.device, up_edit.dtype).reshape(1, 1, 1, fh, fw)
                c_out = up_src + g5 * (up_edit - up_src)
            else:
                c_out = up_edit
            summed_edit = c_out if summed_edit is None else summed_edit + c_out
            scales_info.append(info)
            if cfg.stop_scale and si + 1 >= int(cfg.stop_scale):
                break

            if si != n - 1:
                tok_edit = bits_to_tokens(model, summed_edit, vae_scale_schedule[si + 1], up_mode)
                if (si == edit_si_end - 1) and (edit_si_end < n) and stage.shape[0] > 2:
                    # edit phase finished: keep only target E and null U rows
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
                    stage = torch.cat([tok_edit, tok_edit], dim=0)
                else:
                    if use_contrast:
                        if use_source_row:
                            tok_src = bits_to_tokens(model, summed_src, vae_scale_schedule[si + 1], up_mode)
                            stage = torch.cat([tok_edit, tok_edit, tok_edit, tok_src], dim=0)
                        else:
                            stage = torch.cat([tok_edit, tok_edit, tok_edit], dim=0)
                    else:
                        if use_source_row:
                            tok_src = bits_to_tokens(model, summed_src, vae_scale_schedule[si + 1], up_mode)
                            stage = torch.cat([tok_edit, tok_edit, tok_src], dim=0)
                        else:
                            stage = torch.cat([tok_edit, tok_edit], dim=0)
    finally:
        _reset_kv_cache(model, False)

    assert summed_edit is not None
    summed_src = src_total
    if cfg.closed_loop or cfg.stop_scale:
        g_end = masks.final(fh, fw).to(summed_edit)
        if cfg.closed_loop:
            g_end = (g_end > 0).to(summed_edit)
        summed_edit = src_total + g_end.reshape(1, 1, 1, fh, fw) * (summed_edit - src_total)
    recon_img = vae.decode(summed_src.squeeze(-3))
    recon = ((recon_img + 1) / 2)[0].permute(1, 2, 0).mul(255).clamp(0, 255)
    recon = recon.to(torch.uint8).cpu().numpy()
    img = vae.decode(summed_edit.squeeze(-3))
    img = ((img + 1) / 2)
    edited = img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    if cfg.pixel_gate:
        edited = _keep_outside(edited, recon, mask_hw)
    return dict(edited=edited, recon=recon, scales=scales_info, masks=mask_np)


@torch.no_grad()
def space_var_edit_batch(model, vae, scale_schedule, vae_scale_schedule,
                         src_bits, src_text_conds, tgt_text_conds, mask_hw,
                         cfg: SpaceVarConfig):
    """Batched SPACE-VAR editing for N cases sharing one scale schedule.

    Inputs:
      src_bits: list over scales, each tensor with leading batch dim N
      src_text_conds / tgt_text_conds: lists of N per-case text-cond tuples
      mask_hw: tensor [N,H,W] or list of N [H,W] masks
    Returns dict with:
      edited [N,H,W,3] uint8, recon [N,H,W,3] uint8,
      scales: list (per case) of per-scale info dicts,
      masks: list (per case) of {si: np.ndarray}.
    The same gate_mode / CGMA / residual-gate rules as space_var_edit apply.
    """
    if cfg.closed_loop or cfg.stop_scale:
        raise NotImplementedError('closed_loop / stop_scale: use batch_size=1')
    device = src_bits[0].device
    n_cases = len(tgt_text_conds)
    if len(src_text_conds) != n_cases:
        raise ValueError('src_text_conds and tgt_text_conds length mismatch')
    n = len(scale_schedule)
    edit_end = max(1, min(int(cfg.edit_end), n))
    edit_si_end = edit_end

    if isinstance(mask_hw, (list, tuple)):
        if len(mask_hw) != n_cases:
            raise ValueError('mask list length mismatch')
        mask_list = [mask_hw[j].to(device) for j in range(n_cases)]
    else:
        mh = mask_hw.to(device)
        if mh.ndim == 2:
            if n_cases != 1:
                raise ValueError('2D mask provided for batched cases')
            mask_list = [mh]
        else:
            if mh.shape[0] != n_cases:
                raise ValueError('mask batch size mismatch')
            mask_list = [mh[j] for j in range(n_cases)]
    masks = [MaskPyramid(m, cfg.gate_dilate, cfg.gate_blur) for m in mask_list]
    masks_prop = [MaskPyramid(m, int(cfg.dyn_dilate), cfg.gate_blur) for m in mask_list]
    final_size = vae_scale_schedule[-1]
    _, fh, fw = final_size
    dyn_fin = torch.stack([m.final(fh, fw) for m in masks], dim=0).to(
        device=device, dtype=torch.float32)
    dyn_start_si = max(0, int(cfg.dyn_start) - 1)
    up_mode = vae.quantizer.z_interplote_up
    rope_grid = model.rope2d_freqs_grid
    total_blocks = len([b for ch in _chunks(model) for b in ch])

    gate_mode = str(cfg.gate_mode).lower()
    if gate_mode not in ('shift', 'contrast', 'fit'):
        raise ValueError(f'unknown gate_mode: {cfg.gate_mode}')
    use_contrast = gate_mode == 'contrast'
    use_fit = gate_mode == 'fit'
    rows_per_case = 4 if use_contrast else 3

    cond_rows_list = []
    kvp_rows = []
    kvp_tgt_list = []
    kvp_null_list = []
    for j in range(n_cases):
        tgt_cond = tgt_text_conds[j]
        lt = int(tgt_cond[1][0])
        kv_tgt_raw = tgt_cond[0]
        kv_null_raw = model.cfg_uncond[:lt].to(device=device, dtype=kv_tgt_raw.dtype)
        if src_text_conds[j] is None:
            kv_src_raw = model.cfg_uncond[:lt].to(device=device, dtype=kv_tgt_raw.dtype)
        else:
            kv_src_raw = src_text_conds[j][0]
        cond_tgt, kvp_tgt = encode_text(model, kv_tgt_raw)
        cond_null, kvp_null = encode_text(model, kv_null_raw)
        cond_src, kvp_src = encode_text(model, kv_src_raw)
        cond_tgt, cond_null, cond_src = cond_tgt.float(), cond_null.float(), cond_src.float()
        kvp_tgt, kvp_null, kvp_src = kvp_tgt.float(), kvp_null.float(), kvp_src.float()
        kvp_tgt_list.append(kvp_tgt)
        kvp_null_list.append(kvp_null)
        if use_contrast:
            cond_rows_list.append(torch.cat([cond_tgt, cond_null, cond_src, cond_src], dim=0))
            kvp_rows.extend([kvp_tgt, kvp_null, kvp_src, kvp_src])
        else:
            cond_rows_list.append(torch.cat([cond_tgt, cond_null, cond_src], dim=0))
            kvp_rows.extend([kvp_tgt, kvp_null, kvp_src])
    cond_rows = torch.cat(cond_rows_list, dim=0)
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond_rows.float()).float().contiguous()
    packed_rows = pack_kv(kvp_rows)

    _reset_kv_cache(model, True)
    stage = cond_rows.unsqueeze(1) + model.pos_start.expand(cond_rows.shape[0], 1, -1)
    summed_edit = None
    summed_src = None
    scales_info = [[] for _ in range(n_cases)]
    mask_np = [{} for _ in range(n_cases)]

    try:
        for si, pn in enumerate(scale_schedule):
            pn_h, pn_w = int(pn[1]), int(pn[2])
            _, vh, vw = vae_scale_schedule[si]
            stage = stage.float()

            m_tok_stack = torch.stack([m.at(pn_h, pn_w).float() for m in masks], dim=0)
            for j in range(n_cases):
                mask_np[j][si] = m_tok_stack[j].detach().float().cpu().numpy()
            m_eff = torch.ones_like(m_tok_stack) if si < 2 else m_tok_stack
            if cfg.full_cells and si >= 2:
                m_eff = (m_tok_stack > 0).float()

            in_edit = si < edit_si_end
            cgma_block = None
            if cfg.use_cgma and in_edit and float(cfg.cgma_lambda) > 0:
                gamma = (float(cfg.cgma_lambda) *
                         (1.0 - m_eff.to(device=device, dtype=torch.float32))).clamp(0.0, 1.0)
                if float(gamma.max().item()) > 0:
                    gamma = gamma.reshape(n_cases, -1).to(device)
                    rows_idx = [j * rows_per_case for j in range(n_cases)]
                    src_idx = [j * rows_per_case + (rows_per_case - 1) for j in range(n_cases)]
                    cgma_block = {li: dict(gamma=gamma, rows=rows_idx, src_rows=src_idx)
                                  for li in range(total_blocks)}

            stage = _forward_scale_edit(
                model, stage, gss, scale_schedule, rope_grid, si, packed_rows,
                cgma_block if cgma_block is not None else None)

            bits_src_vae = src_bits[si].to(device).reshape(n_cases, 1, vh, vw, -1)
            codes_src = _codes_from_bits(vae, bits_src_vae)
            up_src = _upsample_codes(codes_src, final_size, up_mode)
            summed_src = up_src if summed_src is None else summed_src + up_src

            infos = [dict(si=si, scale=si + 1, grid=[pn_h, pn_w],
                          phase='edit' if in_edit else 'refine') for _ in range(n_cases)]
            if in_edit:
                sel = []
                if use_contrast:
                    for j in range(n_cases):
                        base = j * rows_per_case
                        sel.extend([base, base + 1, base + 2])
                elif use_fit:
                    for j in range(n_cases):
                        base = j * rows_per_case
                        sel.extend([base, base + 1, base + rows_per_case - 1])
                else:
                    for j in range(n_cases):
                        base = j * rows_per_case
                        sel.extend([base, base + 1])
                logits_rows = model.get_logits(stage[sel], cond_rows[sel]).float()
                n_logit_rows = 3 if (use_contrast or use_fit) else 2
                L = int(logits_rows.shape[1])
                n_bits = int(logits_rows.shape[-1] // 2)
                logits_rows = logits_rows.reshape(n_cases, n_logit_rows, L, 2 * n_bits)
                tau = max(float(cfg.tau), 1e-8)
                w_cfg = float(cfg.cfg)
                logits_cfg = (w_cfg * (logits_rows[:, 0] / tau)
                              + (1.0 - w_cfg) * (logits_rows[:, 1] / tau))
                q_cfg = logits_cfg.reshape(n_cases, L, n_bits, 2).softmax(-1)[..., 1]
                src_tok = _vae_bits_to_token_bits_batched(bits_src_vae, model).to(device).float()
                if src_tok.numel() != q_cfg.numel():
                    raise RuntimeError('source/token bit layout mismatch')
                src_tok = src_tok.reshape(q_cfg.shape)

                rho = float(cfg.source_rho)
                A = torch.where(src_tok > 0.5,
                                torch.full_like(q_cfg, rho),
                                torch.full_like(q_cfg, 1.0 - rho))
                s_demand = (q_cfg - src_tok).abs()
                core_w = m_eff.to(device=device, dtype=q_cfg.dtype)
                m_for_w = core_w
                use_dyn_now = bool(cfg.use_dynamic_mask and si >= dyn_start_si)
                if use_dyn_now:
                    u_tok = s_demand.mean(dim=-1).reshape(n_cases, pn_h, pn_w)
                    support_tok = _token_target_support(u_tok, cfg.dyn_tau)
                    m_src_tok = m_tok_stack.to(device=device, dtype=q_cfg.dtype)
                    core_w = m_eff.to(m_src_tok) if cfg.full_cells else m_src_tok
                    m_prop_stack = torch.stack(
                        [m.at(pn_h, pn_w) for m in masks_prop], dim=0).to(
                        device=device, dtype=q_cfg.dtype)
                    halo_tok = (m_prop_stack - m_src_tok).clamp(0.0, 1.0)
                    sup_tok = torch.maximum(halo_tok, support_tok.to(device=device, dtype=q_cfg.dtype))
                    m_for_w = _expand_support(m_src_tok, sup_tok)
                    support_fin = _support_to_grid(
                        support_tok.to(device=device, dtype=torch.float32), fh, fw)
                    m_src_fin = torch.stack([m.final(fh, fw) for m in masks], dim=0).to(
                        device=device, dtype=torch.float32)
                    m_prop_fin = torch.stack([m.final(fh, fw) for m in masks_prop], dim=0).to(
                        device=device, dtype=torch.float32)
                    halo_fin = (m_prop_fin - m_src_fin).clamp(0.0, 1.0)
                    sup_fin = torch.maximum(halo_fin, support_fin)
                    m_dyn_fin = _expand_support(m_src_fin, sup_fin)
                    dyn_fin = torch.maximum(dyn_fin, m_dyn_fin)
                    sup_m = support_tok.float().mean(dim=(1, 2))
                    dm_m = dyn_fin.mean(dim=(1, 2))
                    for j in range(n_cases):
                        infos[j]['dyn_support_mean'] = float(sup_m[j].item())
                        infos[j]['dyn_mask_mean'] = float(dm_m[j].item())
                m_core_flat = core_w.reshape(n_cases, -1, 1)
                outside_flat = (m_for_w - core_w).clamp(0.0, 1.0).reshape(n_cases, -1, 1)
                if use_contrast:
                    q_t = logits_rows[:, 0].reshape(n_cases, L, n_bits, 2).softmax(-1)[..., 1]
                    q_s = logits_rows[:, 2].reshape(n_cases, L, n_bits, 2).softmax(-1)[..., 1]
                    e = (q_t - q_s).abs()
                    gate = ((e / float(cfg.contrast_gate)).clamp(0.0, 1.0)
                            if float(cfg.contrast_gate) > 0 else 1.0)
                    w = (m_core_flat * float(cfg.edit_strength) * gate).clamp(0.0, 1.0)
                    cm = e.mean(dim=(1, 2))
                    for j in range(n_cases):
                        infos[j]['contrast_mean'] = float(cm[j].item())
                elif use_fit:
                    q_t = logits_rows[:, 0].reshape(n_cases, L, n_bits, 2).softmax(-1)[..., 1]
                    q_ref = logits_rows[:, 2].reshape(n_cases, L, n_bits, 2).softmax(-1)[..., 1]
                    gate = _source_fit_gate(q_t, q_ref, src_tok, cfg.contrast_gate)
                    w = (m_core_flat * float(cfg.edit_strength) * gate).clamp(0.0, 1.0)
                    for j in range(n_cases):
                        infos[j]['misfit_mean'] = float(gate[j].mean().item())
                else:
                    s = s_demand
                    w = (m_core_flat * s).clamp(0.0, 1.0)
                    sm = s.mean(dim=(1, 2))
                    for j in range(n_cases):
                        infos[j]['shift_mean'] = float(sm[j].item())
                if use_dyn_now:
                    w = torch.maximum(w, outside_flat)
                Q_edit = A + w * (q_cfg - A)
                if not cfg.use_soft_edit:
                    Q_edit = (Q_edit > 0.5).float()
                q_vae_bits = _token_probs_to_vae_bits(Q_edit, model, pn_h, pn_w)
                codes_edit = _codes_from_bits(vae, q_vae_bits)
                flips = ((Q_edit > 0.5).float() != src_tok).float().mean(dim=(1, 2))
                for j in range(n_cases):
                    infos[j]['edit_frac'] = float(flips[j].item())
            else:
                logits_rows = model.get_logits(stage, cond_rows).float()
                L = int(logits_rows.shape[1])
                n_bits = int(logits_rows.shape[-1] // 2)
                logits_rows = logits_rows.reshape(n_cases, 2, L, 2 * n_bits)
                tau = max(float(cfg.tau), 1e-8)
                w_cfg = float(cfg.cfg)
                logits_cfg = (w_cfg * (logits_rows[:, 0] / tau)
                              + (1.0 - w_cfg) * (logits_rows[:, 1] / tau))
                bits_list = []
                for j in range(n_cases):
                    bj = _sample_bits(
                        logits_cfg[j:j + 1], pn_h, pn_w, n_bits, tau=1.0,
                        top_k=int(cfg.top_k), top_p=float(cfg.top_p),
                        seed=int(cfg.seed) + si)
                    bits_list.append(bj)
                bits_tok = torch.cat(bits_list, dim=0)
                bits_vae = _token_probs_to_vae_bits(bits_tok.float(), model, pn_h, pn_w)
                codes_edit = _codes_from_bits(vae, bits_vae)
                src_ref = _vae_bits_to_token_bits_batched(bits_src_vae, model).float()
                src_ref = src_ref.reshape(bits_tok.shape)
                flips = ((bits_tok.float() > 0.5) != src_ref).float().mean(dim=(1, 2, 3))
                for j in range(n_cases):
                    infos[j]['edit_frac'] = float(flips[j].item())

            up_edit = _upsample_codes(codes_edit, final_size, up_mode)
            if cfg.use_residual_gate:
                if cfg.use_dynamic_mask:
                    g5 = dyn_fin.to(up_edit.device, up_edit.dtype)
                else:
                    g5 = torch.stack([m.final(fh, fw) for m in masks], dim=0)
                    g5 = g5.to(up_edit.device, up_edit.dtype)
                g5 = g5.reshape(n_cases, 1, 1, fh, fw)
                c_out = up_src + g5 * (up_edit - up_src)
            else:
                c_out = up_edit
            summed_edit = c_out if summed_edit is None else summed_edit + c_out
            for j in range(n_cases):
                scales_info[j].append(infos[j])

            if si != n - 1:
                tok_edit = bits_to_tokens(model, summed_edit, vae_scale_schedule[si + 1], up_mode)
                if (si == edit_si_end - 1) and (edit_si_end < n) and rows_per_case > 2:
                    keep_idx = []
                    for j in range(n_cases):
                        base = j * rows_per_case
                        keep_idx.extend([base, base + 1])
                    keep_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
                    for ch in _chunks(model):
                        for blk in ch:
                            sa = blk.sa
                            if getattr(sa, 'cached_k', None) is not None:
                                sa.cached_k = sa.cached_k.index_select(0, keep_t)
                                sa.cached_v = sa.cached_v.index_select(0, keep_t)
                    gss = gss.index_select(0, keep_t)
                    cond_rows = cond_rows.index_select(0, keep_t)
                    kvp_ref = []
                    for j in range(n_cases):
                        kvp_ref.extend([kvp_tgt_list[j], kvp_null_list[j]])
                    packed_rows = pack_kv(kvp_ref)
                    rows_edit = []
                    for j in range(n_cases):
                        rows_edit.extend([tok_edit[j], tok_edit[j]])
                    stage = torch.stack(rows_edit, dim=0)
                    rows_per_case = 2
                elif rows_per_case == 2:
                    rows_edit = []
                    for j in range(n_cases):
                        rows_edit.extend([tok_edit[j], tok_edit[j]])
                    stage = torch.stack(rows_edit, dim=0)
                else:
                    tok_src = bits_to_tokens(model, summed_src,
                                             vae_scale_schedule[si + 1], up_mode)
                    rows_edit = []
                    for j in range(n_cases):
                        if use_contrast:
                            rows_edit.extend([tok_edit[j], tok_edit[j],
                                              tok_edit[j], tok_src[j]])
                        else:
                            rows_edit.extend([tok_edit[j], tok_edit[j], tok_src[j]])
                    stage = torch.stack(rows_edit, dim=0)
    finally:
        _reset_kv_cache(model, False)

    assert summed_edit is not None
    recon_img = vae.decode(summed_src.squeeze(-3))
    recon = ((recon_img + 1) / 2)
    recon = recon.permute(0, 2, 3, 1).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    img = vae.decode(summed_edit.squeeze(-3))
    img = ((img + 1) / 2)
    edited = img.permute(0, 2, 3, 1).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    if cfg.pixel_gate:
        edited = np.stack([_keep_outside(edited[j], recon[j], mask_list[j]) for j in range(n_cases)])
    return dict(edited=edited, recon=recon, scales=scales_info, masks=mask_np)
