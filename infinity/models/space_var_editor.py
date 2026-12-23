"""SPACE-VAR — simple unified version for PIE-Bench (Infinity, VAR).

One pipeline for all 700 cases; no retain_object branch.

  Scales 1-7  (edit):   Q_edit = A + M * 0.5 * gate * (Q_target_cfg - A)
                         A = 0.8/0.2 source anchor; gate = min(1, |Q_t-Q_s|/0.05).
  Scales 8-13 (refine): target-prompt CFG sampling.
  All scales:           residual gate writes source residual outside the edit mask.

CPAM/MasaCtrl attention (CGMA):
  A teacher-forced source row S supplies source K/V. At scales >= 3 and late
  Transformer blocks, target-row E self-attention is mixed with source attention:
      out_E = (1-Gamma)*Attn(q_E; K_E, V_E) + Gamma*Attn(q_E; K_S, V_S)
      Gamma  = lambda * (1 - M_eff * d_prev)
  where d_prev is the previous-scale per-token target shift
  mean_b |Q_cfg - A|, upsampled to the current grid. This is one unified rule
  for all cases (no retain_object branch).

Definitions:
  * Q_target_cfg: target-prompt CFG bit probability (class 1), given the current prefix.
  * Q_target_raw / Q_source_raw: raw target/source prompt bit probabilities on the
    same edited prefix. Their absolute difference e is the per-bit prompt contrast.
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
    edit_strength: float = 0.5          # blend strength toward target CFG inside mask
    contrast_gate: float = 0.05         # per-bit prompt-contrast gate scale (0 disables)
    use_soft_edit: bool = True          # continuous expected-bit edit state
    use_residual_gate: bool = True
    gate_dilate: int = 0                # pixels at mask resolution (0 = off)
    gate_blur: int = 0                  # odd box blur kernel (0 = off)
    use_cgma: bool = True               # CPAM/MasaCtrl source-attention mixing
    cgma_lambda: float = 0.25           # source-attention mixing strength
    cgma_start_scale: int = 3           # 1-based first scale with CGMA
    cgma_layer_start: int = 14          # 0-based inclusive first CGMA block
    cgma_layer_end: int = -1            # 0-based inclusive last CGMA block; -1 = all remaining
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


def _vae_bits_to_token_bits(bits_vae: torch.Tensor, model) -> torch.Tensor:
    """[1,1,vh,vw,d] VAE-grid bit labels -> [L, d_tok] token labels."""
    b = bits_vae[:, 0].float()
    if model.apply_spatial_patchify:
        b = F.pixel_unshuffle(b.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return b.reshape(-1, b.shape[-1]).round().long()


def _token_probs_to_vae_bits(q_tok: torch.Tensor, model, pn_h: int, pn_w: int) -> torch.Tensor:
    """[L, d_tok] soft bit probabilities (0..1) -> [1,1,vh,vw,d] VAE-grid values."""
    x = q_tok.reshape(1, pn_h, pn_w, -1)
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
        gamma = cgma['gamma'].to(device=oup.device, dtype=oup.dtype).view(1, 1, L, 1).clamp(0, 1)
        src_row = int(cgma['src_row'])
        k_src = k[src_row:src_row + 1]
        v_src = v[src_row:src_row + 1]
        for r in cgma['rows']:
            sr = slow_attn(query=q[r:r + 1], key=k_src, value=v_src, scale=sa.scale,
                           attn_mask=None, dropout_p=0)
            oup[r:r + 1] = (1.0 - gamma) * oup[r:r + 1] + gamma * sr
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
    n = len(scale_schedule)
    edit_end = max(1, min(int(cfg.edit_end), n))
    edit_si_end = edit_end                   # si < edit_end are edit scales (1-based 1..edit_end)

    masks = MaskPyramid(mask_hw.to(device), cfg.gate_dilate, cfg.gate_blur)
    final_size = vae_scale_schedule[-1]
    _, fh, fw = final_size
    up_mode = vae.quantizer.z_interplote_up
    rope_grid = model.rope2d_freqs_grid
    total_blocks = len([b for ch in _chunks(model) for b in ch])
    cgma_l0 = max(0, int(cfg.cgma_layer_start))
    cgma_l1 = total_blocks - 1 if int(cfg.cgma_layer_end) < 0 else min(total_blocks - 1, int(cfg.cgma_layer_end))
    cgma_layers = set(range(cgma_l0, cgma_l1 + 1)) if cgma_l1 >= cgma_l0 else set()

    # Four rows during edit: E target, U null, C source-on-edit-prefix, S source-on-source-prefix.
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

    _reset_kv_cache(model, True)
    stage = cond_rows.unsqueeze(1) + model.pos_start.expand(4, 1, -1)
    summed_edit = None
    summed_src = None
    scales_info: List[dict] = []
    mask_np: Dict[int, np.ndarray] = {}
    prev_demand = None

    try:
        for si, pn in enumerate(scale_schedule):
            pn_h, pn_w = int(pn[1]), int(pn[2])
            _, vh, vw = vae_scale_schedule[si]
            stage = stage.float()

            m_tok = masks.at(pn_h, pn_w).float()
            mask_np[si] = m_tok.detach().float().cpu().numpy()
            # 1x1 and 2x2 cannot separate edit/background; use a full edit gate there.
            m_eff = torch.ones_like(m_tok) if si < 2 else m_tok

            in_edit = si < edit_si_end
            cgma_block = None
            if (cfg.use_cgma and in_edit and prev_demand is not None
                    and (si + 1) >= int(cfg.cgma_start_scale)
                    and cgma_layers and float(cfg.cgma_lambda) > 0):
                d_cur = F.interpolate(
                    prev_demand[None, None].float(), size=(pn_h, pn_w),
                    mode='bilinear', align_corners=False)[0, 0].clamp(0.0, 1.0)
                gamma = (float(cfg.cgma_lambda) *
                         (1.0 - m_eff.to(d_cur.device, d_cur.dtype) * d_cur)).clamp(0.0, 1.0)
                gamma = gamma.reshape(-1).to(device)
                cgma_block = {li: dict(gamma=gamma, rows=[0], src_row=3)
                              for li in cgma_layers}

            stage = _forward_scale_edit(
                model, stage, gss, scale_schedule, rope_grid, si, packed_rows,
                cgma_block if stage.shape[0] >= 4 else None)

            bits_src_vae = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            codes_src = _codes_from_bits(vae, bits_src_vae)
            up_src = _upsample_codes(codes_src, final_size, up_mode)
            summed_src = up_src if summed_src is None else summed_src + up_src

            info = dict(si=si, scale=si + 1, grid=[pn_h, pn_w],
                        phase='edit' if in_edit else 'refine')
            if in_edit:
                logits_rows = model.get_logits(stage, cond_rows).float()     # 3 rows
                L = int(logits_rows.shape[1])
                n_bits = int(logits_rows.shape[-1] // 2)
                tau = max(float(cfg.tau), 1e-8)
                w_cfg = float(cfg.cfg)
                logits_cfg = w_cfg * (logits_rows[0:1] / tau) + (1.0 - w_cfg) * (logits_rows[1:2] / tau)
                q_t = logits_rows[0].reshape(L, n_bits, 2).softmax(-1)[..., 1]
                q_s = logits_rows[2].reshape(L, n_bits, 2).softmax(-1)[..., 1]
                q_cfg = logits_cfg.reshape(L, n_bits, 2).softmax(-1)[..., 1]
                src_tok = _vae_bits_to_token_bits(bits_src_vae, model).to(device).float()
                if src_tok.numel() != q_t.numel():
                    raise RuntimeError('source/token bit layout mismatch')
                src_tok = src_tok.reshape(q_t.shape)

                # Source anchor A: fixed prior at the exact source bit.
                rho = float(cfg.source_rho)
                A = torch.where(src_tok > 0.5,
                                torch.full_like(q_t, rho),
                                torch.full_like(q_t, 1.0 - rho))
                # Prompt contrast gate: shared bits stay source; changed bits edit.
                e = (q_t - q_s).abs()
                gate = (e / float(cfg.contrast_gate)).clamp(0.0, 1.0) if float(cfg.contrast_gate) > 0 else 1.0
                m_flat = m_eff.to(e.device, e.dtype).reshape(-1, 1)
                w = (m_flat * float(cfg.edit_strength) * gate).clamp(0.0, 1.0)
                Q_edit = A + w * (q_cfg - A)
                if not cfg.use_soft_edit:
                    Q_edit = (Q_edit > 0.5).float()
                q_vae_bits = _token_probs_to_vae_bits(Q_edit, model, pn_h, pn_w)
                codes_edit = _codes_from_bits(vae, q_vae_bits)
                info['edit_frac'] = float(((Q_edit > 0.5).float() != src_tok).float().mean().item())
                info['contrast_mean'] = float(e.mean().item())
                d_tok = (q_cfg - A).abs().mean(-1)
                info['demand_mean'] = float(d_tok.mean().item())
                prev_demand = d_tok.reshape(pn_h, pn_w).detach()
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

            up_edit = _upsample_codes(codes_edit, final_size, up_mode)
            if cfg.use_residual_gate:
                g5 = masks.final(fh, fw).to(up_edit.device, up_edit.dtype).reshape(1, 1, 1, fh, fw)
                c_out = up_src + g5 * (up_edit - up_src)
            else:
                c_out = up_edit
            summed_edit = c_out if summed_edit is None else summed_edit + c_out
            scales_info.append(info)

            if si != n - 1:
                tok_edit = bits_to_tokens(model, summed_edit, vae_scale_schedule[si + 1], up_mode)
                if (si == edit_si_end - 1) and (edit_si_end < n) and stage.shape[0] == 4:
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
                    tok_src = bits_to_tokens(model, summed_src, vae_scale_schedule[si + 1], up_mode)
                    stage = torch.cat([tok_edit, tok_edit, tok_edit, tok_src], dim=0)
    finally:
        _reset_kv_cache(model, False)

    assert summed_edit is not None
    recon_img = vae.decode(summed_src.squeeze(-3))
    recon = ((recon_img + 1) / 2)[0].permute(1, 2, 0).mul(255).clamp(0, 255)
    recon = recon.to(torch.uint8).cpu().numpy()
    img = vae.decode(summed_edit.squeeze(-3))
    img = ((img + 1) / 2)
    edited = img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return dict(edited=edited, recon=recon, scales=scales_info, masks=mask_np)
