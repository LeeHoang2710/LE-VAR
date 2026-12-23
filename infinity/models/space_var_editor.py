"""SPACE-VAR — simple unified version for PIE-Bench (Infinity, VAR).

One pipeline for all 700 cases; no retain_object branch.

  Scales 1-7  (edit):   Q_edit = A + M * 0.5 * gate * (Q_target_cfg - A)
                         A = 0.8/0.2 source anchor; gate = min(1, |Q_t-Q_s|/0.05).
  Scales 8-13 (refine): target-prompt CFG sampling.
  All scales:           residual gate writes source residual outside the edit mask.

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

from infinity.models.mln_mask import (
    _block_forward, _chunks, _reset_kv_cache, _sample_bits,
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

    # Three rows during edit: E target prompt, U null prompt, C source prompt on edit prefix.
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
    cond_rows = torch.cat([cond_tgt, cond_null, cond_src], dim=0)
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond_rows.float()).float().contiguous()
    packed_rows = pack_kv([kvp_tgt, kvp_null, kvp_src])

    _reset_kv_cache(model, True)
    stage = cond_rows.unsqueeze(1) + model.pos_start.expand(3, 1, -1)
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

            stage = _forward_scale_plain(
                model, stage, gss, scale_schedule, rope_grid, si, packed_rows)

            bits_src_vae = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            codes_src = _codes_from_bits(vae, bits_src_vae)
            up_src = _upsample_codes(codes_src, final_size, up_mode)
            summed_src = up_src if summed_src is None else summed_src + up_src

            in_edit = si < edit_si_end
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
                if (si == edit_si_end - 1) and (edit_si_end < n) and stage.shape[0] == 3:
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
                    stage = torch.cat([tok_edit, tok_edit, tok_edit], dim=0)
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
