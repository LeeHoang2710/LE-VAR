"""AREdit adaptation for IMBA (Infinity / VAR).

Implements the training-free AREdit pipeline
(Wang et al., "Training-Free Text-Guided Image Editing with Visual Autoregressive
Model", ICCV 2025) using the newly manually labeled source prompts:

  * source cache pass: teacher-force source bits under the source prompt and
    cache per-bit source probabilities P_k[source_bit] and (optionally) source
    cross-attention maps W_k;
  * gamma scales (if gamma > 0): reuse source bits exactly. The IMBA runner sets
    gamma=3 for retain_object=true (keep scales 1-3) and gamma=0 for
    retain_object=false (edit from scale 1);
  * scales >= gamma: sample target bits with target prompt CFG and compute the
    adaptive fine-grained probability-drop mask
        M_k = (P_src[R_src] - P_tgt[R_src]) > tau_drop
    at spatial x bit-channel granularity;
  * bit re-assembly:
        R_edit = M_k * R'_target + (1 - M_k) * R_src;
  * optional user spatial mask multiplied into M_k;
  * optional attention control: reuse cached source cross-attention maps for
    prompt tokens aligned between source and target prompts at early scales.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import difflib

import numpy as np
import torch
import torch.nn.functional as F

from infinity.models.mln_mask import (
    _chunks, _reset_kv_cache, _sample_bits, bits_to_tokens, ca_probs,
    encode_text, pack_kv,
)
from infinity.models.space_var_editor import (
    _codes_from_bits, _self_attention_mix, _upsample_codes,
    _vae_bits_to_token_bits,
)


@dataclass
class AREditConfig:
    tau_drop: float = 0.2             # AREdit probability-drop threshold
    cfg: float = 4.0
    tau_temp: float = 0.5
    top_k: int = 900
    top_p: float = 0.97
    seed: int = 0
    gamma: int = 0                    # number of coarse scales copied from source (0 = edit from scale 1)
    mask_mode: str = 'given'          # 'given' (raw user mask, default), 'bound' (dilated), 'none'
    mask_bound: float = 0.3           # dilation scale for mask_mode='bound'
    attention_control: bool = False
    attention_control_max_res: int = 16


def _frac_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.adaptive_avg_pool2d(mask.float()[None, None], (int(h), int(w)))[0, 0]


def _dilate_mask(mask: torch.Tensor, scale: float) -> torch.Tensor:
    m = mask.float()
    k = int(torch.sqrt(m.sum().clamp_min(0)).item() * float(scale))
    if k <= 1:
        return m
    if k % 2 == 0:
        k += 1
    x = m[None, None]
    x = F.max_pool2d(x, kernel_size=(k, 1), stride=1, padding=(k // 2, 0))
    x = F.max_pool2d(x, kernel_size=(1, k), stride=1, padding=(0, k // 2))
    return x[0, 0]


def _allowed_mask(mask_hw: torch.Tensor, cfg: AREditConfig) -> torch.Tensor:
    mask_hw = mask_hw.float()
    if cfg.mask_mode == 'none':
        return torch.ones_like(mask_hw, dtype=torch.bool)
    if cfg.mask_mode == 'given':
        return mask_hw > 0.5
    if cfg.mask_mode == 'bound':
        return _dilate_mask(mask_hw, cfg.mask_bound) > 0.5
    raise ValueError(f'unknown mask_mode: {cfg.mask_mode}')


def align_prompt_tokens(source_ids: Sequence[int], target_ids: Sequence[int]) -> Dict[int, int]:
    """target token index -> source token index for shared prompt tokens."""
    mapping: Dict[int, int] = {}
    if not source_ids or not target_ids:
        return mapping
    sm = difflib.SequenceMatcher(a=list(source_ids), b=list(target_ids), autojunk=False)
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            mapping[int(block.b + k)] = int(block.a + k)
    return mapping


def _block_forward_aredit(blk, x, gss, scale_schedule, rope_grid, si, ca_fn):
    with torch.autocast('cuda', enabled=False):
        g = (blk.ada_gss + gss).float()
        gamma1, gamma2, scale1, scale2, shift1, shift2 = g.unbind(2)
    x_sa = blk.ln_wo_grad(x.float()) * scale1.add(1) + shift1
    x_sa = _self_attention_mix(blk.sa, x_sa, scale_schedule, rope_grid, si, cgma=None)
    x = x + blk.drop_path(x_sa.float() * gamma1)
    xn = blk.ca_norm(x)
    ca_out = ca_fn(blk, xn)
    x = x + ca_out.float() * (blk.ca_gamma if torch.is_tensor(blk.ca_gamma) else blk.ca_gamma)
    x_ffn = blk.ln_wo_grad(x.float()) * scale2.add(1) + shift2
    x = x + blk.drop_path(blk.ffn(x_ffn).float() * gamma2)
    return x


def _forward_scale(model, stage, gss, scale_schedule, rope_grid, si, ca_fn):
    chunks = _chunks(model)
    layer_idx = 0
    for chunk_idx, chunk in enumerate(chunks):
        if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                or not model.add_lvl_embeding_only_first_block):
            stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
        for blk in chunk:
            stage = _block_forward_aredit(blk, stage, gss, scale_schedule, rope_grid,
                                          si, lambda b, xn, _li=layer_idx: ca_fn(b, xn, _li))
            layer_idx += 1
    return stage


def _controlled_ca_forward(ca, xn, kvp, src_map, align):
    """Cross-attention for one row with Prompt-to-Prompt / AREdit attention control.

    For shared target prompt tokens, source attention columns are copied from the
    cached source map; changed tokens keep target attention.
    """
    with torch.autocast('cuda', enabled=False):
        L = int(xn.shape[1])
        N = int(kvp.shape[0])
        H, c = ca.num_heads, ca.head_dim
        q = F.linear(xn[0].float(), ca.mat_q.weight.float(), ca.mat_q.bias.float()).view(L, H, c)
        k = F.linear(kvp.float(), ca.mat_kv.weight[:ca.embed_dim].float()).view(N, H, c)
        v = F.linear(kvp.float(), ca.mat_kv.weight[ca.embed_dim:].float(), ca.v_bias.float()).view(N, H, c)
        probs = torch.einsum('lhc,nhc->hln', q, k).mul(ca.scale).softmax(-1)
        if src_map is not None and align:
            t_idx = sorted(int(j) for j in align if 0 <= int(j) < N)
            pairs = [(j, int(align[j])) for j in t_idx
                     if 0 <= int(align[j]) < src_map.shape[-1]]
            if pairs:
                t_idx = [j for j, _ in pairs]
                s_idx = [s for _, s in pairs]
                tiles = torch.as_tensor(src_map, device=probs.device, dtype=probs.dtype)[:, :, s_idx]
                if tiles.shape[1] == probs.shape[1]:
                    probs[:, :, t_idx] = tiles
                    probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)
        out = torch.einsum('hln,nhc->lhc', probs, v).reshape(L, H * c)
        out = F.linear(out.float(), ca.proj.weight.float(), ca.proj.bias.float())
    return out.unsqueeze(0)


def build_source_cache(model, vae, scale_schedule, vae_scale_schedule, src_bits_vae,
                       src_text_cond, capture_attn: bool = False,
                       attn_max_res: int = 16):
    """AREdit source pass: teacher-force source bits under the new source prompt.

    src_bits_vae: list over scales of standardized [1,1,vh,vw,d] tensors.
    src_text_cond: encoded source-prompt tuple from the runner.
    """
    device = src_bits_vae[0].device
    n = len(scale_schedule)
    kv_src_raw = src_text_cond[0]
    cond_src, kvp_src = encode_text(model, kv_src_raw)
    cond_src = cond_src.float()
    kvp_src = kvp_src.float()
    with torch.autocast('cuda', enabled=False):
        gss_src = model.shared_ada_lin(cond_src.float()).float().contiguous()
    packed_src = pack_kv([kvp_src])
    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up
    final_size = vae_scale_schedule[-1]

    _reset_kv_cache(model, True)
    stage = cond_src.unsqueeze(1) + model.pos_start.expand(1, 1, -1)
    summed_src = None
    p_src_list: List[torch.Tensor] = []
    src_tok_list: List[torch.Tensor] = []
    attn_maps: Dict[int, Dict[int, np.ndarray]] = {}

    try:
        for si, pn in enumerate(scale_schedule):
            pn_h, pn_w = int(pn[1]), int(pn[2])
            stage = stage.float()
            capture_scale = capture_attn and max(pn_h, pn_w) <= int(attn_max_res)

            def ca_fn(b, xn, layer_idx, _si=si, _cap=capture_scale):
                if _cap:
                    attn = ca_probs(b, xn[:1], kvp_src)
                    attn_maps.setdefault(_si, {})[layer_idx] = attn.detach().float().cpu().numpy()
                return b.ca(xn, packed_src).float()

            stage = _forward_scale(model, stage, gss_src, scale_schedule, rope_grid,
                                   si, lambda b, xn, _li: ca_fn(b, xn, _li))
            logits = model.get_logits(stage, cond_src).float()
            bits_src = src_bits_vae[si]
            b_tok = _vae_bits_to_token_bits(bits_src, model).to(device).long()
            L, n_bits = int(b_tok.shape[0]), int(b_tok.shape[1])
            probs = logits.reshape(L, n_bits, 2).softmax(-1)
            p_src = probs.gather(-1, b_tok.unsqueeze(-1)).squeeze(-1)
            p_src_list.append(p_src.detach().float().cpu())
            src_tok_list.append(b_tok.detach().cpu())

            codes_src = _codes_from_bits(vae, bits_src)
            up_src = _upsample_codes(codes_src, final_size, up_mode)
            summed_src = up_src if summed_src is None else summed_src + up_src
            if si != n - 1:
                stage = bits_to_tokens(model, summed_src,
                                       vae_scale_schedule[si + 1], up_mode)
    finally:
        _reset_kv_cache(model, False)

    assert summed_src is not None
    recon_img = vae.decode(summed_src.squeeze(-3))
    recon = ((recon_img + 1) / 2)[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return dict(p_src=p_src_list, src_tok=src_tok_list, attn_maps=attn_maps, recon=recon)


@torch.no_grad()
def aredit_edit(model, vae, scale_schedule, vae_scale_schedule,
                src_bits, src_text_cond, tgt_text_cond, mask_hw,
                cfg: AREditConfig,
                src_token_ids: Optional[Sequence[int]] = None,
                tgt_token_ids: Optional[Sequence[int]] = None):
    """Run AREdit editing for one IMBA case.

    mask_hw: edit-region mask on the target image pixel grid (1 = edit).
             Background records must be inverted by the caller.
    """
    device = src_bits[0].device
    n = len(scale_schedule)
    gamma = max(0, int(cfg.gamma))

    # Standardize source VAE bits to [1,1,vh,vw,d].
    src_bits_vae = []
    for si, pn in enumerate(scale_schedule):
        _, vh, vw = vae_scale_schedule[si]
        src_bits_vae.append(src_bits[si].to(device).reshape(1, 1, vh, vw, -1))

    capture = bool(cfg.attention_control) and src_token_ids is not None and tgt_token_ids is not None
    cache = build_source_cache(
        model, vae, scale_schedule, vae_scale_schedule, src_bits_vae,
        src_text_cond, capture_attn=capture,
        attn_max_res=cfg.attention_control_max_res)
    align = align_prompt_tokens(src_token_ids, tgt_token_ids) if capture else {}

    allowed = _allowed_mask(mask_hw.to(device), cfg)

    # Target prompt + null prompt for CFG.
    kv_tgt_raw, lens_t = tgt_text_cond[0], tgt_text_cond[1]
    lt = int(lens_t[0])
    cond_tgt, kvp_tgt = encode_text(model, kv_tgt_raw)
    kv_null_raw = model.cfg_uncond[:lt].to(device=device, dtype=kv_tgt_raw.dtype)
    cond_null, kvp_null = encode_text(model, kv_null_raw)
    cond_tgt, cond_null = cond_tgt.float(), cond_null.float()
    kvp_tgt, kvp_null = kvp_tgt.float(), kvp_null.float()
    cond = torch.cat([cond_tgt, cond_null], dim=0)
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond.float()).float().contiguous()
    packed_rows = pack_kv([kvp_tgt, kvp_null])
    packed_null = pack_kv([kvp_null])
    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up
    final_size = vae_scale_schedule[-1]

    _reset_kv_cache(model, True)
    stage = cond.unsqueeze(1) + model.pos_start.expand(2, 1, -1)
    summed_e = None
    scales_info: List[dict] = []
    mask_maps: List[np.ndarray] = []
    adaptive_bit_masks: List[np.ndarray] = []
    final_bit_masks: List[np.ndarray] = []
    adaptive_maps: List[np.ndarray] = []
    final_maps: List[np.ndarray] = []
    drop_maps: List[np.ndarray] = []
    user_maps: List[np.ndarray] = []

    try:
        for si, pn in enumerate(scale_schedule):
            pn_h, pn_w = int(pn[1]), int(pn[2])
            _, vh, vw = vae_scale_schedule[si]
            stage = stage.float()
            use_ctrl = (capture and bool(align) and si in cache['attn_maps']
                        and max(pn_h, pn_w) <= int(cfg.attention_control_max_res))

            if use_ctrl:
                def ca_fn(b, xn, layer_idx, _si=si):
                    if layer_idx in cache['attn_maps'][_si]:
                        ca_e = _controlled_ca_forward(
                            b.ca, xn[:1], kvp_tgt,
                            cache['attn_maps'][_si][layer_idx], align)
                        ca_u = b.ca(xn[1:2], packed_null).float()
                        return torch.cat([ca_e, ca_u], dim=0)
                    return b.ca(xn, packed_rows).float()
            else:
                def ca_fn(b, xn, layer_idx):
                    return b.ca(xn, packed_rows).float()

            stage = _forward_scale(model, stage, gss, scale_schedule, rope_grid,
                                   si, lambda b, xn, _li: ca_fn(b, xn, _li))
            logits_rows = model.get_logits(stage, cond).float()
            raw_e, raw_u = logits_rows[0:1], logits_rows[1:2]
            b_tok = cache['src_tok'][si].to(device).long()
            L, n_bits = int(b_tok.shape[0]), int(b_tok.shape[1])
            # spatial user mask at this scale; any overlap with the given edit mask
            # opens the coarse token so editing can start from scale 1
            user_map = _frac_mask(mask_hw.to(device), pn_h, pn_w).float()
            spatial = _frac_mask(allowed, pn_h, pn_w).reshape(-1) > 0.0
            reused_scale = bool(si < gamma)
            info = dict(si=si, scale=si + 1, grid=[pn_h, pn_w],
                        reused=reused_scale, edit_frac=0.0, adaptive_frac=0.0,
                        drop_mean=0.0, user_frac=float(user_map.mean().item()),
                        spatial_frac=float(spatial.float().mean().item()))
            edit_map = np.zeros((pn_h, pn_w), dtype=np.float32)
            adaptive_map = np.zeros((pn_h, pn_w), dtype=np.float32)
            drop_map = np.zeros((pn_h, pn_w), dtype=np.float32)
            adaptive_bits = np.zeros((pn_h, pn_w, n_bits), dtype=np.uint8)
            final_bits = np.zeros((pn_h, pn_w, n_bits), dtype=np.uint8)

            if reused_scale:
                # retain_object=true: copy source bits exactly for coarse scales 1..gamma
                bits_edit = src_bits_vae[si]
            else:
                tau = max(float(cfg.tau_temp), 1e-8)
                logits_e = raw_e / tau
                logits_u = raw_u / tau
                w_cfg = float(cfg.cfg)
                logits_cfg = w_cfg * logits_e + (1.0 - w_cfg) * logits_u
                bits_tok = _sample_bits(
                    logits_cfg, pn_h, pn_w, n_bits, tau=1.0,
                    top_k=int(cfg.top_k), top_p=float(cfg.top_p),
                    seed=int(cfg.seed) + si)  # [1,pn_h,pn_w,n_bits]
                # target probability of cached source bit
                p_tgt_all = raw_e.reshape(L, n_bits, 2).softmax(-1)
                p_tgt = p_tgt_all.gather(-1, b_tok.unsqueeze(-1)).squeeze(-1)
                p_src = cache['p_src'][si].to(device)
                drop = p_src - p_tgt
                # raw AREdit adaptive fine-grained probability-drop mask (before user mask)
                adaptive_mask = (drop > float(cfg.tau_drop))
                # final mask = adaptive bit mask AND user spatial mask
                edit_mask = adaptive_mask & spatial.unsqueeze(-1)  # [L,d]

                src_tok = b_tok.view(1, pn_h, pn_w, -1).to(bits_tok.dtype)
                m_tok = edit_mask.view(1, pn_h, pn_w, -1).to(bits_tok.device)
                tok = torch.where(m_tok, bits_tok, src_tok)
                if model.apply_spatial_patchify:
                    tok = F.pixel_shuffle(tok.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
                bits_edit = tok.unsqueeze(1)

                edit_map = edit_mask.float().mean(-1).view(pn_h, pn_w).cpu().numpy()
                adaptive_map = adaptive_mask.float().mean(-1).view(pn_h, pn_w).cpu().numpy()
                drop_map = drop.mean(-1).view(pn_h, pn_w).cpu().numpy()
                adaptive_bits = adaptive_mask.view(pn_h, pn_w, n_bits).cpu().numpy().astype(np.uint8)
                final_bits = edit_mask.view(pn_h, pn_w, n_bits).cpu().numpy().astype(np.uint8)
                info['edit_frac'] = float(edit_mask.float().mean().item())
                info['adaptive_frac'] = float(adaptive_mask.float().mean().item())
                info['drop_mean'] = float(drop.mean().item())

            info['edit_map'] = edit_map
            scales_info.append(info)
            mask_maps.append(edit_map)
            adaptive_maps.append(adaptive_map.astype(np.float32))
            final_maps.append(edit_map.astype(np.float32))
            drop_maps.append(drop_map.astype(np.float32))
            user_maps.append(user_map.cpu().numpy().astype(np.float32))
            adaptive_bit_masks.append(adaptive_bits)
            final_bit_masks.append(final_bits)

            codes_e = _codes_from_bits(vae, bits_edit)
            up_e = _upsample_codes(codes_e, final_size, up_mode)
            summed_e = up_e if summed_e is None else summed_e + up_e
            if si != n - 1:
                tok_e = bits_to_tokens(model, summed_e,
                                       vae_scale_schedule[si + 1], up_mode)
                stage = torch.cat([tok_e, tok_e], dim=0)
    finally:
        _reset_kv_cache(model, False)

    assert summed_e is not None
    img = vae.decode(summed_e.squeeze(-3))
    img = (img + 1) / 2
    edited = img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return dict(edited=edited, recon=cache['recon'],
                mask=allowed.float().detach().cpu().numpy(),
                mask0=mask_hw.detach().float().cpu().numpy(),
                scales=scales_info, mask_maps=mask_maps,
                adaptive_maps=adaptive_maps, final_maps=final_maps,
                drop_maps=drop_maps, user_maps=user_maps,
                adaptive_bit_masks=adaptive_bit_masks,
                final_bit_masks=final_bit_masks)
