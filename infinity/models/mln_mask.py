"""MLN-style cross-attention difference masks on Infinity (VAR).

Clean, standalone refactor of the mask-analysis path, aligned with the official
MLN code (AmirMaEl/MLN, methods/mln.py: edit_mask / word_attention):

* ``last_scale`` mode (MLN default / reference implementation):
  fix the source image prefix through scale K-1, run one forward at the final
  scale K with the source prompt and the target prompt on the same source
  prefix, and return raw per-prompt-token cross-attention probabilities averaged
  over the selected middle transformer blocks and heads.

* ``from_scale7`` mode (paper-style regeneration ablation):
  scales < regen_start (default 7, 1-based) are fixed to the source token maps;
  each higher scale up to K-1 is generated autoregressively in two separate
  passes (source prompt and target prompt); the final scale K is forwarded on
  the two regenerated prefixes and its cross-attention maps are returned.

Only scale K's attention maps are returned. Word/stopword filtering, prompt
padding, difference normalization and q-thresholding are done by the caller
(see ``pie_mask_utils.py`` / ``run_pie_mln_mask.py``).

Infinity-2B / 8B forward details mirror the working block implementation from
the aredit-repro branch, reimplemented here without AREdit/CPAM edit logic.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as slow_attn

from infinity.models.basic import apply_rotary_emb
from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_


# -----------------------------------------------------------------------------
# model / token helpers
# -----------------------------------------------------------------------------
def _chunks(model):
    if model.num_block_chunks > 1:
        return [list(c.module) for c in model.block_chunks]
    return [list(model.blocks)]


def _reset_kv_cache(model, enable=True):
    for b in model.unregistered_blocks:
        b.sa.kv_caching(enable)


def encode_text(model, kv_raw: torch.Tensor):
    """Infinity text path for one prompt: text_norm -> (pooled cond, CA K/V)."""
    lt = int(kv_raw.shape[0])
    cu = torch.tensor([0, lt], dtype=torch.int32, device=kv_raw.device)
    kv = model.text_norm(kv_raw)
    cond = model.text_proj_for_sos((kv, cu, lt))
    kv_proj = model.text_proj_for_ca(kv)
    return cond, kv_proj


def pack_kv(kvs: Sequence[torch.Tensor]):
    lens = [int(t.shape[0]) for t in kvs]
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32,
                      device=kvs[0].device)
    return torch.cat(list(kvs), dim=0).contiguous(), cu, max(lens)


def bits_to_tokens(model, summed: torch.Tensor, size, up_mode: str) -> torch.Tensor:
    x = F.interpolate(summed, size=size, mode=up_mode)
    x = x.squeeze(-3)
    if model.apply_spatial_patchify:
        x = F.pixel_unshuffle(x, 2)
    x = x.reshape(*x.shape[:2], -1).permute(0, 2, 1)
    return model.word_embed(model.norm0_ve(x))


def _to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


# -----------------------------------------------------------------------------
# Infinity transformer forward (inference, KV cache over scales)
# -----------------------------------------------------------------------------
def _self_attention(sa, x, scale_schedule, rope_grid, si):
    """Standard Infinity self-attention with per-row KV cache over scales."""
    if sa.using_flash:
        raise RuntimeError('MLN mask analysis expects the non-flash attention layout')
    B, L, C = x.shape
    qkv = F.linear(
        input=x, weight=sa.mat_qkv.weight,
        bias=torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias)),
    ).view(B, L, 3, sa.num_heads, sa.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)       # [B,H,L,c]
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
                    attn_mask=None, dropout_p=0)
    oup = oup.transpose(1, 2).reshape(B, L, C)
    return sa.proj_drop(sa.proj(oup))


def ca_probs(blk, xn_row: torch.Tensor, kvp: torch.Tensor) -> torch.Tensor:
    """Raw cross-attention probabilities for one prompt row: [H, L, N_text]."""
    ca = blk.ca
    N = kvp.shape[0]
    with torch.autocast('cuda', enabled=False):
        k = F.linear(kvp.float(), weight=ca.mat_kv.weight[:ca.embed_dim].float()) \
            .view(N, ca.num_heads, ca.head_dim)
        L = xn_row.shape[1]
        q = F.linear(xn_row[0].float(), ca.mat_q.weight.float(), ca.mat_q.bias.float()) \
            .view(L, ca.num_heads, ca.head_dim)
        return torch.einsum('lhc,nhc->hln', q, k).mul(ca.scale).softmax(-1)


def _block_forward(blk, x, gss, scale_schedule, rope_grid, si, ca_fn):
    with torch.autocast('cuda', enabled=False):
        g = (blk.ada_gss + gss).float()
        gamma1, gamma2, scale1, scale2, shift1, shift2 = g.unbind(2)
    x_sa = blk.ln_wo_grad(x.float()) * scale1.add(1) + shift1
    x_sa = _self_attention(blk.sa, x_sa, scale_schedule, rope_grid, si)
    x = x + blk.drop_path(x_sa.float() * gamma1)
    xn = blk.ca_norm(x)
    ca_out = ca_fn(blk, xn)
    x = x + ca_out.float() * (blk.ca_gamma if torch.is_tensor(blk.ca_gamma) else blk.ca_gamma)
    x_ffn = blk.ln_wo_grad(x.float()) * scale2.add(1) + shift2
    x = x + blk.drop_path(blk.ffn(x_ffn).float() * gamma2)
    return x


def _forward_scale(model, stage, gss, scale_schedule, rope_grid, si,
                   packed_kv, kv_tgt, kv_src, capture_layers,
                   attn_src_acc, attn_tgt_acc, layer_count):
    """Run all transformer chunks at scale ``si``; optionally accumulate raw CA maps."""
    chunks = _chunks(model)
    layer_idx = 0
    for chunk_idx, chunk in enumerate(chunks):
        if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                or not model.add_lvl_embeding_only_first_block):
            stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
        for blk in chunk:
            def ca_fn(b, xn, _li=layer_idx):
                if _li in capture_layers:
                    a_t = ca_probs(b, xn[0:1], kv_tgt).mean(0)      # [L, N_tgt]
                    a_s = ca_probs(b, xn[1:2], kv_src).mean(0)      # [L, N_src]
                    attn_tgt_acc.add_(a_t)
                    attn_src_acc.add_(a_s)
                    layer_count[0] += 1
                return b.ca(xn, packed_kv).float()
            stage = _block_forward(blk, stage, gss, scale_schedule, rope_grid,
                                   si, ca_fn)
            layer_idx += 1
    return stage


def _add_bits(vae, bits, si, n_scales, vae_scale_schedule, up_mode,
              summed: Optional[torch.Tensor]) -> torch.Tensor:
    """Add the upsampled code residual of one scale to a running sum."""
    codes = vae.quantizer.lfq.indices_to_codes(bits, label_type='bit_label')
    if si != n_scales - 1:
        up = F.interpolate(codes, size=vae_scale_schedule[-1], mode=up_mode)
    else:
        up = codes
    return up if summed is None else summed + up


def _sample_bits(logits_row: torch.Tensor, pn_h: int, pn_w: int, n_bits: int,
                 tau: float, top_k: int, top_p: float, seed: int) -> torch.Tensor:
    """Sample binary bit labels for one prompt row from [1, L, 2*n_bits] logits."""
    z = logits_row.detach().float().mul(1.0 / max(float(tau), 1e-8)).reshape(1, -1, 2)
    rng = torch.Generator(device=z.device)
    rng.manual_seed(int(seed))
    idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
        z.clone(), top_k=int(top_k), top_p=float(top_p), rng=rng, num_samples=1
    )[:, :, 0]
    return idx.reshape(1, pn_h, pn_w, int(n_bits)).long()


# -----------------------------------------------------------------------------
# public API
# -----------------------------------------------------------------------------
@dataclass
class MLNMaskConfig:
    mode: str = 'last_scale'        # 'last_scale' | 'from_scale7'
    regen_start: int = 7            # 1-based first generated scale in from_scale7
    layer_start: int = 3            # 0-based inclusive transformer block
    layer_end: int = 15             # 0-based inclusive transformer block
    regen_tau: float = 0.5
    regen_top_k: int = 900
    regen_top_p: float = 0.97
    regen_seed: int = 0


@torch.no_grad()
def extract_last_scale_attention(model, vae, scale_schedule, vae_scale_schedule,
                                 src_bits, src_text_cond, tgt_text_cond,
                                 cfg: MLNMaskConfig):
    """Return raw final-scale per-prompt-token cross-attention maps.

    Returns dict with:
      attn_src: float32 [L, N_src]  raw CA probabilities, averaged over selected
                blocks (layer_start..layer_end inclusive) and heads
      attn_tgt: float32 [L, N_tgt]
      grid_h, grid_w: final-scale token grid
      mode, regen_start, layer_start, layer_end, layers_captured, read_scale
    """
    if cfg.mode not in ('last_scale', 'from_scale7'):
        raise ValueError("mode must be 'last_scale' or 'from_scale7'")
    if model.apply_spatial_patchify:
        raise NotImplementedError('from_scale7 / sampled regeneration currently supports '
                                  'apply_spatial_patchify=0 (Infinity-2B settings)')
    device = src_bits[0].device
    n_scales = len(scale_schedule)
    last_si = n_scales - 1
    pn_h = int(scale_schedule[last_si][1])
    pn_w = int(scale_schedule[last_si][2])

    l0 = max(0, int(cfg.layer_start))
    l1 = min(len([b for ch in _chunks(model) for b in ch]) - 1, int(cfg.layer_end))
    if l1 < l0:
        l0, l1 = 0, len([b for ch in _chunks(model) for b in ch]) - 1
    capture_layers = set(range(l0, l1 + 1))

    cond_tgt, kvp_tgt = encode_text(model, tgt_text_cond[0])
    cond_src, kvp_src = encode_text(model, src_text_cond[0])
    cond_tgt, cond_src = cond_tgt.float(), cond_src.float()
    kvp_tgt, kvp_src = kvp_tgt.float(), kvp_src.float()
    cond = torch.cat([cond_tgt, cond_src], dim=0)                 # [2,D]
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond.float()).float().contiguous()
    packed_kv = pack_kv([kvp_tgt, kvp_src])

    Nt, Ns = int(kvp_tgt.shape[0]), int(kvp_src.shape[0])
    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up

    regen_start = None
    if cfg.mode == 'from_scale7':
        regen_start = int(cfg.regen_start)
        if regen_start < 1:
            regen_start = 1
        if regen_start > n_scales + 1:
            regen_start = n_scales + 1
        regen_start_si = regen_start - 1                 # first generated scale (0-based)
    else:
        regen_start_si = n_scales                        # never sample

    attn_src_acc = torch.zeros(pn_h * pn_w, Ns, device=device, dtype=torch.float32)
    attn_tgt_acc = torch.zeros(pn_h * pn_w, Nt, device=device, dtype=torch.float32)
    layer_count = [0]
    summed_rows: List[Optional[torch.Tensor]] = [None, None]

    _reset_kv_cache(model, True)
    stage = cond.unsqueeze(1) + model.pos_start.expand(2, 1, -1)
    try:
        for si in range(n_scales):
            pn_h_s, pn_w_s = int(scale_schedule[si][1]), int(scale_schedule[si][2])
            _, vh, vw = vae_scale_schedule[si]
            stage = stage.float()
            capture = (si == last_si)
            stage = _forward_scale(
                model, stage, gss, scale_schedule, rope_grid, si,
                packed_kv, kvp_tgt, kvp_src, capture_layers if capture else set(),
                attn_src_acc if capture else torch.zeros(1, 1, device=device),
                attn_tgt_acc if capture else torch.zeros(1, 1, device=device),
                layer_count,
            )

            if si == last_si:
                break

            # Which bits feed the next scale?
            if si >= regen_start_si:
                logits_rows = model.get_logits(stage, cond).float()   # [2,L,2*n_bits]
                n_bits = int(logits_rows.shape[-1] // 2)
                row_bits = []
                for row in (0, 1):
                    # same RNG seed for both prompt rows at this scale (paired sampling)
                    b = _sample_bits(
                        logits_rows[row:row + 1], pn_h_s, pn_w_s, n_bits,
                        tau=cfg.regen_tau, top_k=cfg.regen_top_k,
                        top_p=cfg.regen_top_p, seed=int(cfg.regen_seed) + si,
                    )
                    row_bits.append(b.unsqueeze(1))               # [1,1,h,w,d]
            else:
                b_src = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
                row_bits = [b_src, b_src]

            next_tokens = []
            for row in (0, 1):
                summed_rows[row] = _add_bits(
                    vae, row_bits[row], si, n_scales, vae_scale_schedule, up_mode,
                    summed_rows[row])
                tok = bits_to_tokens(model, summed_rows[row],
                                     vae_scale_schedule[si + 1], up_mode)
                next_tokens.append(tok)
            stage = torch.cat(next_tokens, dim=0)                 # [2,1,D]
    finally:
        _reset_kv_cache(model, False)

    denom = float(max(layer_count[0], 1))
    attn_src = _to_np(attn_src_acc / denom)
    attn_tgt = _to_np(attn_tgt_acc / denom)
    return dict(
        attn_src=attn_src, attn_tgt=attn_tgt,
        grid_h=pn_h, grid_w=pn_w,
        mode=cfg.mode, regen_start=int(cfg.regen_start) if cfg.mode == 'from_scale7' else None,
        layer_start=int(l0), layer_end=int(l1),
        layers_captured=int(layer_count[0]),
        read_scale=int(last_si + 1),
    )
