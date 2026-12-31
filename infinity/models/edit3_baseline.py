"""
edit3 baseline: target-prompt edit stream + soft retain on the inverted source K/V + background blend.
Design and tweaks: docs/EDIT3_BASELINE.md

Batch rows (one image):
    row 0  E   edit stream, target prompt, starts from SOS(target)
    row 1  U   edit stream, null prompt (CFG partner of E: same input tokens, SOS(null))
    row 2  S   source stream = the "inversion": teacher-forced with the source image's own bit labels at every scale
               (VAE multi-scale quantisation, no sampling), prompt = null (IMBA has no source prompt), a class prompt
               ('A photo of a dog.', built by the runner from the object's head noun) or the target.
               Its only job is to fill each block's KV cache with the source K/V.

Every scale (all 13, nothing copied from the source):
    1. blocks: rows E/U/S in one batch. Self-attention: every row attends to its own KV cache (Infinity as usual);
       in addition, for retain blocks/scales, the queries of E (and U) INSIDE the mask attend to
           [ own K/V (all cached scales) ; source K/V (row S, all cached scales, optionally only inside M_0) ]
       in ONE softmax (soft retain). Both K sets carry RoPE at their own positions, so the source key at the query's
       position is the natural match.
    2. logits: CFG on E vs U (Infinity's add_cfg_on_logits), temperature, top-k/top-p, one sample.
    3. blend: the sampled residual is upsampled to the finest VAE grid and blended there with the source residual,
       m = area fraction of M: outside the mask the running sum is exactly the source's.
    4. next input: rows E/U <- the edited running sum, row S <- the source running sum.

With retain=False and blend=False this is Infinity's autoregressive_infer_cfg (cfg_insertion_layer=0) on the
target prompt (rows E/U identical, one sample per scale in the same order), up to the fused-norm numerics of
the original blocks: a check that the re-implemented blocks are right (variant t2i in tools/run_edit3_baseline.py).
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as sdpa

from infinity.models.basic import apply_rotary_emb
from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_
from infinity.models.cpam_editor import _encode_text, _pack, _bits_to_tokens, ca_probs, token_maps
from infinity.models.edit4_guide import Guide, bit_disagreement, guide_bits, mix_guide, veto_bits

ROW_E, ROW_U, ROW_S = 0, 1, 2


@dataclass
class BaselineConfig:
    cfg: Union[float, Sequence[float]] = 3.0       # CFG scale (one value or one per scale)
    tau: Union[float, Sequence[float]] = 1.0       # temperature (one value or one per scale)
    top_k: int = 900
    top_p: float = 0.97
    seed: Optional[int] = 0
    blend: bool = True                  # background blend with the source on the finest grid, every scale
    keep_scales: int = 0                # the first keep_scales scales are copied from the source, everywhere
    # Partial copy of the scale right after the kept ones (keep_scales=2: scale 3, 4x4). 0 = free, 1 = full copy.
    #   'bits'  of the sampled bits that differ from the source, the fraction src_mix the prompt opposes least goes back
    #   'lerp'  residual = src_mix * source + (1 - src_mix) * sampled
    src_mix: float = 0.0
    src_mix_mode: str = 'bits'
    # ---- soft retain
    retain: bool = True
    retain_scales: Optional[Sequence[Tuple[int, int]]] = None   # zero-based inclusive bands; None = every scale
    retain_layers: Optional[Sequence[Tuple[int, int]]] = None   # block bands (0..depth-1); None = every block
    src_keys: str = 'all'               # source keys: 'all' positions | 'object' (inside M_0, SOS kept)
    src_logit: float = 0.0              # added to the logits of the source keys (log weight; 0 = plain concat)
    retain_rows: str = 'eu'             # 'eu': E and U retain (CFG sees the same source) | 'e': E only
    src_prompt: str = 'null'            # prompt of the source row S: 'null' | 'class' (src_text_cond) | 'target'
    # Where the retain queries look for their match (default: source keys keep their own positions, no exclusion):
    #   src_box / dst_box (y0, x0, y1, x1 in image fractions): source keys get the RoPE position they have after the
    #   affine map src_box -> dst_box (old object box -> new object box), rounded to their own scale's grid
    #   src_exclude r > 0: a query ignores source keys within r (image fraction, plus half a key cell) of it
    src_box: Optional[Tuple[float, float, float, float]] = None
    dst_box: Optional[Tuple[float, float, float, float]] = None
    src_exclude: float = 0.0
    # ---- mask -> tokens (on each scale's own grid)
    q_thresh: float = 0.0               # query retains if area fraction of M > q_thresh
    k_thresh: float = 0.5               # src_keys='object': source key used if area fraction of M_0 > k_thresh
    log_src_mass: bool = True           # log the softmax mass that retain queries put on source keys (sampled)


def _per_scale(v, n) -> List[float]:
    if isinstance(v, (int, float)):
        return [float(v)] * n
    v = [float(x) for x in v]
    if len(v) == 1:
        return v * n
    assert len(v) >= n, f'need {n} values, got {len(v)}'
    return v[:n]


def _in_bands(i: int, bands) -> bool:
    return bands is None or any(lo <= i <= hi for lo, hi in bands)


def _frac(m: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Area fraction of a [H, W] mask on an h x w grid."""
    return F.interpolate(m.float()[None, None], size=(h, w), mode='area')[0, 0]


class _State:
    """What the re-implemented blocks need during one scale."""

    def __init__(self, cfg: BaselineConfig, scale_schedule, rope, gss, ca_kv):
        self.cfg = cfg
        self.scale_schedule = scale_schedule
        self.rope = rope
        self.gss = gss                  # [3, 1, 6, C]
        self.ca_kv = ca_kv              # packed text K/V for rows (E, U, S)
        self.rows = slice(0, 2) if cfg.retain_rows == 'eu' else slice(0, 1)
        self.si = 0
        self.retain_scale = False
        self.q_idx = None               # [n] retain query positions of this scale
        self.key_mask = None            # [N_cached] bool over row S's cache, or None = every key
        self.mass_sum, self.mass_cnt = 0.0, 0
        self.src_rot = None             # (cos, sin) [N_cached, c/2]: moves the source keys' RoPE to mapped positions
        self.src_near = None            # [n, N_cached] bool: source keys a query must ignore
        self.own_mask = None            # [N_cached] bool: own keys that retain queries may read, or None = all
        self.ca = None                  # cross-attention cue: dict(kv, ids, layers=(lo, hi), sum, cnt), or None
        self.ca_probe = None            # read-only hook at every cross-attention, or None

    def retain_active(self, layer_idx: int) -> bool:
        return self.retain_scale and self.q_idx.numel() > 0 and _in_bands(layer_idx, self.cfg.retain_layers)


def _centres(h: int, w: int, device) -> torch.Tensor:
    """[h*w, 2] token centres (y, x) in image fractions."""
    y, x = torch.meshgrid((torch.arange(h, device=device) + 0.5) / h, (torch.arange(w, device=device) + 0.5) / w,
                          indexing='ij')
    return torch.stack((y.flatten(), x.flatten()), -1)


def _source_positions(st: _State, device):
    """st.src_rot / st.src_near for the source keys of scales 0..st.si."""
    cfg, ss = st.cfg, st.scale_schedule[:st.si + 1]
    st.src_rot = st.src_near = None
    if cfg.src_box is not None and cfg.dst_box is not None:
        a, b = (torch.tensor(v, device=device, dtype=torch.float32) for v in (cfg.src_box, cfg.dst_box))
        new, start = [], 0
        for _, h, w in ss:
            p = (_centres(h, w, device) - a[:2]) / (a[2:] - a[:2]).clamp_min(1e-6) * (b[2:] - b[:2]) + b[:2]
            iy, ix = (p[:, 0] * h).floor().long().clamp(0, h - 1), (p[:, 1] * w).floor().long().clamp(0, w - 1)
            new.append(start + iy * w + ix)
            start += h * w
        g = st.rope[str(tuple(st.scale_schedule))].to(device)[:, 0, 0, 0].float()             # [2, N, c/2] cos, sin
        (c0, s0), (c1, s1) = g[:, :start], g[:, torch.cat(new)]
        st.src_rot = (c1 * c0 + s1 * s0, s1 * c0 - c1 * s0)                                    # rotate by new - old
    if cfg.src_exclude > 0:
        q = _centres(*ss[-1][1:], device)[st.q_idx]
        near = [(q[:, None] - _centres(h, w, device)[None]).abs().amax(-1) <= cfg.src_exclude + 0.5 / max(h, w)
                for _, h, w in ss]
        st.src_near = torch.cat(near, 1)
        st.src_near[:, 0] = False                                                              # SOS stays


def _log_src_mass(st: _State, qs, k_own, k_src, scale, n_sample: int = 128):
    """Mean softmax mass on the source keys, row E, heads averaged, over <= n_sample evenly spaced retain queries."""
    n = qs.shape[2]
    sel = torch.linspace(0, n - 1, min(n, n_sample), device=qs.device).long()
    with torch.autocast('cuda', enabled=False):
        q = qs[:1, :, sel].float()
        lo = q @ k_own[:1].float().transpose(-1, -2) * scale
        ls = q @ k_src.float().transpose(-1, -2) * scale + st.cfg.src_logit
        p = torch.cat((lo, ls), -1).softmax(-1)
        st.mass_sum += float(p[..., lo.shape[-1]:].sum(-1).mean())
    st.mass_cnt += 1


def _self_attention(sa, x: torch.Tensor, st: _State, layer_idx: int) -> torch.Tensor:
    """SelfAttention.forward (inference, KV cache) + soft retain for the edit rows."""
    assert not sa.using_flash, 'expects the non-flash self-attention layout (customized_flash_attn=False)'
    B, L, C = x.shape
    qkv = F.linear(x, weight=sa.mat_qkv.weight, bias=torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias)))
    q, k, v = qkv.view(B, L, 3, sa.num_heads, sa.head_dim).permute(2, 0, 3, 1, 4).unbind(dim=0)   # [B, H, L, c]
    if sa.cos_attn:
        q = F.normalize(q, dim=-1, eps=1e-12).mul(sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()).contiguous()
        k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
        v = v.contiguous()
    else:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    q, k = apply_rotary_emb(q, k, st.scale_schedule, st.rope, sa.pad_to_multiplier, sa.rope2d_normalized_by_hw, st.si)
    if sa.cached_k is None:
        sa.cached_k, sa.cached_v = k, v
    else:
        k = sa.cached_k = torch.cat((sa.cached_k, k), dim=2)
        v = sa.cached_v = torch.cat((sa.cached_v, v), dim=2)

    out = sdpa(q, k, v, scale=sa.scale)                                  # own K/V, every row

    if st.retain_active(layer_idx):
        rows, qi = st.rows, st.q_idx
        qs = q[rows][:, :, qi]                                           # [r, H, n, c]
        k_src, v_src = k[ROW_S:ROW_S + 1], v[ROW_S:ROW_S + 1]
        if st.src_rot is not None:
            (cr, sr), kk = st.src_rot, k_src.float().unflatten(-1, (-1, 2))
            k_src = torch.stack((cr * kk[..., 0] - sr * kk[..., 1], sr * kk[..., 0] + cr * kk[..., 1]),
                                -1).flatten(-2).to(k_src.dtype)
        if st.key_mask is not None:
            k_src, v_src = k_src[:, :, st.key_mask], v_src[:, :, st.key_mask]
        r = qs.shape[0]
        k_own, v_own = k[rows], v[rows]
        if st.own_mask is not None:
            k_own, v_own = k_own[:, :, st.own_mask], v_own[:, :, st.own_mask]
        ks = torch.cat((k_own, k_src.expand(r, -1, -1, -1)), dim=2)
        vs = torch.cat((v_own, v_src.expand(r, -1, -1, -1)), dim=2)
        bias = None
        if st.cfg.src_logit != 0.0:
            bias = torch.cat((torch.zeros(k_own.shape[2], device=qs.device, dtype=qs.dtype),
                              torch.full((k_src.shape[2],), st.cfg.src_logit, device=qs.device, dtype=qs.dtype)))
            bias = bias.view(1, -1)
        if st.src_near is not None:
            near = st.src_near if st.key_mask is None else st.src_near[:, st.key_mask]
            full = torch.zeros(qs.shape[2], ks.shape[2], device=qs.device, dtype=qs.dtype)
            full = full if bias is None else full + bias
            full[:, k_own.shape[2]:].masked_fill_(near, float('-inf'))
            bias = full
        out[rows, :, qi] = sdpa(qs, ks, vs, attn_mask=bias, scale=sa.scale).to(out.dtype)
        if st.cfg.log_src_mass:
            _log_src_mass(st, qs, k_own, k_src, sa.scale)

    out = out.transpose(1, 2).reshape(B, L, C)
    return sa.proj_drop(sa.proj(out))


def _block(blk, x: torch.Tensor, st: _State, layer_idx: int) -> torch.Tensor:
    """CrossAttnBlock.forward (inference) with the self-attention above; each row keeps its own prompt."""
    assert blk.shared_aln, 'expects shared_aln=True (Infinity default)'
    with torch.autocast('cuda', enabled=False):
        gamma1, gamma2, scale1, scale2, shift1, shift2 = (blk.ada_gss + st.gss).float().unbind(2)   # each [3, 1, C]
    x_sa = blk.ln_wo_grad(x.float()).mul(scale1.add(1)).add_(shift1)
    x_sa = _self_attention(blk.sa, x_sa, st, layer_idx)
    x = x + blk.drop_path(x_sa.float().mul(gamma1))
    x_ca = blk.ca_norm(x)
    if st.ca_probe is not None:
        st.ca_probe(st.si, layer_idx, blk, x_ca)
    if st.ca is not None and st.ca['layers'][0] <= layer_idx <= st.ca['layers'][1]:
        a = token_maps(ca_probs(blk, x_ca[:1], st.ca['kv']), st.ca['ids']).mean(0)               # [L]
        st.ca['sum'], st.ca['cnt'] = st.ca['sum'] + a, st.ca['cnt'] + 1
    x = x + blk.ca(x_ca, st.ca_kv).float().mul_(blk.ca_gamma)
    x_ffn = blk.ln_wo_grad(x.float()).mul(scale2.add(1)).add_(shift2)
    return x + blk.drop_path(blk.ffn(x_ffn).float().mul(gamma2))


@torch.no_grad()
def baseline_edit(model, vae, scale_schedule: List[Tuple[int, int, int]], src_bits: List[torch.Tensor],
                  tgt_text_cond, mask_hw: torch.Tensor, cfg: BaselineConfig, src_text_cond=None,
                  blend_hw: Optional[torch.Tensor] = None, ca_token_ids: Optional[Sequence[int]] = None,
                  ca_layers: Tuple[int, int] = (8, 23), q_hw: Optional[torch.Tensor] = None,
                  record_scales: Sequence[int] = (), guide: Optional[Guide] = None, ca_probe=None,
                  last_scale: Optional[int] = None) -> dict:
    """
    :param scale_schedule: [(1, h_i, w_i)] Infinity token grids
    :param src_bits: vae.encode(...)[3], source bit labels per scale (VAE grid)
    :param tgt_text_cond: encode_prompt(target_text) (batch of 1)
    :param mask_hw: [H, W] {0,1} edit mask M on the pixel grid of the encoded image
    :param blend_hw: [H, W] {0,1} region the edit may change (background blend); None = mask_hw. Retain queries and
        source keys always use mask_hw
    :param src_text_cond: encode_prompt(source prompt), needed for cfg.src_prompt='class'
    :param q_hw: [H, W] {0,1} region whose queries retain (e.g. the new object); None = mask_hw
    :param ca_token_ids: text tokens of the object; row E's cross-attention maps to them are returned per scale
        (token_maps: each head and token normalised over positions, mean over blocks ca_layers, inclusive)
    :param record_scales: 0-based scales whose prediction is returned in records (the output image does not change):
        dict(si, hw, z_tgt, z_null: log-odds of bit = 1 before CFG and temperature [L, d'], cfg, sum: running sum
        before this scale on the finest grid, None at scale 0)
    :param guide: pull the object's bits towards a guide image at guide.weights' scales (edit4_guide.py); None = off
    :param ca_probe: read-only hook, called as (0-based scale, block, blk, cross-attention input of rows E, U, S)
    :param last_scale: stop after this 0-based scale (when only records are needed); None = all scales
    :return: dict(codes: the blended residual of every scale on the finest grid; ca_maps: [h, w] per scale or [];
        edited, recon: uint8 HxWx3; src_mass: per-scale mean mass on source keys (NaN = no retain);
        guide_diff: per scale, share of the guide's bits that differ from the sampled ones, NaN = not guided)
    """
    if cfg.src_keys not in ('all', 'object'):
        raise ValueError("src_keys must be 'all' or 'object'")
    if cfg.retain_rows not in ('eu', 'e') or cfg.src_prompt not in ('null', 'class', 'target'):
        raise ValueError("retain_rows must be 'eu'|'e', src_prompt 'null'|'class'|'target'")
    if cfg.src_prompt == 'class' and src_text_cond is None:
        raise ValueError("src_prompt='class' needs src_text_cond")
    device = mask_hw.device
    n = len(scale_schedule)
    if guide is not None:
        if min(guide.weights) < max(1, cfg.keep_scales) or max(guide.weights) >= n:
            raise ValueError('guided scales must come after the kept scales (and after scale 1)')
        if cfg.src_mix > 0 and cfg.src_mix_mode == 'bits' and cfg.keep_scales in guide.weights:
            raise ValueError("a guide on the src_mix scale needs src_mix_mode='lerp'")
    up_mode = vae.quantizer.z_interplote_up
    vae_ss = ([(t, 2 * h, 2 * w) for t, h, w in scale_schedule] if model.apply_spatial_patchify
              else list(scale_schedule))
    _, fh, fw = vae_ss[-1]
    cfg_list, tau_list = _per_scale(cfg.cfg, n), _per_scale(cfg.tau, n)

    # ---- text: target and Infinity's null (cfg_uncond cut to the target's length)
    kv_tgt_raw, lens = tgt_text_cond[0], tgt_text_cond[1]
    assert len(lens) == 1, 'one prompt at a time'
    lt = int(lens[0])
    kv_null_raw = model.cfg_uncond[:lt].to(device=kv_tgt_raw.device, dtype=kv_tgt_raw.dtype)
    cond_tgt, kvp_tgt = _encode_text(model, kv_tgt_raw)
    cond_null, kvp_null = _encode_text(model, kv_null_raw)
    if cfg.src_prompt == 'class':                                 # own length: _pack handles mixed lengths
        assert len(src_text_cond[1]) == 1, 'one source prompt at a time'
        cond_src, kvp_src = _encode_text(model, src_text_cond[0])
    elif cfg.src_prompt == 'target':
        cond_src, kvp_src = cond_tgt, kvp_tgt
    else:
        cond_src, kvp_src = cond_null, kvp_null
    cond = torch.cat((cond_tgt, cond_null, cond_src), dim=0).float()                          # rows E, U, S
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond).float().contiguous()                                    # [3, 1, 6, C]
    ca_kv = _pack([kvp_tgt, kvp_null, kvp_src])
    st = _State(cfg, scale_schedule, model.rope2d_freqs_grid, gss, ca_kv)
    st.ca_probe = ca_probe

    rng = None
    if cfg.seed is not None:
        model.rng.manual_seed(cfg.seed)
        rng = model.rng
    chunks = [list(c.module) for c in model.block_chunks] if model.num_block_chunks > 1 else [list(model.blocks)]
    m_blend = _frac(mask_hw if blend_hw is None else blend_hw, fh, fw).view(1, 1, 1, fh, fw)
    k_obj = []                                                    # per scale: source token inside M_0
    src_mass, all_codes, ca_maps, records, guide_diff = [], [], [], [], []
    if ca_token_ids:
        st.ca = dict(kv=kvp_tgt, ids=list(ca_token_ids), layers=ca_layers, sum=0.0, cnt=0)

    last = cond.unsqueeze(1) + model.pos_start.expand(3, 1, -1)   # SOS: E <- target, U <- null, S <- its prompt
    summed_e = summed_s = None
    for b in model.unregistered_blocks:
        b.sa.kv_caching(True)
    try:
        for si, (_, h, w) in enumerate(scale_schedule):
            st.si = si
            st.retain_scale = cfg.retain and _in_bands(si, cfg.retain_scales)
            st.q_idx = (_frac(mask_hw if q_hw is None else q_hw, h, w).flatten() > cfg.q_thresh).nonzero(as_tuple=True)[0]
            k_obj.append(_frac(mask_hw, h, w).flatten() > cfg.k_thresh)
            st.key_mask = None
            if cfg.src_keys == 'object':
                st.key_mask = torch.cat(k_obj)
                st.key_mask[0] = True                             # SOS
            st.src_rot = st.src_near = None
            if st.retain_scale and st.q_idx.numel() > 0:
                _source_positions(st, device)
            st.mass_sum, st.mass_cnt = 0.0, 0

            layer_idx = 0
            for ci, chunk in enumerate(chunks):
                if ci == 0 or not model.add_lvl_embeding_only_first_block:
                    last = model.add_lvl_embeding(last, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    last = _block(blk, last, st, layer_idx)
                    layer_idx += 1
            if st.ca is not None:
                ca_maps.append((st.ca['sum'] / max(st.ca['cnt'], 1)).view(h, w))
                st.ca['sum'], st.ca['cnt'] = 0.0, 0
            src_mass.append(st.mass_sum / st.mass_cnt if st.mass_cnt else float('nan'))

            # ---- CFG on logits (rows E, U), temperature, one sample
            logits = model.get_logits(last[:2], cond[:2]).float().mul(1 / tau_list[si])         # [2, L, V]
            wc = cfg_list[si]
            z_veto = None
            if guide is not None and guide.veto is not None and si in guide.weights:
                assert not model.apply_spatial_patchify, 'veto: 2B layout only'
                z_veto = (logits[ROW_E] * tau_list[si]).reshape(1, 1, h, w, -1, 2)
                z_veto = z_veto[..., 1] - z_veto[..., 0]
            if si in record_scales:
                z = (logits * tau_list[si]).reshape(2, h * w, -1, 2)
                z = z[..., 1] - z[..., 0]
                records.append(dict(si=si, hw=(h, w), z_tgt=z[ROW_E], z_null=z[ROW_U], cfg=wc, sum=summed_e))
            logits = wc * logits[ROW_E:ROW_E + 1] + (1 - wc) * logits[ROW_U:ROW_U + 1]
            mix_here = cfg.src_mix > 0 and si == cfg.keep_scales
            raw = logits.reshape(1, h, w, -1, 2).clone() if mix_here and cfg.src_mix_mode == 'bits' else None
            idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits.reshape(1, -1, 2), rng=rng, top_k=cfg.top_k, top_p=cfg.top_p, num_samples=1)[:, :, 0]
            idx = idx.reshape(1, h, w, -1)
            if raw is not None:
                assert not model.apply_spatial_patchify, 'src_mix bits: 2B layout only'
                src = src_bits[si].to(device).reshape(idx.shape).long()
                against = raw.gather(-1, (1 - src)[..., None])[..., 0] - raw.gather(-1, src[..., None])[..., 0]
                inside = (_frac(mask_hw if blend_hw is None else blend_hw, h, w) > 0)[None, ..., None]
                diff = (idx != src) & inside
                if bool(diff.any()):
                    lim = torch.quantile(against[diff].float(), min(cfg.src_mix, 1.0))
                    idx = torch.where(diff & (against <= lim), src.to(idx.dtype), idx)
            if model.apply_spatial_patchify:
                idx = F.pixel_shuffle(idx.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)           # [1, 2h, 2w, d]
            bits_e = idx.unsqueeze(1)                                                           # [1, 1, h', w', d]
            bits_s = src_bits[si].to(device).reshape(bits_e.shape).to(bits_e.dtype)

            # ---- residuals on the finest grid; blend with the source outside the mask
            codes_e = vae.quantizer.lfq.indices_to_codes(bits_e, label_type='bit_label')       # [1, d, 1, h', w']
            codes_s = vae.quantizer.lfq.indices_to_codes(bits_s, label_type='bit_label')
            if si != n - 1:
                codes_e = F.interpolate(codes_e, size=vae_ss[-1], mode=up_mode)
                codes_s = F.interpolate(codes_s, size=vae_ss[-1], mode=up_mode)
            sampled = codes_e
            if mix_here and cfg.src_mix_mode == 'lerp':
                codes_e = cfg.src_mix * codes_s + (1 - cfg.src_mix) * codes_e
            guide_diff.append(float('nan'))
            if guide is not None and si in guide.weights:
                bits_g = guide_bits(guide, summed_e, vae_ss[si]).to(bits_e.dtype)
                if z_veto is not None:
                    bits_g = veto_bits(bits_g, bits_e, z_veto, guide.veto, guide.trust)
                codes_g = vae.quantizer.lfq.indices_to_codes(bits_g, label_type='bit_label')
                if si != n - 1:
                    codes_g = F.interpolate(codes_g, size=vae_ss[-1], mode=up_mode)
                codes_e = mix_guide(codes_e, sampled, codes_g, guide, si)
                guide_diff[-1] = bit_disagreement(bits_g, bits_e, guide)
            if si < cfg.keep_scales:
                codes_e = codes_s
            elif cfg.blend:
                m = m_blend.to(codes_e.dtype)
                codes_e = m * codes_e + (1 - m) * codes_s
            all_codes.append(codes_e)
            summed_e = codes_e if summed_e is None else summed_e + codes_e
            summed_s = codes_s if summed_s is None else summed_s + codes_s
            if si == last_scale:
                break
            if si != n - 1:
                tok_e = _bits_to_tokens(model, summed_e, vae_ss[si + 1], up_mode)
                tok_s = _bits_to_tokens(model, summed_s, vae_ss[si + 1], up_mode)
                last = torch.cat((tok_e, tok_e, tok_s), dim=0)
    finally:
        for b in model.unregistered_blocks:
            b.sa.kv_caching(False)

    def _decode(summed):
        img = (vae.decode(summed.squeeze(-3)) + 1) / 2                                          # [1, 3, H, W] RGB
        return img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()

    return dict(edited=_decode(summed_e), recon=_decode(summed_s), src_mass=src_mass, codes=all_codes,
                ca_maps=ca_maps, records=records, guide_diff=guide_diff)
