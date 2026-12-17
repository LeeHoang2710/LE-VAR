"""Faithful adaptation of AREdit (Training-Free Text-Guided Image Editing with Visual Autoregressive
Model, ICCV 2025) to our inputs: source image, source mask, target prompt.

Core AREdit pieces implemented here:
  * source cache pass: teacher-force the source image bits through the Infinity transformer under the
    source prompt and cache per-bit source probabilities P_k and (optional) cross-attention maps W_k;
  * first ``gamma`` scales reuse the cached source bits exactly (layout/fidelity knob);
  * for k > gamma, sample target bits from the target prompt and compute the per-position, per-bit
    probability-drop mask M_k = (P_k[R_k] - P_k^tgt[R_k]) > tau;
  * bit re-assembly R_k^tgt = M_k ? R'_k : R_k;
  * optional attention control: re-use cached source cross-attention maps for prompt tokens aligned
    between source and target prompts at early scales (resolution <= attention_control_max_res).

Because our dataset has no source prompt, a neutral source prompt is derived from the target prompt
(its action words removed) unless ``source_prompt`` is supplied explicitly.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union
import difflib
import re

import numpy as np
import torch
import torch.nn.functional as F

from infinity.models.cpam_editor import (
    _encode_text, _pack, _bits_to_tokens, _src_token_bits, _to_np,
    ca_probs, edited_self_attention, dilate_mask, head_word,
)
from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_


@dataclass
class AREditConfig:
    gamma: int = 3                    # number of coarse scales (1-based count) reused exactly from source
    tau_drop: float = 0.2             # AREdit probability drop threshold tau
    cfg: Union[float, Sequence[float]] = 4.0   # Infinity CFG scale (1.0 = no CFG); scalar or per-scale
    tau_temp: Union[float, Sequence[float]] = 0.5  # sampling temperature; scalar or per-scale
    top_k: int = 900
    top_p: float = 0.97
    seed: Optional[int] = 0
    # Our input mask: AREdit multiplies its bit mask by a user spatial mask.
    #   'bound' : dilated source mask (default; leaves room for pose change)
    #   'given' : the raw input object mask (strict AREdit user-mask behavior)
    #   'none'  : no spatial gating
    mask_mode: str = 'bound'
    mask_bound: float = 0.3           # dilation scale for mask_mode='bound': kernel = scale*sqrt(area)
    attention_control: bool = False
    attention_control_max_res: int = 16   # apply cached source CA maps when max(h,w) <= this
    source_prompt_mode: str = 'null'      # 'null' | 'neutral' | 'target'


class _SelfCtx:
    """Minimal context expected by cpam_editor.edited_self_attention when no retain/routing is active."""
    def __init__(self, scale_schedule, rope_grid):
        self.scale_schedule = scale_schedule
        self.rope2d_freqs_grid = rope_grid
        self.si = 0
        self.cfg = type('C', (), dict(
            route=False, retain_object=False, retain_src_rope=True, retain_src_pos='same',
            vacate_bg_kv=False, retain_bg_kv=False,
        ))()
        empty = torch.empty(0, dtype=torch.long)
        self.masks = type('M', (), dict(q_fg_idx=empty, q_bg_idx=empty, q_vac_idx=empty))()


def derive_neutral_source_prompt(target_text: str, object_prompt: Optional[str] = None) -> str:
    """Build a source-like prompt by stripping the target action/state words from object_prompt.

    Examples: 'a sitting dog' -> 'A photo of a dog.'
              'a teddy bear' -> 'A photo of a teddy bear.'
              'A person' with target 'A person clapping their hands.' -> 'A photo of a person.'
    """
    from infinity.models.cpam_editor import extract_action_words, _norm_word
    actions = set(extract_action_words(target_text, object_prompt))
    src = object_prompt if object_prompt else target_text
    raw_words = [w.strip('.,!?;:"\'()[]{}') for w in src.split()]
    raw_words = [w for w in raw_words if w]
    # truncate at common spatial/relational prepositions that describe the target pose/state
    cut_words = {'with', 'in', 'on', 'to', 'at', 'from', 'behind', 'facing', 'under', 'holding',
                 'wearing', 'near', 'by', 'over', 'next', 'inside', 'outside', 'hits', 'sawed'}
    number_words = {'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'}
    articles = {'a', 'an', 'the'}
    lower = [_norm_word(w) for w in raw_words]
    # drop action words; if an action word appears inside object_prompt, keep the noun phrase before it
    # when that prefix contains a content word, otherwise drop action words and continue.
    cut_idx = None
    for i, w in enumerate(lower):
        if w in actions or w in cut_words:
            cut_idx = i
            break
    if cut_idx is not None:
        prefix = [w for w in raw_words[:cut_idx]
                  if _norm_word(w) not in articles and _norm_word(w) not in number_words]
        if prefix:
            words = raw_words[:cut_idx]
        else:
            words = [w for w in raw_words if _norm_word(w) not in actions]
    else:
        words = [w for w in raw_words if _norm_word(w) not in actions]
    words = [w for w in words if w and _norm_word(w) not in articles]
    if not words:
        hw = head_word(object_prompt or target_text)
        words = [hw]
    if _norm_word(words[0]) in number_words:
        words[0] = words[0].lower()
        return 'A photo of ' + ' '.join(words) + '.'
    phrase = ' '.join(words)
    article = 'an' if phrase[:1].lower() in 'aeiou' else 'a'
    return f'A photo of {article} {phrase}.'


def align_prompt_tokens(source_ids: Sequence[int], target_ids: Sequence[int]) -> Dict[int, int]:
    """Prompt-to-Prompt style alignment A: target token index -> source token index for shared tokens."""
    sm = difflib.SequenceMatcher(a=list(source_ids), b=list(target_ids), autojunk=False)
    mapping: Dict[int, int] = {}
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            mapping[block.b + k] = block.a + k
    return mapping


def _per_scale(v, n: int) -> List[float]:
    if isinstance(v, (list, tuple)):
        vals = [float(x) for x in v]
        if len(vals) < n:
            vals = vals + [vals[-1]] * (n - len(vals))
        return vals[:n]
    return [float(v)] * n


def _frac_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(mask.float()[None, None], size=(h, w), mode='area')[0, 0]


def _allowed_mask(mask_hw: torch.Tensor, cfg: AREditConfig) -> torch.Tensor:
    """Pixel-grid boolean region where AREdit is allowed to edit (source bits kept outside)."""
    if cfg.mask_mode == 'none':
        return torch.ones_like(mask_hw, dtype=torch.bool)
    if cfg.mask_mode == 'given':
        return mask_hw > 0.5
    if cfg.mask_mode == 'bound':
        return dilate_mask(mask_hw, cfg.mask_bound).clamp(0, 1) > 0.5
    raise ValueError(f"unknown mask_mode: {cfg.mask_mode}")


def _chunks(model):
    if model.num_block_chunks > 1:
        return [list(c.module) for c in model.block_chunks]
    return [list(model.blocks)]


def _reset_kv_cache(model, enable=True):
    for b in model.unregistered_blocks:
        b.sa.kv_caching(enable)


def _block_forward(blk, x, gss, scale_schedule, rope_grid, si, self_ctx, layer_idx, ca_fn):
    """One Infinity CrossAttnBlock forward for AREdit (per-row AdaLN, std self/cross attention)."""
    with torch.autocast('cuda', enabled=False):
        g = (blk.ada_gss + gss).float()
        gamma1, gamma2, scale1, scale2, shift1, shift2 = g.unbind(2)
    x_sa = blk.ln_wo_grad(x.float()) * scale1.add(1) + shift1
    x_sa = edited_self_attention(blk.sa, x_sa, self_ctx, layer_idx)
    x = x + blk.drop_path(x_sa.float() * gamma1)
    xn = blk.ca_norm(x)
    ca_out = ca_fn(blk, xn)
    x = x + ca_out.float() * (blk.ca_gamma if torch.is_tensor(blk.ca_gamma) else blk.ca_gamma)
    x_ffn = blk.ln_wo_grad(x.float()) * scale2.add(1) + shift2
    x = x + blk.drop_path(blk.ffn(x_ffn).float() * gamma2)
    return x


def _controlled_ca_forward(ca, xn, kvp, src_map: Optional[np.ndarray],
                           align: Optional[Dict[int, int]]):
    """Cross-attention for one row, optionally replacing shared-token attention columns with cached
    source maps (Prompt-to-Prompt / AREdit attention control). xn [1,L,C], kvp [N,D]."""
    with torch.autocast('cuda', enabled=False):
        L = xn.shape[1]
        N = kvp.shape[0]
        H, c = ca.num_heads, ca.head_dim
        q = F.linear(xn[0].float(), ca.mat_q.weight.float(), ca.mat_q.bias.float()).view(L, H, c)
        k = F.linear(kvp.float(), ca.mat_kv.weight[:ca.embed_dim].float()).view(N, H, c)
        v = F.linear(kvp.float(), ca.mat_kv.weight[ca.embed_dim:].float(), ca.v_bias.float()).view(N, H, c)
        probs = torch.einsum('lhc,nhc->hln', q, k).mul(ca.scale).softmax(-1)     # [H,L,N]
        if src_map is not None and align:
            t_idx = sorted(j for j in align if 0 <= j < N)
            s_idx = [align[j] for j in t_idx if 0 <= align[j] < src_map.shape[-1]]
            t_idx = [j for j in t_idx if 0 <= align[j] < src_map.shape[-1]]
            if t_idx and s_idx:
                tiles = torch.as_tensor(src_map, device=probs.device, dtype=probs.dtype)[:, :, s_idx]
                if tiles.shape[1] == probs.shape[1]:
                    probs[:, :, t_idx] = tiles
                    probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)
        out = torch.einsum('hln,nhc->lhc', probs, v).reshape(L, H * c)
        out = F.linear(out.float(), ca.proj.weight.float(), ca.proj.bias.float())
    return out.unsqueeze(0)


@torch.no_grad()
def build_source_cache(model, vae, scale_schedule, vae_scale_schedule, src_bits, src_kv_raw,
                       device, capture_attn: bool = False, attn_max_res: int = 16):
    """AREdit Alg. 1 cache pass: teacher-force source bits under the source reference prompt.

    src_kv_raw is either the encoded source prompt features, or the model's null prompt features
    (IMBA-only mode: source image + mask + target prompt, no separate source text).
    """
    cond_src, kvp_src = _encode_text(model, src_kv_raw)
    with torch.autocast('cuda', enabled=False):
        gss_src = model.shared_ada_lin(cond_src.float()).float().contiguous()   # [1,1,6,C]
    kvp_src = kvp_src.float()
    packed_src = _pack([kvp_src])
    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up
    self_ctx = _SelfCtx(scale_schedule, rope_grid)
    chunks = _chunks(model)
    _reset_kv_cache(model, True)
    stage = cond_src.unsqueeze(1) + model.pos_start.expand(1, 1, -1)
    summed_src = None
    p_src_list: List[torch.Tensor] = []
    src_tok_list: List[torch.Tensor] = []
    attn_maps: Dict[int, Dict[int, np.ndarray]] = {}
    n = len(scale_schedule)
    try:
        for si, pn in enumerate(scale_schedule):
            _, vh, vw = vae_scale_schedule[si]
            self_ctx.si = si
            stage = stage.float()
            layer_idx = 0
            for chunk_idx, chunk in enumerate(chunks):
                if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                        or not model.add_lvl_embeding_only_first_block):
                    stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    def ca_fn(b, xn, _si=si, _li=layer_idx):
                        if capture_attn and max(pn[1], pn[2]) <= attn_max_res:
                            attn = ca_probs(b, xn[:1], kvp_src)
                            attn_maps.setdefault(_si, {})[_li] = attn.detach().float().cpu().numpy()
                        return b.ca(xn, packed_src).float()
                    stage = _block_forward(blk, stage, gss_src, scale_schedule, rope_grid, si,
                                           self_ctx, layer_idx, ca_fn)
                    layer_idx += 1
            logits = model.get_logits(stage, cond_src).float()                 # [1,L,2d']
            bits_src = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            b_tok = _src_token_bits(model, bits_src).to(device)                # [L,d']
            L, n_bits = b_tok.shape
            probs = logits.reshape(L, n_bits, 2).softmax(-1)
            p_src = probs.gather(-1, b_tok.unsqueeze(-1)).squeeze(-1)          # [L,d]
            p_src_list.append(p_src.detach().float().cpu())
            src_tok_list.append(b_tok.detach().cpu())
            # accumulate source residual for next scale input / reconstruction
            codes_s = vae.quantizer.lfq.indices_to_codes(bits_src, label_type='bit_label')
            up_s = F.interpolate(codes_s, size=vae_scale_schedule[-1], mode=up_mode) \
                if si != n - 1 else codes_s
            summed_src = up_s if summed_src is None else summed_src + up_s
            if si != n - 1:
                stage = _bits_to_tokens(model, summed_src, vae_scale_schedule[si + 1], up_mode)
    finally:
        _reset_kv_cache(model, False)
    assert summed_src is not None
    recon = vae.decode(summed_src.squeeze(-3))
    recon = ((recon + 1) / 2)[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return dict(p_src=p_src_list, src_tok=src_tok_list, attn_maps=attn_maps, recon=recon,
                source_prompt_cond_len=int(kvp_src.shape[0]))


@torch.no_grad()
def aredit_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                src_text_cond, tgt_text_cond, mask_hw, cfg: AREditConfig,
                src_token_ids: Optional[Sequence[int]] = None,
                tgt_token_ids: Optional[Sequence[int]] = None):
    """AREdit edit pass adapted to source image + mask + target prompt.

    src_text_cond=None selects the IMBA-only reference: teacher-force source bits under Infinity's
    built-in null prompt (no external/source text needed). If a source prompt is supplied (optional
    ablations), pass its encode_prompt tuple instead.
    """
    device = mask_hw.device
    n = len(scale_schedule)
    gamma = int(cfg.gamma)
    if src_text_cond is None:
        lt_src = int(tgt_text_cond[1][0])
        src_kv_raw = model.cfg_uncond[:lt_src].to(device)
    else:
        src_kv_raw = src_text_cond[0]
    # attention control needs aligned prompt tokens; with the null reference there are no source tokens
    capture = bool(cfg.attention_control) and src_text_cond is not None and src_token_ids is not None
    cache = build_source_cache(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                               src_kv_raw, device, capture_attn=capture,
                               attn_max_res=cfg.attention_control_max_res)
    align = align_prompt_tokens(src_token_ids, tgt_token_ids) \
        if (cfg.attention_control and src_token_ids is not None and tgt_token_ids is not None) else {}
    allowed = _allowed_mask(mask_hw.to(device), cfg)

    # target prompt + null prompt (Infinity CFG pair)
    kv_tgt_raw, lens_t = tgt_text_cond[0], tgt_text_cond[1]
    lt = int(lens_t[0])
    cond_tgt, kvp_tgt = _encode_text(model, kv_tgt_raw)
    kv_null_raw = model.cfg_uncond[:lt].to(device=kv_tgt_raw.device, dtype=kv_tgt_raw.dtype)
    cond_null, kvp_null = _encode_text(model, kv_null_raw)
    kvp_tgt, kvp_null = kvp_tgt.float(), kvp_null.float()
    n_rows = 2
    cond = torch.cat([cond_tgt, cond_null], dim=0).float()                    # [2,D]
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond.float()).float().contiguous()         # [2,1,6,C]
    packed_rows = _pack([kvp_tgt, kvp_null])
    packed_null = _pack([kvp_null])
    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up
    self_ctx = _SelfCtx(scale_schedule, rope_grid)

    rng = None
    if cfg.seed is not None:
        model.rng.manual_seed(cfg.seed)
        rng = model.rng

    chunks = _chunks(model)
    cfg_vals = _per_scale(cfg.cfg, n)
    tau_vals = _per_scale(cfg.tau_temp, n)
    _reset_kv_cache(model, True)
    stage = cond.unsqueeze(1) + model.pos_start.expand(n_rows, 1, -1)         # [2,1,D]
    summed_e = None
    log_scales = []
    mask_maps = []
    try:
        for si, pn in enumerate(scale_schedule):
            _, vh, vw = vae_scale_schedule[si]
            self_ctx.si = si
            stage = stage.float()
            use_ctrl = capture and bool(align) and si in cache['attn_maps'] and max(pn[1], pn[2]) <= cfg.attention_control_max_res
            layer_idx = 0
            for chunk_idx, chunk in enumerate(chunks):
                if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                        or not model.add_lvl_embeding_only_first_block):
                    stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    def ca_fn(b, xn, _si=si, _li=layer_idx):
                        if use_ctrl and _li in cache['attn_maps'][_si]:
                            ca_e = _controlled_ca_forward(b.ca, xn[:1], kvp_tgt,
                                                          cache['attn_maps'][_si][_li], align)
                            ca_u = b.ca(xn[1:2], packed_null).float()
                            return torch.cat([ca_e, ca_u], dim=0)
                        return b.ca(xn, packed_rows).float()
                    stage = _block_forward(blk, stage, gss, scale_schedule, rope_grid, si,
                                           self_ctx, layer_idx, ca_fn)
                    layer_idx += 1

            logits_rows = model.get_logits(stage, cond).float()               # [2,L,V]
            raw_e, raw_u = logits_rows[0:1], logits_rows[1:2]
            bits_src = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            b_tok = cache['src_tok'][si].to(device)                            # [L,d']
            L, n_bits = b_tok.shape
            info = dict(si=si, grid=[int(pn[1]), int(pn[2])], reused=bool(si < gamma),
                        edit_frac=0.0, drop_mean=0.0, edit_map=np.zeros((pn[1], pn[2]), np.float32))

            if si < gamma:
                # AREdit: reuse cached source bit labels exactly for the first gamma scales.
                bits_edit = bits_src
            else:
                # sampling distribution: temperature then CFG, matching Infinity inference
                logits_e = raw_e.mul(1.0 / max(tau_vals[si], 1e-8))
                logits_u = raw_u.mul(1.0 / max(tau_vals[si], 1e-8))
                w_cfg = cfg_vals[si]
                logits = w_cfg * logits_e + (1.0 - w_cfg) * logits_u if w_cfg != 1.0 else logits_e
                idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                    logits.reshape(1, -1, 2), rng=rng, top_k=cfg.top_k, top_p=cfg.top_p, num_samples=1)[:, :, 0]
                idx = idx.reshape(1, pn[1], pn[2], -1)                        # target sample R'_k
                # AREdit probability-drop mask: P_src[R_k] - P_tgt[R_k] > tau
                pe = raw_e.reshape(L, n_bits, 2).softmax(-1)
                p_tgt = pe.gather(-1, b_tok.unsqueeze(-1)).squeeze(-1)         # [L,d]
                p_src = cache['p_src'][si].to(device)
                drop = p_src - p_tgt
                spatial = _frac_mask(allowed, pn[1], pn[2]).flatten() > 0.5    # [L]
                edit_mask = (drop > cfg.tau_drop) & spatial.unsqueeze(-1)      # [L,d]
                # order: AREdit R_k^tgt = M_k * R'_k + (1 - M_k) * R_k
                src_tok = b_tok.view(1, pn[1], pn[2], -1).to(idx.dtype)
                m_tok = edit_mask.view(1, pn[1], pn[2], -1).to(idx.device)
                tok = torch.where(m_tok, idx, src_tok)
                if model.apply_spatial_patchify:
                    tok = F.pixel_shuffle(tok.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
                bits_edit = tok.unsqueeze(1)
                info['edit_frac'] = float(edit_mask.float().mean().item())
                info['drop_mean'] = float(drop.mean().item())
                info['edit_map'] = edit_mask.float().mean(-1).view(pn[1], pn[2]).cpu().numpy()
                # optional statistics on spatial gating
                info['spatial_frac'] = float(spatial.float().mean().item())

            log_scales.append(info)
            mask_maps.append(info['edit_map'])
            codes_e = vae.quantizer.lfq.indices_to_codes(bits_edit, label_type='bit_label')
            up_e = F.interpolate(codes_e, size=vae_scale_schedule[-1], mode=up_mode) \
                if si != n - 1 else codes_e
            summed_e = up_e if summed_e is None else summed_e + up_e
            if si != n - 1:
                tok_e = _bits_to_tokens(model, summed_e, vae_scale_schedule[si + 1], up_mode)
                stage = torch.cat([tok_e, tok_e], dim=0)
    finally:
        _reset_kv_cache(model, False)

    assert summed_e is not None
    img = vae.decode(summed_e.squeeze(-3))
    img = (img + 1) / 2
    edited = img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return dict(edited=edited, recon=cache['recon'], mask=_to_np(allowed.float()),
                mask0=_to_np(mask_hw), scales=log_scales, mask_maps=mask_maps,
                align_map={int(k): int(v) for k, v in align.items()})
