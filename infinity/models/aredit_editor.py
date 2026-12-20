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
    ca_probs, edited_self_attention, dilate_mask, head_word, token_maps,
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

    # ---- adaptive retain=true pipeline (adaptive_aredit_edit)
    # Reference pass conditioning (no source prompt): null text vs masked source-image tokens.
    ref_conditioning: str = 'null'        # 'null' | 'mask'
    ref_mask_scale: int = 6               # 1-based scale whose source tokens condition the reference pass
    ref_mask_alpha: float = 0.5           # cond_src = alpha*pooled_img + (1-alpha)*cond_null
    ref_mask_thresh: float = 0.25         # token selected when area fraction of mask_hw > thresh
    ref_mask_max_tokens: int = 128
    approach: int = 2                     # 1: decide scale3 keep/edit; 2: scale3 source-dominant + larger scale4 flips
    freeze_scales: int = 2                # 1-based number of coarse scales copied exactly (scales 1-2)
    approach1_s3_thresh: float = 0.20     # decision score threshold for editing scale 3
    approach1_force: str = 'auto'         # 'auto' | 'edit' | 'keep' (debug override)
    approach2_s3_budget: float = 0.15     # fraction of gated scale-3 tokens allowed to flip (keep low)
    approach2_s4_budget: float = 0.70     # fraction of gated scale-4 tokens allowed to flip (moderately higher)
    approach2_flip_tau: float = 0.05      # relaxed drop threshold for approach-2 scale 4 only
                                          # (scale 3 keeps the original tau_drop threshold)
    # Mask change weight schedule A -> B -> C -> C (scale-3 start) or A -> B -> C (scale-4 start), A>B>C.
    mask_schedule_a: float = 1.0
    mask_schedule_b: float = 0.6
    mask_schedule_c: float = 0.3
    mask_freeze_scale: int = 6            # 1-based last scale that may update the target mask
    mask_thresh_add: float = 0.55         # support > add  -> add cell outside T
    mask_thresh_keep: float = 0.42        # support > keep -> strong keep inside T
    mask_thresh_remove: float = 0.30      # support < remove for persist scales -> remove cell
    mask_persist: int = 2                 # consecutive low-support scales before removing a cell
    # 'target_conf': mask support uses ONLY target confidence for source bits p_tgt[source_bit]
    #                (conf_change = 1 - mean_b p_tgt[source_bit]); 'all3' keeps CA + conf + flip.
    mask_signal_mode: str = 'target_conf'
    mask_w_ca: float = 0.0                # target-prompt cross-attention signal weight (all3 mode)
    mask_w_conf: float = 1.0              # target confidence for source bits (1 - p_tgt[src]) weight
    mask_w_flip: float = 0.0              # confident flip density weight (all3 mode)
    mask_ca_layer_start: int = 8          # blocks [start, end) provide the CA signal
    mask_ca_layer_end: int = 24
    mask_ca_mode: str = 'token'           # 'token' or 'sum' (same as CPAM refinement CA cue)


@dataclass
class CADiffConfig:
    """Cross-attention-difference mask experiment (MLN-style mask discovery, adapted to Infinity).

    A single two-row teacher-forced source-prefix pass runs the target prompt and the source prompt
    through the same Infinity blocks on the same source bits. Cross-attention maps are compared per
    selected scale / block range / prompt-token pair, averaged, min-max normalized and thresholded
    at ``quantile`` (0.90 keeps roughly the top 10% highest-difference cells).
    """
    scales: Tuple[int, ...] = (13,)           # 1-based scales to capture CA-diff maps/masks
    layer_start: int = 0                      # 0-based inclusive block index (default: all layers)
    layer_end: int = 0                        # 0-based exclusive; 0 = all layers (0..depth-1)
    quantile: float = 0.90                    # threshold = Quantile(diff_norm, quantile); 0.90 -> top ~10%
    smooth_sigma: float = 1.5                 # Gaussian blur (token cells) on D before thresholding; 0=off
    token_mode: str = 'all'                   # 'all' | 'shared' | 'unmatched' prompt tokens
    signal: str = 'fused'                     # 'ca' | 'drop' | 'fused': mask signal (fused = w*CA + (1-w)*drop)
    fuse_weight: float = 0.5                  # weight of normalized CA-diff in fused signal
    multiscale: bool = True                   # fuse continuous maps from coarse scales into the fine mask
    coarse_scales: Tuple[int, ...] = (4, 5, 6)  # 1-based coarse scales used for multi-scale fusion
    coarse_weight: float = 0.6                # weight of upsampled coarse map in multi-scale fusion
    edit_mask_scale: int = 13                 # 1-based scale whose mask is resized to all edit scales; 0=per-scale
    mask_combine: str = 'none'                # 'none' | 'given' | 'bound': combine CA-diff with input mask
    drop_gate: bool = True                    # combine with AREdit bit-flip drop gate inside the mask
    drop_mode: str = 'auto'                   # 'auto' | 'abs' | 'relative': AREdit drop threshold mode
    drop_quantile: float = 0.8                # for auto/relative: keep bits above this drop quantile inside mask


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


def mask_schedule_weights(start_scale: int, end_scale: int = 6,
                          a: float = 1.0, b: float = 0.6, c: float = 0.3) -> Dict[int, float]:
    """Mask-change weights (1-based scales): scale-3 start -> A,B,C,C; scale-4 start -> A,B,C."""
    abc = [float(a), float(b), float(c)]
    out: Dict[int, float] = {}
    for i, s in enumerate(range(int(start_scale), int(end_scale) + 1)):
        out[s] = abc[i] if i < 3 else float(c)
    return out


def _domain_minmax(x: torch.Tensor, domain: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Min-max normalise a 2-D map to [0, 1] inside a domain (constant -> zeros)."""
    x = x.float()
    mask = domain if (domain is not None and bool(domain.any())) else torch.ones_like(x, dtype=torch.bool)
    vals = x[mask]
    lo, hi = vals.min(), vals.max()
    if float((hi - lo).item()) < 1e-6:
        return torch.zeros_like(x)
    return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)


def combine_mask_signals(ca_map: torch.Tensor, conf_change_map: torch.Tensor,
                         flip_conf_map: torch.Tensor, weights: Tuple[float, float, float],
                         domain: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Combine the 3 target-mask signals into one [h, w] support map in [0, 1].

    Signals (from the notes):
      ca_map          target-prompt cross-attention over target cue tokens;
      conf_change_map 1 - p_tgt[source_bit], target confidence that the source bit should change;
      flip_conf_map   confident flip density after target sampling (flip * p_tgt[new_bit]).
    Each map is min-max normalised inside the loose bound, then weighted-averaged.
    """
    w = [max(float(v), 0.0) for v in weights]
    ws = sum(w)
    if ws <= 0:
        w, ws = [1.0, 1.0, 1.0], 3.0
    s = (w[0] * _domain_minmax(ca_map, domain) +
         w[1] * _domain_minmax(conf_change_map, domain) +
         w[2] * _domain_minmax(flip_conf_map, domain)) / ws
    return s.clamp(0.0, 1.0)


def _cell_to_pixel(cell: torch.Tensor, H: int, W: int) -> torch.Tensor:
    return F.interpolate(cell.float()[None, None], size=(H, W), mode='nearest')[0, 0] > 0.5


def update_target_mask_cells(target_mask: torch.Tensor, bound: torch.Tensor,
                             signal_cell: torch.Tensor, weight: float,
                             support_prev: Optional[torch.Tensor],
                             remove_count: Optional[torch.Tensor],
                             thresh_add: float = 0.55, thresh_keep: float = 0.42,
                             thresh_remove: float = 0.30, persist: int = 2):
    """Per-scale add/keep/remove target-mask update on the current scale's cell grid.

    target_mask / bound: bool [H, W] pixel grid. signal_cell: [h, w] combined support from the 3
    model signals. weight: mask-change schedule weight A/B/C for this scale.

    A continuous support field is updated as support = (1 - weight) * support_prev + weight * S
    (first active scale: support = (1 - weight) * T_prev + weight * S). Cells are then classified:
      outside T, support > thresh_add                  -> add
      inside T,  support > thresh_keep                 -> keep (strong, reset remove counter)
      inside T,  thresh_remove <= support <= keep      -> keep (weak)
      inside T,  support < thresh_remove               -> remove vote; removed after `persist` scales
    Returns (new_target_mask, new_support_pix, new_remove_count, info).
    """
    H, W = target_mask.shape
    h, w = signal_cell.shape
    T_prev = target_mask.bool()
    bound = bound.bool()
    S_pix = F.interpolate(signal_cell.float()[None, None], size=(H, W), mode='bilinear',
                          align_corners=False)[0, 0].clamp(0.0, 1.0)
    wgt = float(max(0.0, min(1.0, weight)))
    if support_prev is None:
        support = (1.0 - wgt) * T_prev.float() + wgt * S_pix
    else:
        support = (1.0 - wgt) * support_prev.float() + wgt * S_pix
    support = support.clamp(0.0, 1.0)
    support_cell = _frac_mask(support, h, w)
    prev_cell = _frac_mask(T_prev.float(), h, w)
    inside = prev_cell >= 0.5
    add_cell = (~inside) & (support_cell > thresh_add)
    keep_strong_cell = inside & (support_cell > thresh_keep)
    keep_weak_cell = inside & (support_cell >= thresh_remove) & (~keep_strong_cell)
    remove_vote_cell = inside & (support_cell < thresh_remove)

    add_pix = _cell_to_pixel(add_cell, H, W) & bound & (~T_prev)
    vote_pix = _cell_to_pixel(remove_vote_cell, H, W) & T_prev
    strong_pix = _cell_to_pixel(keep_strong_cell, H, W) & T_prev
    old_cnt = torch.zeros((H, W), dtype=torch.int32, device=target_mask.device) \
        if remove_count is None else remove_count.to(device=target_mask.device, dtype=torch.int32)
    cnt = torch.where(vote_pix, old_cnt + 1, torch.zeros_like(old_cnt))
    cnt = torch.where(strong_pix | add_pix, torch.zeros_like(cnt), cnt)
    removal_pix = T_prev & (cnt >= max(int(persist), 1))
    T_new = ((T_prev & (~removal_pix)) | add_pix) & bound
    if not bool(T_new.any()):
        T_new = (T_prev & bound) | add_pix
        if not bool(T_new.any()):
            ys, xs = torch.nonzero(bound, as_tuple=True)
            if ys.numel():
                cell_max = support_cell.clone()
                cell_max[~(_frac_mask(bound.float(), h, w) > 0)] = -1.0
                idx = int(cell_max.argmax().item())
                cy, cx = divmod(idx, w)
                ym0, ym1 = int(cy * H / h), max(int((cy + 1) * H / h), int(cy * H / h) + 1)
                xm0, xm1 = int(cx * W / w), max(int((cx + 1) * W / w), int(cx * W / w) + 1)
                T_new[ym0:ym1, xm0:xm1] = True
                T_new &= bound
    info = dict(
        add_cells=int(add_cell.sum().item()), keep_strong_cells=int(keep_strong_cell.sum().item()),
        keep_weak_cells=int(keep_weak_cell.sum().item()), remove_vote_cells=int(remove_vote_cell.sum().item()),
        removed_pixels=int(removal_pix.sum().item()), added_pixels=int(add_pix.sum().item()),
        support_mean=float(support_cell.mean().item()), support_max=float(support_cell.max().item()),
        weight=wgt,
    )
    return T_new, support, cnt, info


def build_mask_conditioning(model, vae, scale_schedule, vae_scale_schedule, src_bits, mask_hw,
                            device, cfg: AREditConfig, cond_null: torch.Tensor, kvp_null: torch.Tensor):
    """Mask conditioning for the reference pass: masked source-image tokens + null text.

    Build source image token embeddings at `ref_mask_scale` (1-based), select tokens covered by the
    given mask, feed them in the model's D-space cross-attention K/V alongside the null text K/V,
    and blend their mean into the AdaLN pooled condition:
        cond_src = alpha * pooled_masked_tokens + (1 - alpha) * cond_null
        kvp_src  = [masked_tokens ; kvp_null]
    No source prompt is used.
    Returns (cond_src [1,D], kvp_src [N,D], meta dict).
    """
    n = len(scale_schedule)
    ref_si = max(0, min(n - 1, int(cfg.ref_mask_scale) - 1))
    _, vh, vw = vae_scale_schedule[ref_si]
    up_mode = vae.quantizer.z_interplote_up
    bits_ref = src_bits[ref_si].to(device).reshape(1, 1, vh, vw, -1)
    codes = vae.quantizer.lfq.indices_to_codes(bits_ref, label_type='bit_label')
    tokens = _bits_to_tokens(model, codes, vae_scale_schedule[ref_si], up_mode)[0].float()  # [L,D]
    ph, pw = int(scale_schedule[ref_si][1]), int(scale_schedule[ref_si][2])
    frac = _frac_mask(mask_hw.to(device).float(), ph, pw).flatten()
    sel = frac > float(cfg.ref_mask_thresh)
    if not bool(sel.any()):
        sel[int(frac.argmax().item())] = True
    max_toki = max(1, int(cfg.ref_mask_max_tokens))
    if int(sel.sum().item()) > max_toki:
        top = torch.topk(frac, max_toki).indices
        sel = torch.zeros_like(sel, dtype=torch.bool)
        sel[top] = True
    img_kv = tokens[sel].float()
    img_pool = img_kv.mean(0, keepdim=True).float()                         # [1, D]
    alpha = float(max(0.0, min(1.0, cfg.ref_mask_alpha)))
    cond_src = (alpha * img_pool + (1.0 - alpha) * cond_null.float()).float()
    kvp_src = torch.cat([img_kv, kvp_null.float()], dim=0).contiguous()     # [N_img + N_text, D]
    meta = dict(ref_conditioning='mask', ref_scale=int(ref_si + 1), n_img_tokens=int(img_kv.shape[0]),
                n_text_tokens=int(kvp_null.shape[0]), alpha=alpha, mask_thresh=float(cfg.ref_mask_thresh))
    return cond_src, kvp_src, meta


def _select_budget_tokens(score_tok: torch.Tensor, gate_tok: torch.Tensor, budget: float) -> torch.Tensor:
    """Select at most budget * (#gated tokens) tokens with the highest non-negative score."""
    selected = torch.zeros_like(gate_tok, dtype=torch.bool)
    n_gate = int(gate_tok.sum().item())
    if budget <= 0.0 or n_gate == 0:
        return selected
    k = min(n_gate, max(1, int(np.ceil(float(budget) * n_gate))))
    scores = torch.where(gate_tok, score_tok.float(), torch.full_like(score_tok.float(), -1.0))
    vals, inds = torch.topk(scores, k)
    selected[inds[vals > 0]] = True
    return selected


# ---------------------------------------------------------------------------------------------------------------------
# Cross-attention-difference mask (MLN, El-Ghoussani et al. 2026) adapted to Infinity
# ---------------------------------------------------------------------------------------------------------------------
_CA_DIFF_STOPWORDS = {
    'a', 'an', 'the', 'this', 'that', 'these', 'those', 'is', 'are', 'was', 'were',
    'photo', 'picture', 'image', 'of', 'with', 'in', 'on', 'at', 'to', 'from', 'by',
    'and', 'or', 'for', 'as', 'it', 'its', 'there', 'here',
}


def _content_token_positions(ids: Sequence[int], token_texts: Optional[Sequence[str]] = None,
                             special_ids: Optional[Sequence[int]] = None) -> List[int]:
    """Non-special (and, when token strings are given, non-stopword) prompt token positions."""
    special = set(int(x) for x in (special_ids or ()))
    out = []
    for i, tid in enumerate(ids):
        if int(tid) in special:
            continue
        if token_texts is not None and i < len(token_texts):
            s = str(token_texts[i]).replace('\u2581', ' ').replace('\u0120', ' ').strip().lower()
            s = s.strip('.,!?;:"\'()[]{}')
            if not s or s in _CA_DIFF_STOPWORDS:
                continue
        out.append(i)
    return out


def _align_prompt_token_positions(src_ids: Sequence[int], tgt_ids: Sequence[int],
                                  special_ids: Optional[Sequence[int]] = None,
                                  src_keep: Optional[Sequence[int]] = None,
                                  tgt_keep: Optional[Sequence[int]] = None):
    """Align source/target prompt token positions for cross-attention difference.

    Returns (pairs [(tgt_pos, src_pos)], unmatched_tgt [pos], unmatched_src [pos]). Special tokens
    (EOS/pad/etc.) and optional stopword positions are ignored; shared tokens are matched with
    difflib.SequenceMatcher on token ids.
    """
    special = set(int(x) for x in (special_ids or ()))
    src_keep = None if src_keep is None else set(int(i) for i in src_keep)
    tgt_keep = None if tgt_keep is None else set(int(i) for i in tgt_keep)
    src = [(i, int(t)) for i, t in enumerate(src_ids)
           if int(t) not in special and (src_keep is None or i in src_keep)]
    tgt = [(i, int(t)) for i, t in enumerate(tgt_ids)
           if int(t) not in special and (tgt_keep is None or i in tgt_keep)]
    if not src or not tgt:
        return [], [j for j, _ in tgt], [i for i, _ in src]
    sm = difflib.SequenceMatcher(a=[t for _, t in src], b=[t for _, t in tgt], autojunk=False)
    pairs, matched_s, matched_t = [], set(), set()
    for block in sm.get_matching_blocks():
        for k in range(block.size):
            si = src[block.a + k][0]
            tj = tgt[block.b + k][0]
            pairs.append((tj, si))
            matched_s.add(si)
            matched_t.add(tj)
    un_tgt = [j for j, _ in tgt if j not in matched_t]
    un_src = [i for i, _ in src if i not in matched_s]
    return pairs, un_tgt, un_src


def _normalized_token_attention(attn: torch.Tensor, positions: Sequence[int]) -> Optional[torch.Tensor]:
    """attn [H, L, N] -> [H, L, P], each (head, token) map min-max normalized over spatial L."""
    if len(positions) == 0:
        return None
    idx = torch.as_tensor(list(positions), device=attn.device, dtype=torch.long)
    idx = idx[(idx >= 0) & (idx < attn.shape[-1])]
    if idx.numel() == 0:
        return None
    a = attn[:, :, idx].float()
    lo = a.amin(dim=1, keepdim=True)
    hi = a.amax(dim=1, keepdim=True)
    return ((a - lo) / (hi - lo).clamp_min(1e-8)).clamp(0.0, 1.0)


def _mean_attention_map(attn: torch.Tensor, positions: Sequence[int]) -> torch.Tensor:
    """Mean of spatially normalized attention maps over heads and given prompt tokens -> [L]."""
    L = attn.shape[1]
    u = _normalized_token_attention(attn, positions)
    if u is None:
        return torch.zeros(L, device=attn.device, dtype=torch.float32)
    return u.mean(dim=(0, 2))


def _attention_diff_from_pair(attn_t: torch.Tensor, attn_s: torch.Tensor,
                              pairs: Sequence[Tuple[int, int]],
                              unmatched_tgt: Sequence[int], unmatched_src: Sequence[int],
                              token_mode: str = 'all') -> torch.Tensor:
    """Per-position L1 cross-attention difference for one block, averaged over heads and terms.

    attn_t/attn_s: [H, L, N_t/N_s] softmax probabilities. Paired prompt tokens contribute
    |norm(A_t) - norm(A_s)|; tokens present in only one prompt contribute their normalized map.
    """
    L = attn_t.shape[1]
    H = attn_t.shape[0]
    total = torch.zeros(L, device=attn_t.device, dtype=torch.float32)
    count = 0
    if token_mode in ('all', 'shared') and len(pairs):
        t_idx = [j for j, _ in pairs]
        s_idx = [i for _, i in pairs]
        nt = _normalized_token_attention(attn_t, t_idx)
        ns = _normalized_token_attention(attn_s, s_idx)
        if nt is not None and ns is not None:
            p = min(nt.shape[-1], ns.shape[-1])
            if p > 0:
                total = total + (nt[..., :p] - ns[..., :p]).abs().sum(dim=(0, 2))
                count += p * H
    if token_mode in ('all', 'unmatched'):
        for attn, pos in ((attn_t, unmatched_tgt), (attn_s, unmatched_src)):
            u = _normalized_token_attention(attn, pos)
            if u is not None:
                total = total + u.sum(dim=(0, 2))
                count += u.shape[-1] * H
    if count == 0:
        return torch.zeros(L, device=attn_t.device, dtype=torch.float32)
    return total / float(count)


def _raw_token_diff_map(raw_tgt: torch.Tensor, raw_src: torch.Tensor,
                        pairs: Sequence[Tuple[int, int]],
                        unmatched_tgt: Sequence[int], unmatched_src: Sequence[int],
                        token_mode: str = 'all') -> torch.Tensor:
    """MLN-style cross-attention difference from raw per-token attention maps.

    raw_tgt/raw_src: [L, N_t/N_s] attention probabilities averaged over selected blocks and heads.
    Differences are computed before any per-token normalization:
      matched tokens: |A_tgt(j) - A_src(i)|; unmatched tokens: their own map (compared to zero).
    The absolute-difference terms are divided by their global max, averaged over tokens, then
    normalized again by max (same sequence as MLN's edit_mask).
    """
    L = raw_tgt.shape[0]
    terms = []
    if token_mode in ('all', 'shared') and len(pairs):
        t_idx = [j for j, _ in pairs]
        s_idx = [i for _, i in pairs]
        terms.append((raw_tgt[:, t_idx] - raw_src[:, s_idx]).abs())
    if token_mode in ('all', 'unmatched'):
        if len(unmatched_tgt):
            terms.append(raw_tgt[:, list(unmatched_tgt)].abs())
        if len(unmatched_src):
            terms.append(raw_src[:, list(unmatched_src)].abs())
    if not terms:
        return torch.zeros(L, device=raw_tgt.device, dtype=torch.float32)
    t = torch.cat(terms, dim=1).float()
    t = t / t.max().clamp_min(1e-8)
    d = t.mean(dim=1)
    d = d / d.max().clamp_min(1e-8)
    return d


def multiscale_fuse_maps(diff, target_si: int, coarse_si: Sequence[int],
                         signal: str = 'fused', coarse_weight: float = 0.6,
                         quantile: float = 0.90):
    """Fuse continuous per-scale normalized maps into the target-scale mask.

    Each coarse map is bilinearly upsampled to the target token grid, then:
      S = coarse_weight * mean(upsampled coarse maps) + (1-coarse_weight) * fine map
    The binary mask is thresholded at the target grid (never at the coarse grid), so boundaries
    remain at target-scale precision while coarse scales provide the body/pose-level region.
    """
    if signal not in ('ca', 'drop', 'fused'):
        raise ValueError("signal must be 'ca', 'drop' or 'fused'")
    keymap = {'ca': 'ca_norms', 'drop': 'drop_norms', 'fused': 'fused_norms'}
    container = diff.get(keymap[signal], {})
    fine_np = container.get(target_si, diff.get('diff_norm', {}).get(target_si))
    if fine_np is None:
        raise KeyError(f'missing fine map for signal={signal} scale_si={target_si}')
    fine_t = torch.as_tensor(np.asarray(fine_np), dtype=torch.float32)
    h, w = int(fine_t.shape[0]), int(fine_t.shape[1])
    coarse_list, used_si = [], []
    for si in coarse_si:
        si = int(si)
        if si == int(target_si):
            continue
        arr = container.get(si)
        if arr is None:
            continue
        t = torch.as_tensor(np.asarray(arr), dtype=torch.float32)[None, None]
        if tuple(t.shape[-2:]) != (h, w):
            t = F.interpolate(t, size=(h, w), mode='bilinear', align_corners=False)
        coarse_list.append(t[0, 0])
        used_si.append(si)
    if coarse_list:
        coarse = torch.stack(coarse_list, dim=0).mean(dim=0)
        cw = float(min(max(float(coarse_weight), 0.0), 1.0))
        fused = cw * coarse + (1.0 - cw) * fine_t
    else:
        coarse = None
        fused = fine_t
    mask, norm = ca_diff_mask_from_map(fused, quantile)
    return dict(
        raw=_to_np(fused), norm=_to_np(norm),
        mask=mask.detach().cpu().numpy().reshape(h, w).astype(bool),
        fine=_to_np(fine_t), coarse=_to_np(coarse) if coarse is not None else None,
        coarse_si=[int(s) for s in used_si], coarse_weight=float(coarse_weight),
        signal=signal,
    )


def _smooth_map_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian smoothing of a [h, w] map (PyTorch only; sigma in cells)."""
    x = x.float()
    if float(sigma) <= 0.0:
        return x
    r = max(1, int(round(3.0 * float(sigma))))
    coords = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    g = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    g = g / g.sum().clamp_min(1e-8)
    v = x[None, None]
    v = F.conv2d(v, g.view(1, 1, -1, 1), padding=(r, 0))
    v = F.conv2d(v, g.view(1, 1, 1, -1), padding=(0, r))
    return v[0, 0]


def ca_diff_mask_from_map(diff_map: torch.Tensor, quantile: float = 0.90):
    """Min-max normalize a spatial CA-difference map and threshold at Quantile(diff, quantile).

    Like MLN Eq. 8 / released code: quantile=0.90 keeps the upper ~10% highest-difference cells.
    Returns (bool mask, normalized map), both on the input's device.
    """
    x = torch.as_tensor(diff_map).float()
    lo, hi = x.min(), x.max()
    if float((hi - lo).item()) < 1e-8:
        return torch.zeros_like(x, dtype=torch.bool), torch.zeros_like(x)
    xn = (x - lo) / (hi - lo)
    q = float(min(max(quantile, 0.0), 1.0))
    thr = torch.quantile(xn.flatten(), q)
    mask = xn > thr
    if not bool(mask.any()) and float(xn.max().item()) > 0.0:
        mask = xn >= xn.max()
    return mask, xn


@torch.no_grad()
def cross_attention_diff_masks(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                               src_text_cond, tgt_text_cond,
                               src_token_ids: Optional[Sequence[int]] = None,
                               tgt_token_ids: Optional[Sequence[int]] = None,
                               selected_si: Optional[Sequence[int]] = None,
                               layer_start: int = 0, layer_end: int = 0,
                               quantile: float = 0.90, token_mode: str = 'all',
                               special_ids: Optional[Sequence[int]] = None,
                               src_token_texts: Optional[Sequence[str]] = None,
                               tgt_token_texts: Optional[Sequence[str]] = None,
                               smooth_sigma: float = 0.0,
                               signal: str = 'fused', fuse_weight: float = 0.5):
    """Record source-vs-target cross-attention differences on Infinity.

    Both prompts are run in one two-row batch with the SAME teacher-forced source-bit prefix at every
    scale (row 0 = target prompt, row 1 = source prompt). Only prompt conditioning/hidden states differ,
    so the cross-attention difference isolates what the target prompt changes relative to the source
    prompt. Cross-attention probabilities from blocks [layer_start, layer_end) are averaged over heads
    and prompt-token terms (aligned shared tokens + unmatched tokens), normalized and thresholded.
    """
    if src_text_cond is None:
        raise ValueError('cross_attention_diff_masks requires a source prompt conditioning')
    if token_mode not in ('all', 'shared', 'unmatched'):
        raise ValueError("token_mode must be 'all', 'shared' or 'unmatched'")
    if signal not in ('ca', 'drop', 'fused'):
        raise ValueError("signal must be 'ca', 'drop' or 'fused'")
    fuse_weight = float(min(max(float(fuse_weight), 0.0), 1.0))
    device = src_bits[0].device
    n = len(scale_schedule)
    if selected_si is None:
        selected_si = list(range(n))
    selected_si = sorted(set(int(s) for s in selected_si if 0 <= int(s) < n))
    if not selected_si:
        selected_si = [n - 1]

    cond_tgt, kvp_tgt = _encode_text(model, tgt_text_cond[0])
    cond_src, kvp_src = _encode_text(model, src_text_cond[0])
    cond_tgt, cond_src = cond_tgt.float(), cond_src.float()
    kvp_tgt, kvp_src = kvp_tgt.float(), kvp_src.float()
    cond = torch.cat([cond_tgt, cond_src], dim=0)                            # [2, D] target, source
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond.float()).float().contiguous()        # [2,1,6,C]
    packed_rows = _pack([kvp_tgt, kvp_src])

    Nt, Ns = int(kvp_tgt.shape[0]), int(kvp_src.shape[0])
    src_ids = list(range(Ns)) if src_token_ids is None else [int(x) for x in src_token_ids]
    tgt_ids = list(range(Nt)) if tgt_token_ids is None else [int(x) for x in tgt_token_ids]
    src_keep = _content_token_positions(src_ids, src_token_texts, special_ids=special_ids)
    tgt_keep = _content_token_positions(tgt_ids, tgt_token_texts, special_ids=special_ids)
    pairs, un_tgt, un_src = _align_prompt_token_positions(
        src_ids, tgt_ids, special_ids=special_ids, src_keep=src_keep, tgt_keep=tgt_keep)
    pairs = [(j, i) for j, i in pairs if 0 <= j < Nt and 0 <= i < Ns]
    un_tgt = [j for j in un_tgt if 0 <= j < Nt]
    un_src = [i for i in un_src if 0 <= i < Ns]
    if not (pairs or un_tgt or un_src):
        pairs, un_tgt, un_src = _align_prompt_token_positions(
            src_ids, tgt_ids, special_ids=special_ids)
        pairs = [(j, i) for j, i in pairs if 0 <= j < Nt and 0 <= i < Ns]
        un_tgt = [j for j in un_tgt if 0 <= j < Nt]
        un_src = [i for i in un_src if 0 <= i < Ns]
        if not (pairs or un_tgt or un_src):
            if Nt == Ns:
                pairs = [(i, i) for i in range(Nt)]
            else:
                un_tgt, un_src = list(range(Nt)), list(range(Ns))

    chunks = _chunks(model)
    blocks_flat = [b for ch in chunks for b in ch]
    depth = len(blocks_flat)
    l0 = max(0, int(layer_start))
    l1 = depth if int(layer_end) <= 0 else min(depth, int(layer_end))
    if l1 <= l0:
        l0, l1 = 0, depth

    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up
    self_ctx = _SelfCtx(scale_schedule, rope_grid)
    _reset_kv_cache(model, True)
    stage = cond.unsqueeze(1) + model.pos_start.expand(2, 1, -1)             # [2,1,D]
    summed_src = None
    diffs, diff_norm, masks, scale_meta = {}, {}, {}, {}
    attn_src, attn_tgt, raw_attn_src, raw_attn_tgt = {}, {}, {}, {}
    token_attn_src, token_attn_tgt = {}, {}
    ca_diffs, ca_norms, ca_masks = {}, {}, {}
    drop_diffs, drop_norms, drop_masks = {}, {}, {}
    fused_diffs, fused_norms, fused_masks = {}, {}, {}
    conf_maps = {}
    try:
        for si, pn in enumerate(scale_schedule):
            pn_h, pn_w = int(pn[1]), int(pn[2])
            _, vh, vw = vae_scale_schedule[si]
            self_ctx.si = si
            stage = stage.float()
            capture = si in selected_si
            L_scale = pn_h * pn_w
            acc_src_tok = torch.zeros(L_scale, Ns, device=device, dtype=torch.float32)
            acc_tgt_tok = torch.zeros(L_scale, Nt, device=device, dtype=torch.float32)
            acc_raw_src = torch.zeros(L_scale, Ns, device=device, dtype=torch.float32)
            acc_raw_tgt = torch.zeros(L_scale, Nt, device=device, dtype=torch.float32)
            acc_diff = torch.zeros(L_scale, device=device, dtype=torch.float32)
            layer_cnt = [0]
            layer_idx = 0
            for chunk_idx, chunk in enumerate(chunks):
                if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                        or not model.add_lvl_embeding_only_first_block):
                    stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    def ca_fn(b, xn, _capture=capture, _li=layer_idx):
                        if _capture and l0 <= _li < l1:
                            attn_t = ca_probs(b, xn[0:1], kvp_tgt)            # [H, L, Nt]
                            attn_s = ca_probs(b, xn[1:2], kvp_src)            # [H, L, Ns]
                            # Infinity raw token maps are low-contrast/noisy; normalize each
                            # (head, token) map spatially to [0,1] as in token_maps / paper Eq. 7.
                            nt = _normalized_token_attention(attn_t, list(range(Nt)))
                            ns = _normalized_token_attention(attn_s, list(range(Ns)))
                            if nt is not None:
                                acc_tgt_tok.add_(nt.mean(0))
                            if ns is not None:
                                acc_src_tok.add_(ns.mean(0))
                            acc_raw_tgt.add_(attn_t.mean(0))
                            acc_raw_src.add_(attn_s.mean(0))
                            acc_diff.add_(_attention_diff_from_pair(
                                attn_t, attn_s, pairs, un_tgt, un_src, token_mode))
                            layer_cnt[0] += 1
                        return b.ca(xn, packed_rows).float()
                    stage = _block_forward(blk, stage, gss, scale_schedule, rope_grid, si,
                                           self_ctx, layer_idx, ca_fn)
                    layer_idx += 1
            bits_src = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            if capture:
                denom = max(layer_cnt[0], 1)
                norm_tgt_tok = acc_tgt_tok / float(denom)                    # [L, Nt]
                norm_src_tok = acc_src_tok / float(denom)                    # [L, Ns]
                raw_tgt_tok = acc_raw_tgt / float(denom)
                raw_src_tok = acc_raw_src / float(denom)
                raw = (acc_diff / float(denom)).view(pn_h, pn_w)
                ca_smooth = _smooth_map_2d(raw, float(smooth_sigma))

                # bit-confidence drop signal from the same two-row target/source-pass logits
                b_tok = _src_token_bits(model, bits_src).to(device)
                n_bits = int(b_tok.shape[-1])
                logits_rows = model.get_logits(stage, cond).float()       # [2, L, 2*n_bits]
                pe = logits_rows[0:1].reshape(L_scale, n_bits, 2).softmax(-1)  # target prompt
                ps = logits_rows[1:2].reshape(L_scale, n_bits, 2).softmax(-1)  # source prompt
                p_tgt_b = pe.gather(-1, b_tok.unsqueeze(-1)).squeeze(-1)  # [L, n_bits]
                p_src_b = ps.gather(-1, b_tok.unsqueeze(-1)).squeeze(-1)
                drop_tok = (p_src_b - p_tgt_b).clamp_min(0.0).mean(dim=-1)  # [L]
                conf_tok = (1.0 - p_tgt_b).clamp(0.0, 1.0).mean(dim=-1)     # [L]
                drop_raw = _smooth_map_2d(drop_tok.view(pn_h, pn_w), float(smooth_sigma))
                conf_raw = _smooth_map_2d(conf_tok.view(pn_h, pn_w), float(smooth_sigma))

                ca_mask, ca_norm_t = ca_diff_mask_from_map(ca_smooth, quantile)
                drop_mask, drop_norm_t = ca_diff_mask_from_map(drop_raw, quantile)
                fused_raw = fuse_weight * ca_norm_t + (1.0 - fuse_weight) * drop_norm_t
                fused_mask, fused_norm_t = ca_diff_mask_from_map(fused_raw, quantile)
                if signal == 'ca':
                    sel_raw, sel_norm_t, sel_mask = ca_smooth, ca_norm_t, ca_mask
                elif signal == 'drop':
                    sel_raw, sel_norm_t, sel_mask = drop_raw, drop_norm_t, drop_mask
                else:
                    sel_raw, sel_norm_t, sel_mask = fused_raw, fused_norm_t, fused_mask

                diffs[si] = _to_np(sel_raw)
                diff_norm[si] = _to_np(sel_norm_t)
                masks[si] = sel_mask.detach().cpu().numpy().reshape(pn_h, pn_w).astype(bool)
                ca_diffs[si] = _to_np(ca_smooth)
                ca_norms[si] = _to_np(ca_norm_t)
                ca_masks[si] = ca_mask.detach().cpu().numpy().reshape(pn_h, pn_w).astype(bool)
                drop_diffs[si] = _to_np(drop_raw)
                drop_norms[si] = _to_np(drop_norm_t)
                drop_masks[si] = drop_mask.detach().cpu().numpy().reshape(pn_h, pn_w).astype(bool)
                fused_diffs[si] = _to_np(fused_raw)
                fused_norms[si] = _to_np(fused_norm_t)
                fused_masks[si] = fused_mask.detach().cpu().numpy().reshape(pn_h, pn_w).astype(bool)
                conf_maps[si] = _to_np(conf_raw)
                attn_src[si] = _to_np(norm_src_tok.mean(dim=1).view(pn_h, pn_w))
                attn_tgt[si] = _to_np(norm_tgt_tok.mean(dim=1).view(pn_h, pn_w))
                token_attn_src[si] = _to_np(norm_src_tok.transpose(0, 1).reshape(Ns, pn_h, pn_w))
                token_attn_tgt[si] = _to_np(norm_tgt_tok.transpose(0, 1).reshape(Nt, pn_h, pn_w))
                raw_attn_src[si] = _to_np(raw_src_tok.transpose(0, 1).reshape(Ns, pn_h, pn_w))
                raw_attn_tgt[si] = _to_np(raw_tgt_tok.transpose(0, 1).reshape(Nt, pn_h, pn_w))
                scale_meta[si] = dict(
                    scale=int(si + 1), grid=[pn_h, pn_w], n_blocks=int(layer_cnt[0]),
                    threshold=float(sel_norm_t.flatten().quantile(float(min(max(quantile, 0.0), 1.0))).item()),
                    mask_area=float(sel_mask.float().mean().item()), smooth_sigma=float(smooth_sigma),
                    signal=signal, fuse_weight=fuse_weight,
                    ca_mask_area=float(ca_mask.float().mean().item()),
                    drop_mask_area=float(drop_mask.float().mean().item()),
                    fused_mask_area=float(fused_mask.float().mean().item()),
                )
            # teacher-force source bits for the next scale (both rows share the source prefix)
            codes_s = vae.quantizer.lfq.indices_to_codes(bits_src, label_type='bit_label')
            up_s = F.interpolate(codes_s, size=vae_scale_schedule[-1], mode=up_mode) \
                if si != n - 1 else codes_s
            summed_src = up_s if summed_src is None else summed_src + up_s
            if si != n - 1:
                tok_s = _bits_to_tokens(model, summed_src, vae_scale_schedule[si + 1], up_mode)
                stage = torch.cat([tok_s, tok_s], dim=0)
    finally:
        _reset_kv_cache(model, False)

    return dict(
        diffs=diffs, diff_norm=diff_norm, masks=masks, attn_src=attn_src, attn_tgt=attn_tgt,
        token_attn_src=token_attn_src, token_attn_tgt=token_attn_tgt,
        raw_attn_src=raw_attn_src, raw_attn_tgt=raw_attn_tgt, scales=scale_meta,
        ca_diffs=ca_diffs, ca_norms=ca_norms, ca_masks=ca_masks,
        drop_diffs=drop_diffs, drop_norms=drop_norms, drop_masks=drop_masks,
        fused_diffs=fused_diffs, fused_norms=fused_norms, fused_masks=fused_masks,
        conf_maps=conf_maps,
        meta=dict(
            method='cross_attention_difference', selected_scales=[int(s + 1) for s in selected_si],
            layer_start=l0, layer_end=l1, depth=depth, quantile=float(quantile),
            smooth_sigma=float(smooth_sigma), signal=signal, fuse_weight=fuse_weight,
            token_mode=token_mode, pairs=len(pairs), unmatched_tgt=len(un_tgt), unmatched_src=len(un_src),
            src_tokens=Nt, tgt_tokens=Ns,
            pairs_positions=[[int(j), int(i)] for j, i in pairs],
            unmatched_tgt_positions=[int(j) for j in un_tgt],
            unmatched_src_positions=[int(i) for i in un_src],
            content_src_positions=[int(i) for i in src_keep],
            content_tgt_positions=[int(j) for j in tgt_keep],
        ),
    )


@torch.no_grad()
def build_source_cache(model, vae, scale_schedule, vae_scale_schedule, src_bits, src_kv_raw,
                       device, capture_attn: bool = False, attn_max_res: int = 16,
                       cond_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
    """AREdit Alg. 1 cache pass: teacher-force source bits under the source reference condition.

    src_kv_raw is either the encoded source prompt features, or the model's null prompt features
    (IMBA-only mode: source image + mask + target prompt, no separate source text). ``cond_kv``
    optionally supplies pre-built (cond_src, kvp_src), used by mask conditioning.
    """
    if cond_kv is not None:
        cond_src, kvp_src = cond_kv
        cond_src = cond_src.float()
    else:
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
        if (capture and src_token_ids is not None and tgt_token_ids is not None) else {}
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


@torch.no_grad()
def ca_diff_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                 src_text_cond, tgt_text_cond, mask_hw, cfg: AREditConfig,
                 dcfg: CADiffConfig,
                 src_token_ids: Optional[Sequence[int]] = None,
                 tgt_token_ids: Optional[Sequence[int]] = None,
                 special_ids: Optional[Sequence[int]] = None,
                 src_token_texts: Optional[Sequence[str]] = None,
                 tgt_token_texts: Optional[Sequence[str]] = None):
    """Cross-attention-difference mask experiment with AREdit-style bit reassembly.

    1. Discover CA-diff masks by running target + source prompts on the same teacher-forced source
       prefix (``cross_attention_diff_masks``).
    2. Build the AREdit source cache under the source prompt.
    3. Edit with the target prompt: scales <= ``cfg.gamma`` keep source bits; at later scales bits
       inside the CA-diff mask are sampled from the target prompt, bits outside keep source bits.
       By default (``dcfg.drop_gate=True``) this combines with AREdit bit flips: inside the spatial
       CA-diff/fused mask a bit is flipped only when the AREdit probability drop
       ``P_src[R_k] - P_tgt[R_k] > cfg.tau_drop`` holds; outside the mask source bits are kept.
       The mask from ``dcfg.edit_mask_scale`` (1-based) is bilinearly resized to each scale.
    """
    if src_text_cond is None:
        raise ValueError('ca_diff_edit requires a source prompt (use --source_prompt_file or --source_prompt)')
    if dcfg.token_mode not in ('all', 'shared', 'unmatched'):
        raise ValueError("token_mode must be 'all', 'shared' or 'unmatched'")
    if dcfg.mask_combine not in ('none', 'given', 'bound'):
        raise ValueError("mask_combine must be 'none', 'given' or 'bound'")
    if dcfg.drop_mode not in ('auto', 'abs', 'relative'):
        raise ValueError("drop_mode must be 'auto', 'abs' or 'relative'")
    device = src_bits[0].device
    n = len(scale_schedule)
    gamma = int(cfg.gamma)
    selected_labels = [int(s) for s in dcfg.scales]
    selected_si = sorted(set(s - 1 for s in selected_labels if 1 <= s <= n))
    mask_scale_1b = int(dcfg.edit_mask_scale)
    if mask_scale_1b == 0:
        # per-scale CA masks: compute the edit scales (plus coarse prefix scales if present)
        if not selected_si:
            selected_si = list(range(n))
    else:
        if mask_scale_1b < 1 or mask_scale_1b > n:
            mask_scale_1b = n
        if (mask_scale_1b - 1) not in selected_si:
            selected_si = sorted(set(selected_si + [mask_scale_1b - 1]))
    if not selected_si:
        selected_si = [n - 1]
    if dcfg.multiscale:
        coarse_si_sel = [int(s) - 1 for s in dcfg.coarse_scales if 1 <= int(s) <= n]
        selected_si = sorted(set(list(selected_si) + coarse_si_sel))

    diff = cross_attention_diff_masks(
        model, vae, scale_schedule, vae_scale_schedule, src_bits, src_text_cond, tgt_text_cond,
        src_token_ids=src_token_ids, tgt_token_ids=tgt_token_ids, selected_si=selected_si,
        layer_start=dcfg.layer_start, layer_end=dcfg.layer_end, quantile=dcfg.quantile,
        token_mode=dcfg.token_mode, special_ids=special_ids,
        src_token_texts=src_token_texts, tgt_token_texts=tgt_token_texts,
        smooth_sigma=dcfg.smooth_sigma, signal=dcfg.signal, fuse_weight=dcfg.fuse_weight)
    if dcfg.multiscale and diff.get('masks'):
        ms_si = (mask_scale_1b - 1 if mask_scale_1b > 0 and (mask_scale_1b - 1) in diff['masks']
                 else max(diff['masks'].keys()))
        ms_coarse = [int(s) - 1 for s in dcfg.coarse_scales
                     if 1 <= int(s) <= n and (int(s) - 1) in diff['masks'] and (int(s) - 1) != ms_si]
        if ms_coarse:
            ms = multiscale_fuse_maps(
                diff, ms_si, ms_coarse, signal=dcfg.signal,
                coarse_weight=dcfg.coarse_weight, quantile=dcfg.quantile)
            diff['multiscale'] = ms
            diff['masks'][ms_si] = ms['mask']
            diff['diff_norm'][ms_si] = ms['norm']
            diff['diffs'][ms_si] = ms['raw']

    # source cache under the source prompt (teacher-forced source bits)
    cache = build_source_cache(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                               src_text_cond[0], device, capture_attn=False)

    # target prompt + null prompt (Infinity CFG pair)
    kv_tgt_raw, lens_t = tgt_text_cond[0], tgt_text_cond[1]
    lt = int(lens_t[0])
    cond_tgt, kvp_tgt = _encode_text(model, kv_tgt_raw)
    kv_null_raw = model.cfg_uncond[:lt].to(device=kv_tgt_raw.device, dtype=kv_tgt_raw.dtype)
    cond_null, kvp_null = _encode_text(model, kv_null_raw)
    kvp_tgt, kvp_null = kvp_tgt.float(), kvp_null.float()
    cond = torch.cat([cond_tgt.float(), cond_null.float()], dim=0)
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond.float()).float().contiguous()
    packed_rows = _pack([kvp_tgt, kvp_null])

    mask_hw = mask_hw.to(device)
    H, W = int(mask_hw.shape[0]), int(mask_hw.shape[1])
    base_mask_pix = None
    if dcfg.mask_combine == 'given':
        base_mask_pix = mask_hw > 0.5
    elif dcfg.mask_combine == 'bound':
        base_mask_pix = _allowed_mask(mask_hw, cfg).bool()

    # reference mask for the pixel-grid target mask output
    if mask_scale_1b == 0:
        ref_si_out = max(diff['masks'].keys())
    else:
        ref_si_out = mask_scale_1b - 1 if (mask_scale_1b - 1) in diff['masks'] else max(diff['masks'].keys())
    ref_mask_out = torch.from_numpy(diff['masks'][ref_si_out].astype(np.float32)).to(device)
    target_pix = F.interpolate(ref_mask_out[None, None], size=(H, W), mode='bilinear',
                               align_corners=False)[0, 0] > 0.5
    if base_mask_pix is not None:
        target_pix = target_pix & base_mask_pix

    def _scale_ca_mask(si: int, pn_h: int, pn_w: int) -> torch.Tensor:
        if mask_scale_1b == 0 and si in diff['masks']:
            m = torch.from_numpy(diff['masks'][si].astype(np.float32)).to(device)
        else:
            ref_si = (mask_scale_1b - 1) if (mask_scale_1b > 0 and (mask_scale_1b - 1) in diff['masks']) \
                else max(diff['masks'].keys())
            m = torch.from_numpy(diff['masks'][ref_si].astype(np.float32)).to(device)
            if tuple(m.shape) != (pn_h, pn_w):
                m = F.interpolate(m[None, None], size=(pn_h, pn_w), mode='bilinear',
                                  align_corners=False)[0, 0]
        spatial = m > 0.5
        if base_mask_pix is not None:
            spatial = spatial & (_frac_mask(base_mask_pix.float(), pn_h, pn_w) > 0.5)
        return spatial.bool()

    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up
    self_ctx = _SelfCtx(scale_schedule, rope_grid)
    chunks = _chunks(model)
    cfg_vals = _per_scale(cfg.cfg, n)
    tau_vals = _per_scale(cfg.tau_temp, n)
    rng = None
    if cfg.seed is not None:
        model.rng.manual_seed(cfg.seed)
        rng = model.rng

    _reset_kv_cache(model, True)
    stage = cond.unsqueeze(1) + model.pos_start.expand(2, 1, -1)
    summed_e = None
    log_scales, mask_maps, target_cell_maps = [], [], []
    try:
        for si, pn in enumerate(scale_schedule):
            pn_h, pn_w = int(pn[1]), int(pn[2])
            _, vh, vw = vae_scale_schedule[si]
            self_ctx.si = si
            stage = stage.float()
            spatial = _scale_ca_mask(si, pn_h, pn_w)
            layer_idx = 0
            for chunk_idx, chunk in enumerate(chunks):
                if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                        or not model.add_lvl_embeding_only_first_block):
                    stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    def ca_fn(b, xn):
                        return b.ca(xn, packed_rows).float()
                    stage = _block_forward(blk, stage, gss, scale_schedule, rope_grid, si,
                                           self_ctx, layer_idx, ca_fn)
                    layer_idx += 1

            logits_rows = model.get_logits(stage, cond).float()
            raw_e, raw_u = logits_rows[0:1], logits_rows[1:2]
            bits_src = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            b_tok = cache['src_tok'][si].to(device)
            L, n_bits = b_tok.shape
            info = dict(si=si, scale=int(si + 1), grid=[pn_h, pn_w], reused=bool(si < gamma),
                        phase='frozen' if si < gamma else 'ca_diff_aredit_flip',
                        edit_frac=0.0, drop_mean=0.0,
                        spatial_frac=float(spatial.float().mean().item()),
                        edit_map=np.zeros((pn_h, pn_w), np.float32))

            if si < gamma:
                bits_edit = bits_src
                edit_map_np = np.zeros((pn_h, pn_w), np.float32)
            else:
                logits_e = raw_e.mul(1.0 / max(tau_vals[si], 1e-8))
                logits_u = raw_u.mul(1.0 / max(tau_vals[si], 1e-8))
                w_cfg = cfg_vals[si]
                logits = w_cfg * logits_e + (1.0 - w_cfg) * logits_u if w_cfg != 1.0 else logits_e
                idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                    logits.reshape(1, -1, 2), rng=rng, top_k=cfg.top_k, top_p=cfg.top_p,
                    num_samples=1)[:, :, 0]
                idx = idx.reshape(1, pn_h, pn_w, -1)
                idx_flat = idx.reshape(L, n_bits)
                pe = raw_e.reshape(L, n_bits, 2).softmax(-1)
                p_tgt_src = pe.gather(-1, b_tok.unsqueeze(-1)).squeeze(-1)
                p_src = cache['p_src'][si].to(device)
                drop = p_src - p_tgt_src
                spatial_flat = spatial.reshape(-1)
                spatial_bits = spatial_flat.unsqueeze(-1).expand_as(drop).bool()
                tau_abs = float(cfg.tau_drop)
                q_keep = float(min(max(dcfg.drop_quantile, 0.0), 1.0))
                inside_flat = spatial_bits.reshape(-1)
                cand_idx = torch.nonzero(inside_flat, as_tuple=False).reshape(-1)
                n_cand = int(cand_idx.numel())
                n_select = int(np.ceil((1.0 - q_keep) * n_cand)) if n_cand > 0 else 0
                n_select = max(1, n_select) if n_cand > 0 else 0
                edit_mask_rel = torch.zeros_like(spatial_bits)
                rel_thr = 0.0
                if n_cand > 0:
                    scores = drop.reshape(-1)[cand_idx].float()
                    k = min(n_select, n_cand)
                    top_vals, top_pos = torch.topk(scores, k=k)
                    sel_idx = cand_idx[top_pos]
                    edit_mask_rel.view(-1)[sel_idx] = True
                    rel_thr = float(top_vals[-1].item())
                edit_mask_abs = spatial_bits & (drop > tau_abs)
                if not dcfg.drop_gate:
                    edit_mask = spatial_bits
                    drop_thr = 0.0
                elif dcfg.drop_mode == 'abs':
                    edit_mask = edit_mask_abs
                    drop_thr = tau_abs
                elif dcfg.drop_mode == 'relative':
                    edit_mask = edit_mask_rel
                    drop_thr = rel_thr
                else:  # auto: use absolute tau if it selects at least the top-q fraction
                    edit_mask = (edit_mask_abs if int(edit_mask_abs.sum().item()) >= n_select
                                 else edit_mask_rel)
                    drop_thr = (tau_abs if int(edit_mask_abs.sum().item()) >= n_select else rel_thr)
                info['drop_threshold'] = float(drop_thr)
                info['drop_inside_max'] = float(drop[spatial_bits].max().item()) if n_cand else 0.0
                info['drop_candidates'] = int(n_cand)
                info['drop_selected_frac'] = float(edit_mask.float().mean().item())
                info['target_flip_frac'] = float((idx_flat != b_tok).float().mean().item())
                b_tok_view = b_tok.view(1, pn_h, pn_w, -1).to(idx.dtype)
                tok = torch.where(edit_mask.view(1, pn_h, pn_w, -1), idx, b_tok_view)
                flip_final = (tok.reshape(L, n_bits) != b_tok).float().mean(-1).view(pn_h, pn_w)
                edit_map_np = _to_np(flip_final)
                info['edit_frac'] = float(flip_final.mean().item())
                info['drop_mean'] = float(drop.mean().item())
                info['edit_map'] = edit_map_np
                tok = tok
                if model.apply_spatial_patchify:
                    tok = F.pixel_shuffle(tok.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
                bits_edit = tok.unsqueeze(1)

            log_scales.append(info)
            mask_maps.append(edit_map_np)
            target_cell_maps.append(_to_np(spatial.float()))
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
    target_np = _to_np(target_pix.float())
    meta = dict(
        pipeline='ca_diff', gamma=gamma,
        ca_diff=dict(
            scales=[int(s + 1) for s in selected_si],
            layer_start=int(diff['meta']['layer_start']),
            layer_end=int(diff['meta']['layer_end']),
            quantile=float(dcfg.quantile),
            smooth_sigma=float(dcfg.smooth_sigma),
            signal=dcfg.signal, fuse_weight=float(dcfg.fuse_weight),
            multiscale=bool(dcfg.multiscale),
            coarse_scales=[int(s) for s in dcfg.coarse_scales],
            coarse_weight=float(dcfg.coarse_weight),
            token_mode=dcfg.token_mode,
            edit_mask_scale=int(mask_scale_1b),
            mask_combine=dcfg.mask_combine,
            drop_gate=bool(dcfg.drop_gate),
            drop_mode=dcfg.drop_mode,
            drop_quantile=float(dcfg.drop_quantile),
            tau_drop=float(cfg.tau_drop),
            pairs=int(diff['meta']['pairs']),
            unmatched_tgt=int(diff['meta']['unmatched_tgt']),
            unmatched_src=int(diff['meta']['unmatched_src']),
            scale_meta={int(k + 1): v for k, v in diff['scales'].items()},
        ),
        target_mask_area=float((target_np > 0.5).mean()),
    )
    return dict(
        edited=edited, recon=cache['recon'], mask=target_np, target_mask=target_np,
        mask0=_to_np(mask_hw.cpu() if torch.is_tensor(mask_hw) else mask_hw), mask_bound=target_np,
        scales=log_scales, mask_maps=mask_maps, target_cell_maps=target_cell_maps,
        ca_diff=dict(diffs=diff['diffs'], diff_norm=diff['diff_norm'], masks=diff['masks'],
                     scales=diff['scales'], meta=diff['meta']),
        align_map={}, meta=meta,
    )


@torch.no_grad()
def adaptive_aredit_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                         tgt_text_cond, mask_hw, cfg: AREditConfig,
                         cue_token_ids: Optional[Sequence[int]] = None,
                         src_token_ids: Optional[Sequence[int]] = None,
                         tgt_token_ids: Optional[Sequence[int]] = None):
    """Adaptive retain-object editing on IMBA inputs: source image + given mask + target prompt.

    Reference pass: teacher-force source bits under either
      * cfg.ref_conditioning='null': Infinity null text prompt, or
      * cfg.ref_conditioning='mask': masked source-image tokens + null text.
    Scales 1-2 are frozen to source bits. Scale 3/4 behaviour follows cfg.approach:
      Approach 1: decide from source bits + target prompt whether scale 3 is kept (target mask starts
                  at scale 4) or flipped (target mask starts at scale 3); scale 4 always flips by prompt.
      Approach 2: scale 3 source-dominant with a small flip budget, scale 4 a larger flip budget;
                  target mask starts at scale 3.
    Scales 4..6 (and later scales with frozen mask) keep identity by source-bit reassembly while the
    target cell mask is refined with the add/keep/remove cell algorithm and the schedule weights
    (A->B->C->C from scale 3, A->B->C from scale 4). By default (cfg.mask_signal_mode='target_conf')
    the mask support uses ONLY target confidence for source bits p_tgt[source_bit]; cfg.mask_signal_mode
    ='all3' also includes target-prompt CA and confident flip density. Mask stops updating after scale 6;
    scales 7-13 continue target-prompt reassembly inside the frozen target mask.

    Returns dict with edited/recon uint8 images, mask (final target mask), target_mask, mask0,
    mask_bound, per-scale stats, mask_maps (flipped-bit fraction per scale), target_cell_maps,
    and meta (conditioning/decision/schedule info).
    """
    device = mask_hw.device
    n = len(scale_schedule)
    if cfg.ref_conditioning not in ('null', 'mask'):
        raise ValueError("ref_conditioning must be 'null' or 'mask'")
    if int(cfg.approach) not in (1, 2):
        raise ValueError('approach must be 1 or 2')
    if cfg.approach1_force not in ('auto', 'edit', 'keep'):
        raise ValueError("approach1_force must be 'auto', 'edit' or 'keep'")
    if cfg.mask_signal_mode not in ('target_conf', 'all3'):
        raise ValueError("mask_signal_mode must be 'target_conf' or 'all3'")
    conf_only = cfg.mask_signal_mode == 'target_conf'
    capture_ca = not conf_only
    freeze = max(0, min(n, int(cfg.freeze_scales)))
    freeze_scale = max(1, min(n, int(cfg.mask_freeze_scale)))
    mask_start_limit = max(freeze + 1, 3)          # mask work begins at scale 3 (1-based) at the earliest

    # ---- target + null text conditioning
    kv_tgt_raw, lens_t = tgt_text_cond[0], tgt_text_cond[1]
    lt = int(lens_t[0])
    cond_tgt, kvp_tgt = _encode_text(model, kv_tgt_raw)
    kv_null_raw = model.cfg_uncond[:lt].to(device=kv_tgt_raw.device, dtype=kv_tgt_raw.dtype)
    cond_null, kvp_null = _encode_text(model, kv_null_raw)
    cond_tgt, cond_null = cond_tgt.float(), cond_null.float()
    kvp_tgt, kvp_null = kvp_tgt.float(), kvp_null.float()
    n_rows = 2
    cond = torch.cat([cond_tgt, cond_null], dim=0).float()
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond.float()).float().contiguous()
    packed_rows = _pack([kvp_tgt, kvp_null])
    packed_null = _pack([kvp_null])

    # ---- reference pass: image-only source bit confidence (null or mask conditioning)
    mask_cond_meta: Dict = dict(ref_conditioning='null', ref_scale=None, n_img_tokens=0, n_text_tokens=lt,
                                alpha=0.0, mask_thresh=None)
    if cfg.ref_conditioning == 'mask':
        cond_src, kvp_src, mask_cond_meta = build_mask_conditioning(
            model, vae, scale_schedule, vae_scale_schedule, src_bits, mask_hw, device, cfg,
            cond_null, kvp_null)
        cache = build_source_cache(model, vae, scale_schedule, vae_scale_schedule, src_bits, None,
                                   device, capture_attn=False, cond_kv=(cond_src, kvp_src))
    else:
        cache = build_source_cache(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                                   kv_null_raw, device, capture_attn=False)

    # ---- masks: bound = loose allowed region; target mask T starts at M0 inside bound
    bound_pix = _allowed_mask(mask_hw.to(device), cfg).bool()
    target_pix = (mask_hw.to(device) > 0.5) & bound_pix
    if not bool(target_pix.any()):
        target_pix = bound_pix.clone()
    H, W = int(target_pix.shape[0]), int(target_pix.shape[1])
    remove_count = torch.zeros((H, W), dtype=torch.int32, device=device)
    support_pix = None
    target_cell_maps: List[np.ndarray] = []

    # target text cue tokens for the cross-attention signal
    if cue_token_ids is None or len(cue_token_ids) == 0:
        cue_ids = list(range(max(kvp_tgt.shape[0] - 1, 1)))
    else:
        cue_ids = [int(i) for i in cue_token_ids if 0 <= int(i) < kvp_tgt.shape[0]]
    if not cue_ids:
        cue_ids = list(range(kvp_tgt.shape[0]))

    rope_grid = model.rope2d_freqs_grid
    up_mode = vae.quantizer.z_interplote_up
    self_ctx = _SelfCtx(scale_schedule, rope_grid)
    chunks = _chunks(model)
    cfg_vals = _per_scale(cfg.cfg, n)
    tau_vals = _per_scale(cfg.tau_temp, n)
    rng = None
    if cfg.seed is not None:
        model.rng.manual_seed(cfg.seed)
        rng = model.rng

    # mask schedule starts at scale 3 for Approach 2; Approach 1 decides at scale 3.
    mask_start_1based: Optional[int] = None
    weights_by_scale: Dict[int, float] = {}
    if int(cfg.approach) == 2:
        mask_start_1based = max(3, freeze + 1)
        weights_by_scale = mask_schedule_weights(mask_start_1based, freeze_scale,
                                                 cfg.mask_schedule_a, cfg.mask_schedule_b, cfg.mask_schedule_c)
    s3_decision: Optional[Dict] = None
    meta: Dict = dict(pipeline='adaptive', ref_conditioning=cfg.ref_conditioning,
                      ref_mask=mask_cond_meta, approach=int(cfg.approach), freeze_scales=freeze,
                      mask_freeze_scale=freeze_scale, mask_signal_mode=cfg.mask_signal_mode,
                      approach2_s3_budget=float(cfg.approach2_s3_budget),
                      approach2_s4_budget=float(cfg.approach2_s4_budget),
                      approach2_flip_tau=float(cfg.approach2_flip_tau),
                      target_mask_area=float(target_pix.float().mean().item()),
                      mask_schedule={}, s3_decision=None)

    log_scales = []
    mask_maps = []
    _reset_kv_cache(model, True)
    stage = cond.unsqueeze(1) + model.pos_start.expand(n_rows, 1, -1)
    summed_e = None
    try:
        for si, pn in enumerate(scale_schedule):
            _, vh, vw = vae_scale_schedule[si]
            pn_h, pn_w = int(pn[1]), int(pn[2])
            self_ctx.si = si
            stage = stage.float()
            scale_1b = si + 1
            do_mask_scale = (scale_1b >= mask_start_limit and scale_1b <= freeze_scale)
            ca_acc = {'sum': None, 'cnt': 0}
            layer_idx = 0
            for chunk_idx, chunk in enumerate(chunks):
                if ((model.add_lvl_embeding_only_first_block and chunk_idx == 0)
                        or not model.add_lvl_embeding_only_first_block):
                    stage = model.add_lvl_embeding(stage, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    def ca_fn(b, xn, _si=si, _li=layer_idx):
                        if (capture_ca and do_mask_scale
                                and (mask_start_1based is None or _si + 1 >= mask_start_1based)
                                and cfg.mask_ca_layer_start <= _li < cfg.mask_ca_layer_end):
                            attn = ca_probs(b, xn[:1], kvp_tgt)                # [H, L, N]
                            if cfg.mask_ca_mode == 'token':
                                per = token_maps(attn, cue_ids)                # [H, L]
                            else:
                                per = attn[..., cue_ids].sum(-1)
                            a = per.mean(0)                                    # [L]
                            ca_acc['sum'] = a if ca_acc['sum'] is None else ca_acc['sum'] + a
                            ca_acc['cnt'] += 1
                        return b.ca(xn, packed_rows).float()
                    stage = _block_forward(blk, stage, gss, scale_schedule, rope_grid, si,
                                           self_ctx, layer_idx, ca_fn)
                    layer_idx += 1

            logits_rows = model.get_logits(stage, cond).float()
            raw_e, raw_u = logits_rows[0:1], logits_rows[1:2]
            bits_src = src_bits[si].to(device).reshape(1, 1, vh, vw, -1)
            b_tok = cache['src_tok'][si].to(device)                            # [L, d']
            L, n_bits = b_tok.shape
            info = dict(si=si, scale=scale_1b, grid=[pn_h, pn_w], reused=False, phase='frozen',
                        edit_frac=0.0, flip_frac=0.0, drop_mean=0.0,
                        edit_map=np.zeros((pn_h, pn_w), np.float32),
                        target_mask_area=float(target_pix.float().mean().item()))

            if si < freeze:
                # Freeze scales 1-2 exactly to source bits.
                bits_edit = bits_src
                edit_map_np = np.zeros((pn_h, pn_w), np.float32)
            else:
                # ---- target sampling (CFG + temperature + top-k/top-p)
                logits_e = raw_e.mul(1.0 / max(tau_vals[si], 1e-8))
                logits_u = raw_u.mul(1.0 / max(tau_vals[si], 1e-8))
                w_cfg = cfg_vals[si]
                logits = w_cfg * logits_e + (1.0 - w_cfg) * logits_u if w_cfg != 1.0 else logits_e
                idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                    logits.reshape(1, -1, 2), rng=rng, top_k=cfg.top_k, top_p=cfg.top_p,
                    num_samples=1)[:, :, 0]
                idx = idx.reshape(1, pn_h, pn_w, -1)
                idx_flat = idx.reshape(L, n_bits)
                pe = raw_e.reshape(L, n_bits, 2).softmax(-1)
                p_tgt_src = pe.gather(-1, b_tok.unsqueeze(-1)).squeeze(-1)      # [L,d]
                p_src = cache['p_src'][si].to(device)
                drop = p_src - p_tgt_src                                        # AREdit probability drop
                p_tgt_new = pe.gather(-1, idx_flat.unsqueeze(-1)).squeeze(-1)   # target confidence in sampled bit
                flip_raw = idx_flat != b_tok
                flip_conf_bits = flip_raw.float() * p_tgt_new
                token_flip_conf = flip_conf_bits.mean(-1)                       # [L]
                token_flip_frac = flip_raw.float().mean(-1)
                token_src_conf = p_tgt_src.mean(-1)                             # [L]
                token_drop_frac = (drop > float(cfg.tau_drop)).float().mean(-1)
                src_conf_map = token_src_conf.view(pn_h, pn_w)
                conf_change_map = (1.0 - src_conf_map).clamp(0.0, 1.0)
                flip_conf_map = token_flip_conf.view(pn_h, pn_w).clamp(0.0, 1.0)
                drop_frac_map = token_drop_frac.view(pn_h, pn_w)
                if ca_acc['sum'] is not None and ca_acc['cnt'] > 0:
                    ca_map = (ca_acc['sum'] / ca_acc['cnt']).view(pn_h, pn_w)
                else:
                    ca_map = torch.zeros((pn_h, pn_w), device=device, dtype=torch.float32)
                bound_cell = _frac_mask(bound_pix.float(), pn_h, pn_w) > 0.0
                if not bool(bound_cell.any()):
                    bound_cell = torch.ones((pn_h, pn_w), dtype=torch.bool, device=device)
                if conf_only:
                    # target-confidence-only mask signal: use p_tgt[source_bit] only
                    support_sig = _domain_minmax(conf_change_map, domain=bound_cell)
                else:
                    support_sig = combine_mask_signals(
                        ca_map, conf_change_map, flip_conf_map,
                        (cfg.mask_w_ca, cfg.mask_w_conf, cfg.mask_w_flip), domain=bound_cell)

                # ---- Approach 1 scale-3 decision (source image + target prompt signals)
                allow_scale3_edit = True
                if int(cfg.approach) == 1 and scale_1b == 3:
                    active = bound_cell
                    disagree = (1.0 - token_src_conf.view(pn_h, pn_w))[active].mean()
                    flip_cf = token_flip_conf.view(pn_h, pn_w)[active].mean()
                    drop_fr = drop_frac_map[active].mean()
                    decision_score = (disagree + flip_cf + drop_fr) / 3.0
                    if cfg.approach1_force == 'edit':
                        edit_s3 = True
                    elif cfg.approach1_force == 'keep':
                        edit_s3 = False
                    else:
                        edit_s3 = bool(float(decision_score.item()) >= float(cfg.approach1_s3_thresh))
                    s3_decision = dict(
                        disagree=float(disagree.item()), flip_conf=float(flip_cf.item()),
                        drop_frac=float(drop_fr.item()), score=float(decision_score.item()),
                        threshold=float(cfg.approach1_s3_thresh), edit_s3=edit_s3,
                        forced=cfg.approach1_force,
                    )
                    meta['s3_decision'] = s3_decision
                    if edit_s3:
                        mask_start_1based = 3
                        weights_by_scale = mask_schedule_weights(
                            3, freeze_scale, cfg.mask_schedule_a, cfg.mask_schedule_b, cfg.mask_schedule_c)
                    else:
                        mask_start_1based = 4
                        weights_by_scale = mask_schedule_weights(
                            4, freeze_scale, cfg.mask_schedule_a, cfg.mask_schedule_b, cfg.mask_schedule_c)
                    meta['mask_schedule'] = {int(k): float(v) for k, v in weights_by_scale.items()}
                    allow_scale3_edit = edit_s3

                # ---- per-scale add/keep/remove target-mask update (3 model signals)
                mask_updated = False
                mask_update_info = None
                if (mask_start_1based is not None and scale_1b in weights_by_scale
                        and scale_1b >= mask_start_1based):
                    w_mask = float(weights_by_scale[scale_1b])
                    target_pix, support_pix, remove_count, mask_update_info = update_target_mask_cells(
                        target_pix, bound_pix, support_sig, w_mask, support_pix, remove_count,
                        thresh_add=cfg.mask_thresh_add, thresh_keep=cfg.mask_thresh_keep,
                        thresh_remove=cfg.mask_thresh_remove, persist=cfg.mask_persist)
                    mask_updated = True
                    info['mask_weight'] = w_mask
                    info['mask_update'] = mask_update_info
                    info['support_mean'] = float(support_sig.mean().item())
                    # store signal maps for diagnostics/HTML later
                    info['signal_conf_change'] = _to_np(conf_change_map)
                    if not conf_only:
                        info['signal_ca'] = _to_np(ca_map)
                        info['signal_flip_conf'] = _to_np(flip_conf_map)
                    info['signal_support'] = _to_np(support_sig)

                # ---- flip selection: gated to current target mask T
                if bool(target_pix.any()):
                    gate_tok = _frac_mask(target_pix.float(), pn_h, pn_w).flatten() > 0.5
                else:
                    gate_tok = _frac_mask(bound_pix.float(), pn_h, pn_w).flatten() > 0.5
                strong_drop = drop > float(cfg.tau_drop)
                coarse_tau = min(float(cfg.tau_drop), float(cfg.approach2_flip_tau))
                strong_drop_coarse = drop > coarse_tau
                if scale_1b == 3 and int(cfg.approach) == 1 and not allow_scale3_edit:
                    flip_bits = torch.zeros_like(strong_drop, dtype=torch.bool)
                    info['phase'] = 'scale3_kept'
                elif scale_1b == 3 and int(cfg.approach) == 1 and allow_scale3_edit:
                    # Approach 1 edit scale 3: flip bits supported by target prompt inside target mask
                    flip_bits = strong_drop & gate_tok.unsqueeze(-1)
                    info['phase'] = 'approach1_scale3_edit'
                elif scale_1b == 3 and int(cfg.approach) == 2:
                    # Approach 2 scale 3: source-dominant + original low flip budget/threshold
                    sel_tok = _select_budget_tokens(token_flip_conf, gate_tok, cfg.approach2_s3_budget)
                    flip_bits = strong_drop & sel_tok.unsqueeze(-1) & gate_tok.unsqueeze(-1)
                    info['phase'] = 'approach2_scale3_budget'
                    info['flip_budget'] = float(cfg.approach2_s3_budget)
                    info['flip_tau'] = float(cfg.tau_drop)
                    info['selected_tokens'] = int(sel_tok.sum().item())
                elif scale_1b == 4 and int(cfg.approach) == 1:
                    # Approach 1 scale 4: flip bits by target prompt inside target mask
                    flip_bits = strong_drop & gate_tok.unsqueeze(-1)
                    info['phase'] = 'approach1_scale4_flip'
                elif scale_1b == 4 and int(cfg.approach) == 2:
                    # Approach 2 scale 4: high flip freedom for pose change
                    sel_tok = _select_budget_tokens(token_flip_conf, gate_tok, cfg.approach2_s4_budget)
                    flip_bits = strong_drop_coarse & sel_tok.unsqueeze(-1) & gate_tok.unsqueeze(-1)
                    info['phase'] = 'approach2_scale4_budget'
                    info['flip_budget'] = float(cfg.approach2_s4_budget)
                    info['flip_tau'] = coarse_tau
                    info['selected_tokens'] = int(sel_tok.sum().item())
                else:
                    # scales 5-6 identity-preserving refinement and scales 7-13 fine details:
                    # AREdit bit reassembly inside frozen/current target mask (default = source bits)
                    flip_bits = strong_drop & gate_tok.unsqueeze(-1)
                    info['phase'] = 'reassembly_refine' if scale_1b <= freeze_scale else 'reassembly_frozen'

                tok_flat = torch.where(flip_bits, idx_flat, b_tok).view(1, pn_h, pn_w, -1)
                flip_final = (tok_flat.reshape(L, n_bits) != b_tok).float().mean(-1).view(pn_h, pn_w)
                edit_map_np = _to_np(flip_final)
                info['edit_frac'] = float(flip_final.mean().item())
                info['flip_frac'] = float(flip_final.mean().item())
                info['proposed_flip_frac'] = float(token_flip_frac.mean().item())
                info['drop_mean'] = float(drop.mean().item())
                info['edit_map'] = edit_map_np
                info['mask_updated'] = mask_updated
                if mask_update_info is not None:
                    info['mask_update'] = mask_update_info
                tok = tok_flat
                if model.apply_spatial_patchify:
                    tok = F.pixel_shuffle(tok.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
                bits_edit = tok.unsqueeze(1)

            info['target_mask_area'] = float(target_pix.float().mean().item())
            log_scales.append(info)
            mask_maps.append(edit_map_np)
            target_cell_maps.append(_to_np(_frac_mask(target_pix.float(), pn_h, pn_w)))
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
    target_np = _to_np(target_pix.float())
    meta['target_mask_area'] = float((target_np > 0.5).mean())
    meta['mask_schedule'] = {int(k): float(v) for k, v in weights_by_scale.items()}
    if mask_start_1based is not None:
        meta['mask_start_scale'] = int(mask_start_1based)
    return dict(edited=edited, recon=cache['recon'], mask=target_np, target_mask=target_np,
                mask0=_to_np(mask_hw), mask_bound=_to_np(bound_pix.float()),
                scales=log_scales, mask_maps=mask_maps, target_cell_maps=target_cell_maps,
                align_map={}, meta=meta)
