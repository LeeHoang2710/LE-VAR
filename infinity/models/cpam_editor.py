"""
Masked image editing for Infinity (scale-wise text-to-image VAR): coarse-to-fine editing, derived from CPAM.

Design and findings: docs/CPAM_VAR_EDITING.md

Coarse-to-fine editing (default EditConfig):
    coarse scales  target prompt on every token (the mask cannot be resolved on a 1x1 / 2x2 / 4x4 grid)
    every scale    background from the source: each residual is upsampled to the finest VAE grid and blended there
                   with the full-resolution mask, so the background of the running sum is exactly the source's
    later scales   identity: object tokens also attend to the source object's K/V (soft retain), once the new
                   pose is fixed (retain_start_scale) and only in blocks >= retain_start_layer
Original CPAM port: route=True, retain_mode='hard', retain_start_scale=2, blend_bg=False, keep_scales=0.

Batch rows (B = 1 image):
    row 0  E   edit stream, target prompt (route=True: target on foreground tokens, null on background tokens)
    row 1  U   edit stream, null prompt (unconditional half of CFG)
    row 2  S   source stream, null prompt, teacher-forced with the source bits; never sampled, provides K/V

Rows E and U always receive the same image tokens (the shared edited running sum F').
Row S always receives the source running sum F_src.

The model's own modules are not modified: the block / self-attention / head computations are re-implemented
here (inference path only) so the original Infinity code keeps its behaviour.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention as slow_attn

from infinity.models.basic import AdaLNBeforeHead, apply_rotary_emb
from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_

ROW_E, ROW_U, ROW_S = 0, 1, 2
EDIT_ROWS = slice(0, 2)      # rows E and U


# ---------------------------------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class EditConfig:
    cfg: Union[float, Sequence[float]] = 3.0        # CFG scale w (one value or one per scale)
    tau: Union[float, Sequence[float]] = 1.0        # temperature (one value or one per scale)
    top_k: int = 900
    top_p: float = 0.97
    seed: Optional[int] = 0

    # Prompt routing. False (coarse-to-fine): target prompt on every token of row E, through all paths (SOS, AdaLN,
    # cross-attention, head); the mask acts only through the background blend and retain. True (original CPAM):
    # target prompt on foreground tokens, null on background tokens, background queries attend to the source
    # background K/V. Routing uses each scale's own grid, where coarse scales cannot resolve the mask.
    route: bool = False

    # Identity (self-attention to the source object), for records with retain_object.
    retain_object: bool = False
    retain_mode: str = 'soft'           # 'soft': own K/V + source object K/V; 'hard' (CPAM): source object K/V only
    retain_start_scale: int = 8         # s_q: first scale (8 = 24x24 at 1M px, after the new pose is fixed)
    retain_start_layer: int = 14        # l_q: first block (blocks 24+ alone have almost no effect)
    retain_src_min_scale: int = 8       # attend only to source object keys of scales >= this (0 = all scales)

    # mask -> token thresholds (on each scale's own grid)
    q_fg_thresh: float = 0.0            # query is foreground if frac > q_fg_thresh
    k_obj_thresh: float = 0.5           # key is object if frac > k_obj_thresh
    k_bg_thresh: float = 0.0            # key is background if frac <= k_bg_thresh (route=True only)

    # Background preservation (VAR only, not in CPAM)
    keep_scales: int = 2                # copy the source residual for scales < keep_scales (global colour / layout)
    blend_bg: bool = True               # blend each upsampled residual with the source on the finest grid

    # Expand variant (CPAM mask refinement from cross-attention maps)
    expand: bool = False
    refine_start_scale: int = 3
    refine_thresh: float = 0.45


def _per_scale(v, n) -> List[float]:
    if isinstance(v, (int, float)):
        return [float(v)] * n
    v = list(v)
    if len(v) == 1:
        return [float(v[0])] * n
    assert len(v) >= n, f'need {n} values, got {len(v)}'
    return [float(x) for x in v[:n]]


# ---------------------------------------------------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------------------------------------------------
def load_cpam_mask(path: str) -> np.ndarray:
    """Read a CPAM mask exactly like cpam_script/image_utils.read_mask: channel 1 if RGBA, else channel 0, > 0."""
    from PIL import Image
    arr = np.array(Image.open(path))
    if arr.ndim == 2:
        ch = arr
    elif arr.shape[2] > 3:
        ch = arr[..., 1]
    else:
        ch = arr[..., 0]
    return ch > 0


def transform_mask(mask: np.ndarray, tgt_h: int, tgt_w: int) -> np.ndarray:
    """Same resize + center-crop as tools/run_infinity.transform, with nearest-neighbour resampling."""
    from PIL import Image
    height, width = mask.shape
    if width / height <= tgt_w / tgt_h:
        resized_width = tgt_w
        resized_height = int(tgt_w / (width / height))
    else:
        resized_height = tgt_h
        resized_width = int((width / height) * tgt_h)
    pil = Image.fromarray(mask.astype(np.uint8) * 255).resize((resized_width, resized_height), resample=Image.NEAREST)
    arr = np.array(pil)
    crop_y = (arr.shape[0] - tgt_h) // 2
    crop_x = (arr.shape[1] - tgt_w) // 2
    return arr[crop_y: crop_y + tgt_h, crop_x: crop_x + tgt_w] > 127


def dilate_mask(mask: torch.Tensor, scale: float) -> torch.Tensor:
    """CPAM's expand_mask: square dilation with kernel = int(sqrt(area) * scale)."""
    k = int(torch.sqrt(mask.float().sum()).item() * scale)
    if k <= 1:
        return mask.float()
    if k % 2 == 0:
        k += 1
    m = F.max_pool2d(mask.float()[None, None], kernel_size=k, stride=1, padding=k // 2)
    return m[0, 0]


class MaskPyramid:
    """
    Holds the pixel mask M (H x W, float {0,1}) and derives, for each scale, the query masks (current scale) and the
    key masks (concatenated over every cached scale). Masks of past scales are frozen once computed, so a refined M
    (Expand variant) only affects later scales. The background blend reads M on the finest grid (soft_on_grid).
    """

    def __init__(self, mask_hw: torch.Tensor, scale_schedule, cfg: EditConfig):
        self.base = mask_hw.float()
        self.scale_schedule = scale_schedule
        self.cfg = cfg
        self.k_obj: List[torch.Tensor] = []
        self.k_bg: List[torch.Tensor] = []
        # filled by prepare()
        self.si = -1
        self.q_fg_idx = self.q_bg_idx = None
        self.q_fg_bool = None
        self.key_obj = self.key_bg = None

    def frac(self, h: int, w: int) -> torch.Tensor:
        return F.interpolate(self.base[None, None], size=(h, w), mode='area')[0, 0]

    def prepare(self, si: int):
        assert si == len(self.k_obj), 'scales must be prepared in order'
        _, h, w = self.scale_schedule[si]
        frac = self.frac(h, w).flatten()
        q_fg = frac > self.cfg.q_fg_thresh
        self.k_obj.append(frac > self.cfg.k_obj_thresh)
        self.k_bg.append(frac <= self.cfg.k_bg_thresh)

        self.si = si
        self.q_fg_idx = q_fg.nonzero(as_tuple=True)[0]
        self.q_bg_idx = (~q_fg).nonzero(as_tuple=True)[0]
        self.q_fg_bool = q_fg.view(1, -1, 1)                  # [1, L, 1], broadcast over channels
        key_obj = torch.cat([ko if i >= self.cfg.retain_src_min_scale else torch.zeros_like(ko)
                             for i, ko in enumerate(self.k_obj)]).clone()
        key_bg = torch.cat(self.k_bg).clone()
        key_obj[0] = True                                     # SOS key always visible
        key_bg[0] = True
        self.key_obj, self.key_bg = key_obj, key_bg

    def soft_on_grid(self, h: int, w: int) -> torch.Tensor:
        """Fraction of each cell covered by the (current) mask, in [0, 1] (used for the background blend)."""
        return self.frac(h, w)


# ---------------------------------------------------------------------------------------------------------------------
# edit context (state shared by the re-implemented modules during one edit)
# ---------------------------------------------------------------------------------------------------------------------
class EditContext:
    def __init__(self, cfg: EditConfig, masks: MaskPyramid, scale_schedule, rope2d_freqs_grid,
                 gss3, cond3, ca_kv_rows, ca_kv_null1, kv_tgt_proj, obj_token_ids, ref_hw):
        self.cfg = cfg
        self.masks = masks
        self.scale_schedule = scale_schedule
        self.rope2d_freqs_grid = rope2d_freqs_grid
        self.gss3 = gss3                    # [3, 1, 6, C]: shared_ada_lin(cond) for rows (tgt, null, null)
        self.cond3 = cond3                  # [3, D]:       pooled text for rows (tgt, null, null)
        self.ca_kv_rows = ca_kv_rows        # packed text K/V for rows (tgt, null, null)
        self.ca_kv_null1 = ca_kv_null1      # packed text K/V, a single null row
        self.kv_tgt_proj = kv_tgt_proj      # [Lt, D] projected target text, for CA maps
        self.obj_token_ids = obj_token_ids
        self.si = 0
        # Expand: accumulated cross-attention object map on the pixel grid
        self.ref_hw = ref_hw
        self.ca_map_sum = None
        self.ca_map_cnt = 0

    def prompt_fg(self) -> torch.Tensor:
        """[1, L, 1] tokens of row E that get the target prompt: every token, or the foreground (route=True)."""
        fg = self.masks.q_fg_bool
        return fg if self.cfg.route else torch.ones_like(fg)

    def retain_active(self, layer_idx: int) -> bool:
        c = self.cfg
        return c.retain_object and self.si >= c.retain_start_scale and layer_idx >= c.retain_start_layer

    def collect_ca(self) -> bool:
        return self.cfg.expand and self.si >= self.cfg.refine_start_scale


# ---------------------------------------------------------------------------------------------------------------------
# re-implemented modules
# ---------------------------------------------------------------------------------------------------------------------
def _row_e_and_rest(t3: torch.Tensor, fg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    t3: [3, 1, C] values for rows (tgt, null, null).
    Returns row E's per-token value [1, L, C] (tgt on foreground, null on background) and rows U, S: [2, 1, C].
    """
    e = torch.where(fg, t3[0:1], t3[1:2])
    return e, t3[1:3]


def _modulate(xn: torch.Tensor, scale_e, shift_e, scale_r, shift_r) -> torch.Tensor:
    return torch.cat((xn[:1] * (scale_e + 1) + shift_e, xn[1:] * (scale_r + 1) + shift_r), dim=0)


def _rowmul(x: torch.Tensor, g_e, g_r) -> torch.Tensor:
    return torch.cat((x[:1] * g_e, x[1:] * g_r), dim=0)


def _masked_source_attn(q, k, v, q_idx, key_mask, scale):
    """Rows E and U: queries q_idx attend to the SOURCE row's cached K/V restricted to key_mask."""
    qs = q[EDIT_ROWS][:, :, q_idx]                         # [2, H, n, c]
    ks = k[ROW_S:ROW_S + 1][:, :, key_mask]                # [1, H, m, c]
    vs = v[ROW_S:ROW_S + 1][:, :, key_mask]
    ks = ks.expand(qs.shape[0], -1, -1, -1)
    vs = vs.expand(qs.shape[0], -1, -1, -1)
    return slow_attn(query=qs, key=ks, value=vs, scale=scale, attn_mask=None, dropout_p=0)


def _soft_source_attn(q, k, v, q_idx, key_mask, scale):
    """Rows E and U: queries q_idx attend to their OWN K/V (every cached scale) plus the source row's K/V in key_mask."""
    qs = q[EDIT_ROWS][:, :, q_idx]                         # [2, H, n, c]
    n_e = qs.shape[0]
    ks = torch.cat((k[EDIT_ROWS], k[ROW_S:ROW_S + 1][:, :, key_mask].expand(n_e, -1, -1, -1)), dim=2)
    vs = torch.cat((v[EDIT_ROWS], v[ROW_S:ROW_S + 1][:, :, key_mask].expand(n_e, -1, -1, -1)), dim=2)
    return slow_attn(query=qs, key=ks, value=vs, scale=scale, attn_mask=None, dropout_p=0)


def edited_self_attention(sa, x: torch.Tensor, ctx: EditContext, layer_idx: int) -> torch.Tensor:
    """SelfAttention.forward (inference, KV cache) + source-attention control for rows E and U."""
    assert not sa.using_flash, 'editor expects the non-flash self-attention layout (customized_flash_attn=False)'
    B, L, C = x.shape
    qkv = F.linear(input=x, weight=sa.mat_qkv.weight, bias=torch.cat((sa.q_bias, sa.zero_k_bias, sa.v_bias))).view(B, L, 3, sa.num_heads, sa.head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)     # [B, H, L, c]
    if sa.cos_attn:
        scale_mul = sa.scale_mul_1H11.clamp_max(sa.max_scale_mul).exp()
        q = F.normalize(q, dim=-1, eps=1e-12).mul(scale_mul).contiguous()
        k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
        v = v.contiguous()
    else:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    q, k = apply_rotary_emb(q, k, ctx.scale_schedule, ctx.rope2d_freqs_grid, sa.pad_to_multiplier, sa.rope2d_normalized_by_hw, ctx.si)

    # KV cache over scales (one cache per row; row S's cache is the source K/V)
    if sa.cached_k is None:
        sa.cached_k, sa.cached_v = k, v
    else:
        k = sa.cached_k = torch.cat((sa.cached_k, k), dim=2)
        v = sa.cached_v = torch.cat((sa.cached_v, v), dim=2)

    oup = slow_attn(query=q, key=k, value=v, scale=sa.scale, attn_mask=None, dropout_p=0)   # own K/V, all rows

    m = ctx.masks
    if ctx.cfg.route and m.q_bg_idx.numel():                # CPAM: background queries -> source background K/V
        oup[EDIT_ROWS, :, m.q_bg_idx] = _masked_source_attn(q, k, v, m.q_bg_idx, m.key_bg, sa.scale).to(oup.dtype)
    if m.q_fg_idx.numel() and ctx.retain_active(layer_idx):  # retain: foreground queries -> source object K/V
        attn = _soft_source_attn if ctx.cfg.retain_mode == 'soft' else _masked_source_attn
        oup[EDIT_ROWS, :, m.q_fg_idx] = attn(q, k, v, m.q_fg_idx, m.key_obj, sa.scale).to(oup.dtype)

    oup = oup.transpose(1, 2).reshape(B, L, C)
    return sa.proj_drop(sa.proj(oup))


def _accumulate_ca_map(blk, xn_e: torch.Tensor, ctx: EditContext):
    """Expand variant: row E's cross-attention probability on the object tokens, accumulated on the pixel grid."""
    ca = blk.ca
    N = ctx.kv_tgt_proj.shape[0]
    kv = F.linear(ctx.kv_tgt_proj, weight=ca.mat_kv.weight, bias=torch.cat((ca.zero_k_bias, ca.v_bias))).view(N, 2, ca.num_heads, ca.head_dim)
    k = kv[:, 0].float()                                                    # [N, H, c]
    L = xn_e.shape[1]
    q = ca.mat_q(xn_e[0]).view(L, ca.num_heads, ca.head_dim).float()       # [L, H, c]
    attn = torch.einsum('lhc,nhc->hln', q, k).mul(ca.scale).softmax(-1)     # [H, L, N]
    a = attn[..., ctx.obj_token_ids].mean(-1).mean(0)                       # [L]
    a = a / a.max().clamp_min(1e-8)
    _, h, w = ctx.scale_schedule[ctx.si]
    a = F.interpolate(a.view(1, 1, h, w), size=ctx.ref_hw, mode='bilinear', align_corners=False)[0, 0]
    ctx.ca_map_sum = a if ctx.ca_map_sum is None else ctx.ca_map_sum + a
    ctx.ca_map_cnt += 1


def edited_block(blk, x: torch.Tensor, ctx: EditContext, layer_idx: int) -> torch.Tensor:
    """CrossAttnBlock.forward (inference) with per-token prompt for row E (route) and source-attention control."""
    assert blk.shared_aln, 'editor expects shared_aln=True (Infinity default)'
    fg = ctx.prompt_fg()
    with torch.autocast('cuda', enabled=False):
        g = (blk.ada_gss + ctx.gss3).float()                                 # [3, 1, 6, C]
        gamma1, gamma2, scale1, scale2, shift1, shift2 = g.unbind(2)        # each [3, 1, C]
    gamma1_e, gamma1_r = _row_e_and_rest(gamma1, fg)
    gamma2_e, gamma2_r = _row_e_and_rest(gamma2, fg)
    scale1_e, scale1_r = _row_e_and_rest(scale1, fg)
    scale2_e, scale2_r = _row_e_and_rest(scale2, fg)
    shift1_e, shift1_r = _row_e_and_rest(shift1, fg)
    shift2_e, shift2_r = _row_e_and_rest(shift2, fg)

    # AdaLN -> self-attention
    x_sa = _modulate(blk.ln_wo_grad(x.float()), scale1_e, shift1_e, scale1_r, shift1_r)
    x_sa = edited_self_attention(blk.sa, x_sa, ctx, layer_idx)
    x = x + blk.drop_path(_rowmul(x_sa.float(), gamma1_e, gamma1_r))

    # cross-attention: rows (tgt, null, null); with route, row E's background tokens use the null prompt
    xn = blk.ca_norm(x)
    ca_out = blk.ca(xn, ctx.ca_kv_rows).float()
    bg_idx = ctx.masks.q_bg_idx
    if ctx.cfg.route and bg_idx.numel():
        ca_out[ROW_E, bg_idx] = blk.ca(xn[ROW_E:ROW_E + 1, bg_idx], ctx.ca_kv_null1).float()[0]
    x = x + ca_out.mul_(blk.ca_gamma)
    if ctx.collect_ca():
        _accumulate_ca_map(blk, xn[ROW_E:ROW_E + 1], ctx)

    # AdaLN -> FFN
    x_ffn = _modulate(blk.ln_wo_grad(x.float()), scale2_e, shift2_e, scale2_r, shift2_r)
    x = x + blk.drop_path(_rowmul(blk.ffn(x_ffn).float(), gamma2_e, gamma2_r))
    return x


def edited_logits(model, h_edit: torch.Tensor, ctx: EditContext) -> torch.Tensor:
    """get_logits for rows E and U; row E's head AdaLN uses cond_tgt (route: cond_null on background tokens)."""
    head_nm = model.head_nm
    assert isinstance(head_nm, AdaLNBeforeHead), 'editor expects head_aln=True (Infinity default)'
    fg = ctx.prompt_fg()
    with torch.autocast('cuda', enabled=False):
        ss = head_nm.ada_lin(ctx.cond3.float()).view(-1, 1, 2, head_nm.C)   # [3, 1, 2, C]
        scale, shift = ss.unbind(2)
        scale_e = torch.where(fg, scale[0:1], scale[1:2])
        shift_e = torch.where(fg, shift[0:1], shift[1:2])
        hn = head_nm.ln_wo_grad(h_edit.float())
        out = torch.cat((hn[:1] * (scale_e + 1) + shift_e, hn[1:2] * (scale[1:2] + 1) + shift[1:2]), dim=0)
        return model.head(out)


# ---------------------------------------------------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------------------------------------------------
def _encode_text(model, kv_raw: torch.Tensor):
    """Infinity's text path for one prompt: text_norm -> (pooled cond, projected K/V)."""
    lt = kv_raw.shape[0]
    cu = torch.tensor([0, lt], dtype=torch.int32, device=kv_raw.device)
    kv = model.text_norm(kv_raw)
    cond = model.text_proj_for_sos((kv, cu, lt))                 # [1, D]
    kv_proj = model.text_proj_for_ca(kv)                         # [lt, D]
    return cond, kv_proj


def _pack(kvs: List[torch.Tensor]):
    lens = [t.shape[0] for t in kvs]
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=kvs[0].device)
    return torch.cat(kvs, dim=0).contiguous(), cu, max(lens)


# ---------------------------------------------------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------------------------------------------------
def _bits_to_tokens(model, summed: torch.Tensor, size, up_mode: str) -> torch.Tensor:
    """Running sum (VAE grid) -> next-scale input tokens [1, h*w, d'] (same as autoregressive_infer_cfg)."""
    x = F.interpolate(summed, size=size, mode=up_mode)
    x = x.squeeze(-3)                                            # [1, d, h, w]
    if model.apply_spatial_patchify:
        x = F.pixel_unshuffle(x, 2)                              # [1, 4d, h/2, w/2]
    x = x.reshape(*x.shape[:2], -1).permute(0, 2, 1)             # [1, h*w, d']
    return model.word_embed(model.norm0_ve(x))


@torch.no_grad()
def cpam_edit(
    model,
    vae,
    scale_schedule: List[Tuple[int, int, int]],
    src_bits: List[torch.Tensor],
    tgt_text_cond,
    mask_hw: torch.Tensor,
    cfg: EditConfig,
    obj_token_ids: Optional[List[int]] = None,
):
    """
    :param scale_schedule: [(1, h_i, w_i)] token grid of each scale (Infinity's scale_schedule)
    :param src_bits: vae.encode(...)[3], the source bit labels per scale, each [1, 1, h', w', d] on the VAE grid
    :param tgt_text_cond: encode_prompt(target_text) = (kv_compact, lens, cu_seqlens_k, Ltext), batch of 1
    :param mask_hw: [H, W] float {0,1} edit mask on the pixel grid of the encoded image
    :return: dict(edited=uint8 HxWx3 RGB, recon=uint8 RGB, mask=final [H, W] mask)
    """
    device = mask_hw.device
    n = len(scale_schedule)
    up_mode = vae.quantizer.z_interplote_up
    if model.apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = list(scale_schedule)
    cfg_list, tau_list = _per_scale(cfg.cfg, n), _per_scale(cfg.tau, n)

    # ---- text: target and Infinity's null (cfg_uncond cut to the target's length)
    kv_tgt_raw, lens = tgt_text_cond[0], tgt_text_cond[1]
    assert len(lens) == 1, 'one prompt at a time'
    lt = int(lens[0])
    kv_null_raw = model.cfg_uncond[:lt].to(device=kv_tgt_raw.device, dtype=kv_tgt_raw.dtype)
    cond_tgt, kvp_tgt = _encode_text(model, kv_tgt_raw)
    cond_null, kvp_null = _encode_text(model, kv_null_raw)
    cond3 = torch.cat((cond_tgt, cond_null, cond_null), dim=0).float()          # rows (E: tgt, U: null, S: null)
    with torch.autocast('cuda', enabled=False):
        gss3 = model.shared_ada_lin(cond3.float()).float().contiguous()          # [3, 1, 6, C]
    ca_kv_rows = _pack([kvp_tgt, kvp_null, kvp_null])
    ca_kv_null1 = _pack([kvp_null])

    if obj_token_ids is None or len(obj_token_ids) == 0:
        obj_token_ids = list(range(max(lt - 1, 1)))                              # all tokens except </s>
    obj_token_ids = [i for i in obj_token_ids if i < lt]

    masks = MaskPyramid(mask_hw, scale_schedule, cfg)
    ctx = EditContext(cfg, masks, scale_schedule, model.rope2d_freqs_grid, gss3, cond3, ca_kv_rows, ca_kv_null1,
                      kvp_tgt, obj_token_ids, ref_hw=tuple(mask_hw.shape))

    rng = None
    if cfg.seed is not None:
        model.rng.manual_seed(cfg.seed)
        rng = model.rng

    # ---- SOS: E <- SOS_target, U and S <- SOS_null
    last_stage = cond3.unsqueeze(1) + model.pos_start.expand(3, 1, -1)          # [3, 1, C]

    if model.num_block_chunks > 1:
        chunks = [list(c.module) for c in model.block_chunks]
    else:
        chunks = [list(model.blocks)]

    for b in model.unregistered_blocks:
        b.sa.kv_caching(True)
    summed_e = summed_s = None
    try:
        for si, pn in enumerate(scale_schedule):
            ctx.si = si
            masks.prepare(si)

            layer_idx = 0
            for chunk_idx, chunk in enumerate(chunks):
                if (model.add_lvl_embeding_only_first_block and chunk_idx == 0) or not model.add_lvl_embeding_only_first_block:
                    last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    last_stage = edited_block(blk, last_stage, ctx, layer_idx)
                    layer_idx += 1

            # ---- CFG merge on logits (Infinity's add_cfg_on_logits), rows E and U only
            logits = edited_logits(model, last_stage[EDIT_ROWS], ctx).mul(1 / tau_list[si])
            w = cfg_list[si]
            logits = w * logits[ROW_E:ROW_E + 1] + (1 - w) * logits[ROW_U:ROW_U + 1]     # [1, L, V]

            # ---- sample bits once
            L = logits.shape[1]
            idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits.reshape(1, -1, 2), rng=rng, top_k=cfg.top_k, top_p=cfg.top_p, num_samples=1)[:, :, 0]
            idx = idx.reshape(1, pn[1], pn[2], -1)                                      # [1, h, w, d']
            if model.apply_spatial_patchify:
                idx = F.pixel_shuffle(idx.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)  # [1, 2h, 2w, d]
            bits_edit = idx.unsqueeze(1)                                                # [1, 1, h', w', d]
            bits_src = src_bits[si].to(device=device).reshape(bits_edit.shape).to(bits_edit.dtype)

            # ---- edited residual of this scale
            bits = bits_src if si < cfg.keep_scales else bits_edit

            codes_e = vae.quantizer.lfq.indices_to_codes(bits, label_type='bit_label')      # [1, d, 1, h', w']
            codes_s = vae.quantizer.lfq.indices_to_codes(bits_src, label_type='bit_label')

            # ---- running sums (on the finest VAE grid)
            if si != n - 1:
                up_e = F.interpolate(codes_e, size=vae_scale_schedule[-1], mode=up_mode)
                up_s = F.interpolate(codes_s, size=vae_scale_schedule[-1], mode=up_mode)
            else:
                up_e, up_s = codes_e, codes_s
            if cfg.blend_bg and si >= cfg.keep_scales:   # background from the source, mask at full VAE resolution
                _, fh, fw = vae_scale_schedule[-1]
                m_fine = masks.soft_on_grid(fh, fw).to(up_e.dtype).view(1, 1, 1, fh, fw)
                up_e = m_fine * up_e + (1 - m_fine) * up_s
            summed_e = up_e if summed_e is None else summed_e + up_e
            summed_s = up_s if summed_s is None else summed_s + up_s
            if si != n - 1:
                tok_e = _bits_to_tokens(model, summed_e, vae_scale_schedule[si + 1], up_mode)
                tok_s = _bits_to_tokens(model, summed_s, vae_scale_schedule[si + 1], up_mode)
                last_stage = torch.cat((tok_e, tok_e, tok_s), dim=0)                    # E and U share tokens

            # ---- Expand: refine the mask for the remaining scales
            if ctx.collect_ca() and ctx.ca_map_cnt > 0 and si != n - 1:
                a = ctx.ca_map_sum / ctx.ca_map_cnt
                a = (a - a.min()) / (a.max() - a.min()).clamp_min(1e-8)
                refined = (a >= cfg.refine_thresh).float()
                if refined.sum() > 0:
                    masks.base = refined
    finally:
        for b in model.unregistered_blocks:
            b.sa.kv_caching(False)

    def _decode(summed):
        img = vae.decode(summed.squeeze(-3))                          # [1, 3, H, W] in [-1, 1], RGB
        img = (img + 1) / 2
        return img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()

    return dict(edited=_decode(summed_e), recon=_decode(summed_s), mask=masks.base.detach().cpu().numpy())


def find_object_token_ids(tokenizer, target_text: str, object_prompt: Optional[str]) -> List[int]:
    """Positions of object_prompt's tokens inside target_text's T5 tokens (for the Expand CA map)."""
    tgt = tokenizer(target_text, add_special_tokens=True).input_ids
    if not object_prompt:
        return list(range(max(len(tgt) - 1, 1)))
    obj = tokenizer(object_prompt, add_special_tokens=False).input_ids
    for s in range(len(tgt) - len(obj) + 1):                    # exact sub-sequence
        if obj and tgt[s:s + len(obj)] == obj:
            return list(range(s, s + len(obj)))
    lower = tokenizer(object_prompt.lower(), add_special_tokens=False).input_ids
    ids = [i for i, t in enumerate(tgt[:-1]) if t in set(obj) | set(lower)]
    return ids if ids else list(range(max(len(tgt) - 1, 1)))
