"""
Masked image editing for Infinity (scale-wise text-to-image VAR): coarse-to-fine editing, derived from CPAM.

Design and findings: docs/CPAM_VAR_EDITING.md

Modules and scale schedule (13 scales at 1M px, 32 blocks for 2B; defaults of EditConfig):

    scale   0   1   2   3   4   5    6    7    8    9    10   11   12
    grid    1   2   4   6   8   12   16   20   24   32   40   48   64

    P  prompt + CFG         all scales   target prompt on every token of row E (SOS, AdaLN, CA, head); CFG on logits
    B  background blend     all scales   each residual upsampled to the finest VAE grid, hard-blended there with M
                                         (area fraction on edge cells) -> background exactly the source
    L  soft source bias     0-2, off     logit bonus for the source bit on object tokens (nudges colour, never copies)
    R  mask refinement      after 4-7    two cues (cross-attention on object words, E-vs-null prompt contrast),
                                         (optional: prior blur(M_0), observe from earlier scales than it applies,
                                         per-token cue C on probe-selected heads, loose region before apply)
                                         accumulated over scales, thresholded (Otsu), bounded by a dilation of M_0,
                                         growth-only; frozen from scale 8
    S  soft retain          8-12         object queries attend to own K/V + source object K/V (blocks >= 14),
                                         source keys located with the ORIGINAL mask M_0

Two masks:  M_0 = the input mask (where the object is in the source): source keys for retain / routing.
            M   = the current mask (M_0, grown by R): edit queries, prompt routing and the blend.

Batch rows (B = 1 image):
    row 0  E   edit stream, target prompt
    row 1  U   edit stream, null prompt (unconditional half of CFG)
    row 2  S   source stream, null prompt, teacher-forced with the source bits; provides K/V.
               Only present when retain or routing needs it (blend residuals come from the source bits directly).

Original CPAM port: route=True, retain_mode='hard', retain_start_scale=2, retain_src_min_scale=0, blend_bg=False.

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
from infinity.models.corr_utils import (extract_dino_features, compute_correspondence, grid_matches,
                                        fill_vacated_latent)

ROW_E, ROW_U, ROW_S = 0, 1, 2
EDIT_ROWS = slice(0, 2)      # rows E and U


# ---------------------------------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class EditConfig:
    # ---- P: prompt + sampling
    cfg: Union[float, Sequence[float]] = 3.0        # CFG scale w (one value or one per scale)
    tau: Union[float, Sequence[float]] = 1.0        # temperature (one value or one per scale)
    top_k: int = 900
    top_p: float = 0.97
    seed: Optional[int] = 0
    # Prompt routing. False: target prompt on every token of row E. True (original CPAM): target on foreground
    # tokens, null on background tokens, background queries attend to the source background K/V.
    route: bool = False

    # ---- B: background blend
    blend_bg: bool = True               # blend each upsampled residual with the source on the finest grid
    keep_scales: int = 0                # copy the source residual for scales < keep_scales (0: coarse scales stay free)
    # Scales < blend_start_scale are generated WITHOUT the blend (the edit stream sees only its own running sum: the
    # prompt alone sets the layout); at blend_start_scale the running sum is rebuilt as M * edit + (1 - M) * source
    # and the blend continues from there. 0 = blend from scale 0.
    blend_start_scale: int = 0

    # ---- L: soft source bias on the logits (one value per scale from scale 0; missing scales = 0)
    src_bias: Sequence[float] = (0.0,)

    # ---- R: mask refinement
    refine: bool = False
    refine_start_scale: int = 4         # first scale whose maps refine the mask (used from the next scale)
    refine_end_scale: int = 8           # mask frozen from this scale on (should be <= retain_start_scale)
    refine_layer_start: int = 8         # blocks [start, end) give the cross-attention cue
    refine_layer_end: int = 24
    refine_alpha: float = 0.5           # E = alpha * CA cue + (1 - alpha) * prompt-contrast cue
    refine_beta: Sequence[float] = (0.3, 0.4, 0.5, 0.6)   # R_i = (1 - b_i) R_{i-1} + b_i E_i over the window
    refine_quantile: float = 0.99       # cue normalisation: x / quantile(x)
    refine_thresh: float = -1.0         # < 0: Otsu inside the bound; else a fixed threshold on R
    refine_bound: float = 0.3           # growth bound: dilation of M_0 by refine_bound * sqrt(area(M_0))
    # Observe vs apply: maps of scales in [observe_start, refine_end_scale) are accumulated into R; M is updated from
    # the maps of scales >= apply_start (used from the next scale on). -1 = refine_start_scale (old behaviour).
    refine_observe_start: int = -1
    refine_apply_start: int = -1
    # Prior: R starts from blur(M_0) (blur radius = refine_prior * sqrt(area(M_0))) instead of the first map, so weak
    # cues leave M at M_0. 0 = no prior (old behaviour: R starts at the first observed map).
    refine_prior: float = 0.0
    # Target (new-object) map masks.obj is taken only from refined scales >= this (-1 = apply_start: every refined
    # scale). It drives vacate / retain queries / prompt_mask from the NEXT scale on; M (union) still drives the blend.
    refine_obj_scale: int = -1
    # Cross-attention cue C:
    #   'sum'   (old) softmax mass on the object tokens, mean over heads: measures HOW MUCH a position reads them
    #   'token' each (head, token) map min-max normalised over positions, then mean: WHERE each token lands
    refine_ca_mode: str = 'sum'
    # (block, head) pairs used for C (from tools/ca_probe.py); None = all heads of blocks [refine_layer_start, end)
    refine_ca_select: Optional[Sequence[Tuple[int, int]]] = None
    # Loose region (refine only): scales <= apply_start are blended with a LOOSE region instead of M, so the prompt can
    # place the object away from the old silhouette; right after M is refined at apply_start the running sum (and the
    # next scale's input) is rebuilt as M * edit + (1 - M) * source. 'none' | 'bound' (Dil(M_0)) | 'bbox' (its box)
    loose_region: str = 'none'

    # ---- AREdit-style adaptive mask (edit1 experiment):
    # For each bit, compare the source row's probability of the source bit with row E's target-prompt
    # probability: drop = p_src(source_bit) - p_tgt(source_bit). Bits with drop > aredit_bit_thresh are
    # editable (AREdit's M_k = [p_src(R_k) - p_tgt(R_k) > tau]). The per-token fraction of editable bits
    # drives bit reassembly during [aredit_start_scale, aredit_end_scale], inclusive (zero-based; 3..5 are
    # the 4th..6th scales: 6x6, 8x8, 12x12), inside the current target mask T. The spatial target mask is
    # updated from CA/D refinement before sampling/blending at each observed scale; M = M0 U T and the
    # running sum is rebuilt with M after each update.
    aredit_mask: bool = False
    aredit_start_scale: int = 3         # zero-based; 3 = 6x6, one-based scale 4
    aredit_end_scale: int = 5           # zero-based inclusive; 5 = 12x12, one-based scale 6
    aredit_bit_thresh: float = 0.2      # tau in p_src(source_bit) - p_tgt(source_bit) > tau
    aredit_init_coverage: float = 0.0   # deprecated; >0 is ignored (forcing bound coverage over-expanded the mask)
    aredit_reassembly: bool = False     # keep source bit if drop <= tau, gated to the target mask T (edit1 enables it)
    aredit_min_keep_prob: float = 0.5   # deprecated (kept for CLI compatibility); flip_max_prob is used instead
    aredit_flip_max_prob: float = 0.25  # flip a source bit only if target assigns it <= this probability (strong opposite)
    refine_close_px: int = 0            # morphological closing radius (pixels) for the target mask T (0 = off)
    loose_free_last_keep: bool = False  # free the last kept coarse scale (4x4) INSIDE the loose canvas; source outside

    # ---- C: DINOv2 dense-correspondence identity transfer (edit1)
    # After the coarse pose is formed (at corr_anchor_scale), match target object tokens to source object
    # tokens in M_0 by DINOv2 dense feature cosine similarity, then inject the matched source K/V into the
    # self-attention output of the target queries from corr_start_scale / corr_start_layer on.
    corr_retain: bool = False
    corr_model: str = 'facebook/dinov2-base'
    corr_dino_size: int = 448           # longest input side to DINOv2 (multiple of patch size 14)
    corr_anchor_scale: int = 5          # decode partial edit after this zero-based scale (s5 = 12x12)
    corr_start_scale: int = 6           # first zero-based scale using correspondence injection (s6 = 16x16)
    corr_start_layer: int = 14          # first block using correspondence injection
    corr_topk: int = 4                  # top-k matched source object tokens per target token
    corr_alpha: float = 1.0             # residual strength of injected source values
    corr_sim_temp: float = 1.0          # temperature on query-key content similarity over top-k matches
    corr_dino_logit: float = 0.0        # optional weight on DINO cosine similarity in the top-k logits
    corr_src_mask_thresh: float = 0.25  # candidate source patch if M_0 area fraction > this
    corr_src_scale: int = -1            # source K/V scale (-1 = same scale as the current target scale)
    corr_disable_retain: bool = False   # disable the old pooled/RoPE soft retain when correspondence is on
    # ---- old-pose cleanup (edit1)
    vacate_cleanup: bool = False        # fill M_0 \ T latent cells from surrounding source background at rebuild
    vacate_fill_iters: int = 64         # background latent propagation steps
    vacate_fill_thresh: float = 0.25    # latent cell is vacated if its pixel fraction of M_0 \ T exceeds this

    # ---- S: identity (self-attention to the source object), for records with retain_object
    retain_object: bool = False
    retain_mode: str = 'soft'           # 'soft': own K/V + source object K/V; 'hard' (CPAM): source object K/V only
    retain_start_scale: int = 8
    retain_start_layer: int = 14
    retain_src_min_scale: int = 8       # attend only to source object keys of scales >= this (0 = all scales)
    # soft retain: added to the attention logits of the SOURCE keys (own keys unchanged), i.e. each source key's
    # softmax weight is multiplied by exp(retain_src_logit) (1.39 = x4). 0 = plain concatenation (old behaviour)
    retain_src_logit: float = 0.0
    # soft retain: False = the query-to-SOURCE-key logits use the keys/queries WITHOUT 2D RoPE (content matching, no
    # pull towards the same position in the source); own keys keep RoPE. True = RoPE everywhere (old behaviour)
    retain_src_rope: bool = True
    # while retain is active, queries outside the current mask M attend to the source BACKGROUND K/V only
    # (independent of route: the prompt stays on every token)
    retain_bg_kv: bool = False

    # ---- 3 regions (needs the refined new-object map; refine variant):
    #   new object  = R > thr inside the bound (last refined scale)      -> target prompt, retain
    #   vacated     = in M but not new object (old object left behind)   -> null prompt, source background K/V
    #   outside M   -> null prompt (prompt_mask) ; blended to the source anyway
    # prompt_mask: per-token prompt weight w for row E (AdaLN of every block + head, cross-attention):
    #   w * target + (1 - w) * null, w = area fraction of the new-object map (of M before it exists)
    prompt_mask: bool = False
    prompt_mask_start: int = 0          # prompt_mask acts from this scale; before it row E has the target on every token
    vacate_bg_kv: bool = False          # vacated queries attend to the source background K/V only (all blocks)
    vacate_mode: str = 'soft'          # 'soft': own K/V + source background K/V; 'hard': source background only
    vacate_thresh: float = 0.5          # token is vacated if frac(M) > q_fg_thresh and frac(new object) < this

    # mask -> token thresholds (on each scale's own grid)
    q_fg_thresh: float = 0.0            # query is foreground if frac(M) > q_fg_thresh
    k_obj_thresh: float = 0.5           # source key is object if frac(M_0) > k_obj_thresh
    k_bg_thresh: float = 0.0            # source key is background if frac(M_0) <= k_bg_thresh (route=True only)

    @property
    def needs_source_row(self) -> bool:
        # vacate reads the source background K/V; AREdit reads the source stream's bit probabilities;
        # correspondence retain injects matched source K/V
        return (self.route or self.retain_object or self.vacate_bg_kv or self.aredit_mask
                or self.corr_retain)

    @property
    def observe_start(self) -> int:
        return self.refine_start_scale if self.refine_observe_start < 0 else self.refine_observe_start

    @property
    def apply_start(self) -> int:
        return self.refine_start_scale if self.refine_apply_start < 0 else self.refine_apply_start


def _per_scale(v, n) -> List[float]:
    if isinstance(v, (int, float)):
        return [float(v)] * n
    v = list(v)
    if len(v) == 1:
        return [float(v[0])] * n
    assert len(v) >= n, f'need {n} values, got {len(v)}'
    return [float(x) for x in v[:n]]


def _window_betas(beta: Sequence[float], n: int) -> List[float]:
    beta = [float(b) for b in beta]
    if n <= 0:
        return []
    if len(beta) == n:
        return beta
    if len(beta) == 1:
        return beta * n
    return list(np.linspace(beta[0], beta[-1], n))


# ---------------------------------------------------------------------------------------------------------------------
# mask helpers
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


def _box_max(m: torch.Tensor, k: int) -> torch.Tensor:
    """Square max filter (dilation) of [H, W] with an odd kernel k, separable."""
    x = m.float()[None, None]
    x = F.max_pool2d(x, kernel_size=(k, 1), stride=1, padding=(k // 2, 0))
    x = F.max_pool2d(x, kernel_size=(1, k), stride=1, padding=(0, k // 2))
    return x[0, 0]


def dilate_mask(mask: torch.Tensor, scale: float) -> torch.Tensor:
    """CPAM's expand_mask: square dilation with kernel = int(sqrt(area) * scale)."""
    k = int(torch.sqrt(mask.float().sum()).item() * scale)
    if k <= 1:
        return mask.float()
    if k % 2 == 0:
        k += 1
    return _box_max(mask, k)


def close_mask_px(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Morphological closing on a [H, W] mask with a square radius in pixels (fills small holes/gaps)."""
    if radius <= 0:
        return mask
    m = mask.float()[None, None]
    k = 2 * int(radius) + 1
    m = F.max_pool2d(m, k, stride=1, padding=radius)                 # dilate
    m = 1.0 - F.max_pool2d(1.0 - m, k, stride=1, padding=radius)     # erode
    return m[0, 0].clamp(0, 1)


def _otsu(x: torch.Tensor, bins: int = 64) -> float:
    """Otsu threshold of values in [0, 1]."""
    x = x.float().clamp(0, 1)
    hist = torch.histc(x, bins=bins, min=0.0, max=1.0)
    p = hist / hist.sum().clamp_min(1)
    centers = (torch.arange(bins, device=x.device, dtype=torch.float32) + 0.5) / bins
    w0 = p.cumsum(0)
    mu = (p * centers).cumsum(0)
    var = (mu[-1] * w0 - mu) ** 2 / (w0 * (1 - w0)).clamp_min(1e-12)
    return float((var.argmax() + 1).item()) / bins


def _qnorm(x: torch.Tensor, q: float) -> torch.Tensor:
    x = x.float()
    return (x / torch.quantile(x.flatten(), q).clamp_min(1e-8)).clamp(0, 1)


class MaskPyramid:
    """
    base0: M_0 on the pixel grid (H x W, float {0,1}): where the object is in the source; fixed.
    base:  current edit/blend mask = M_0 U obj (old-pose region M_0 plus current target mask T).
    obj:   current target/new-object map T from refinement (replaced each refined scale, not accumulated).
    Per-scale retain target queries come from T when it exists; source key masks come from M_0.
    """

    def __init__(self, mask_hw: torch.Tensor, scale_schedule, vae_scale_schedule, cfg: EditConfig):
        self.base0 = mask_hw.float().clone()
        self.base = mask_hw.float().clone()
        self.obj = None                                       # new-object map on the pixel grid (refine only)
        self.region = None                                    # loose blend region (pixel grid) overriding M, or None
        self.q_w = None                                       # [1, L, 1] prompt weight of row E
        self.q_vac_idx = None
        self.scale_schedule = scale_schedule
        self.vae_scale_schedule = vae_scale_schedule
        self.cfg = cfg
        self.k_obj: List[torch.Tensor] = []
        self.k_bg: List[torch.Tensor] = []
        self.si = -1
        self.q_fg_idx = self.q_bg_idx = None
        self.q_fg_bool = None
        self.key_obj = self.key_bg = None

    @staticmethod
    def frac(m: torch.Tensor, h: int, w: int) -> torch.Tensor:
        return F.interpolate(m[None, None], size=(h, w), mode='area')[0, 0]

    def prepare(self, si: int):
        assert si == len(self.k_obj), 'scales must be prepared in order'
        _, h, w = self.scale_schedule[si]
        q_frac = self.frac(self.base, h, w).flatten()
        k_frac = self.frac(self.base0, h, w).flatten()
        q_all = q_frac > self.cfg.q_fg_thresh
        if self.obj is not None:
            o_frac = self.frac(self.obj, h, w).flatten()
            vac = q_all & (o_frac < self.cfg.vacate_thresh)
            self.q_w = o_frac.view(1, -1, 1)
            # Retain/source-preservation queries are the NEW target support only, never the whole
            # old silhouette or an over-grown historical mask.
            q_fg = o_frac > self.cfg.q_fg_thresh
        else:
            vac = torch.zeros_like(q_all)
            self.q_w = q_frac.view(1, -1, 1)
            q_fg = q_all
        self.q_vac_idx = vac.nonzero(as_tuple=True)[0] if self.cfg.vacate_bg_kv else vac.nonzero(as_tuple=True)[0][:0]
        if self.cfg.vacate_bg_kv:
            q_fg = q_fg & ~vac                                # vacated tokens are not retained
        self.k_obj.append(k_frac > self.cfg.k_obj_thresh)
        self.k_bg.append(k_frac <= self.cfg.k_bg_thresh)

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

    def blend_mask(self, si: int) -> torch.Tensor:
        """Hard blend mask on the finest VAE grid: area fraction of the current M (or of the loose region, if set)."""
        _, fh, fw = self.vae_scale_schedule[-1]
        return self.frac(self.base if self.region is None else self.region, fh, fw)


# ---------------------------------------------------------------------------------------------------------------------
# edit context (state shared by the re-implemented modules during one edit)
# ---------------------------------------------------------------------------------------------------------------------
class EditContext:
    def __init__(self, cfg: EditConfig, masks: MaskPyramid, scale_schedule, rope2d_freqs_grid,
                 gss, cond, ca_kv_rows, ca_kv_null1, kv_tgt_proj, obj_token_ids):
        self.cfg = cfg
        self.masks = masks
        self.scale_schedule = scale_schedule
        self.rope2d_freqs_grid = rope2d_freqs_grid
        self.gss = gss                      # [R, 1, 6, C]: shared_ada_lin(cond) for rows (tgt, null[, null])
        self.cond = cond                    # [R, D]:       pooled text for rows (tgt, null[, null])
        self.ca_kv_rows = ca_kv_rows        # packed text K/V for rows (tgt, null[, null])
        self.ca_kv_null1 = ca_kv_null1      # packed text K/V, a single null row
        self.kv_tgt_proj = kv_tgt_proj      # [Lt, D] projected target text, for CA maps
        self.obj_token_ids = obj_token_ids
        self.si = 0
        # refinement: cross-attention object map of the current scale, on its token grid
        self.ca_map_sum = None
        self.ca_map_cnt = 0
        # cue C (block, head) selection: {block: [heads]} or None (all heads of the block range)
        self.ca_select = None
        if cfg.refine_ca_select:
            self.ca_select = {}
            for b, h in cfg.refine_ca_select:
                self.ca_select.setdefault(int(b), []).append(int(h))
        # optional probe (tools/ca_probe.py): callable(si, layer_idx, attn [H, L, N]) with attribute max_scale
        self.ca_probe = None
        # DINOv2 correspondence state (edit1)
        self.corr_ready = False
        self.corr_state = None              # dict from corr_utils.compute_correspondence
        self.corr_cur = None                # per-scale matched source indices / similarities
        self.corr_stats = {}
        self.vacate_stats = []

    def prompt_mask_active(self) -> bool:
        return self.cfg.prompt_mask and self.si >= self.cfg.prompt_mask_start

    def prompt_fg(self) -> torch.Tensor:
        """[1, L, 1] tokens of row E that get the target prompt: every token, or the foreground (route=True)."""
        if self.prompt_mask_active():
            return self.masks.q_w.float()
        fg = self.masks.q_fg_bool
        return fg.float() if self.cfg.route else torch.ones_like(fg, dtype=torch.float32)

    def retain_active(self, layer_idx: int) -> bool:
        c = self.cfg
        if c.corr_retain and c.corr_disable_retain:
            return False
        return c.retain_object and self.si >= c.retain_start_scale and layer_idx >= c.retain_start_layer

    def corr_active(self, layer_idx: int) -> bool:
        c = self.cfg
        return (c.corr_retain and self.corr_ready and self.corr_cur is not None
                and self.si >= c.corr_start_scale and layer_idx >= c.corr_start_layer)

    def refine_scale(self) -> bool:
        """Scale whose maps are observed (accumulated into R)."""
        c = self.cfg
        return c.refine and c.observe_start <= self.si < c.refine_end_scale

    def collect_ca(self, layer_idx: int) -> bool:
        c = self.cfg
        if not self.refine_scale():
            return False
        if self.ca_select is not None:
            return layer_idx in self.ca_select
        return c.refine_layer_start <= layer_idx < c.refine_layer_end

    def probe_active(self) -> bool:
        return self.ca_probe is not None and self.si <= self.ca_probe.max_scale


# ---------------------------------------------------------------------------------------------------------------------
# re-implemented modules
# ---------------------------------------------------------------------------------------------------------------------
def _row_e_and_rest(t: torch.Tensor, fg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    t: [R, 1, C] values for rows (tgt, null[, null]).
    Returns row E's per-token value [1, L, C] (tgt on foreground, null on background) and the other rows [R-1, 1, C].
    """
    e = t[1:2] + fg * (t[0:1] - t[1:2])                  # fg: [1, L, 1] weight in [0, 1] (1 = target)
    return e, t[1:]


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


def _soft_source_attn(q, k, v, q_idx, key_mask, scale, src_logit: float = 0.0):
    """Rows E and U: queries q_idx attend to their OWN K/V (every cached scale) plus the source row's K/V in key_mask.
    src_logit is added to the attention logits of the source keys (0 = plain concatenation)."""
    qs = q[EDIT_ROWS][:, :, q_idx]                         # [2, H, n, c]
    n_e = qs.shape[0]
    ks = torch.cat((k[EDIT_ROWS], k[ROW_S:ROW_S + 1][:, :, key_mask].expand(n_e, -1, -1, -1)), dim=2)
    vs = torch.cat((v[EDIT_ROWS], v[ROW_S:ROW_S + 1][:, :, key_mask].expand(n_e, -1, -1, -1)), dim=2)
    bias = None
    if src_logit != 0.0:
        n_own, n_src = k.shape[2], ks.shape[2] - k.shape[2]
        bias = torch.cat((torch.zeros(n_own, device=qs.device, dtype=qs.dtype),
                          torch.full((n_src,), src_logit, device=qs.device, dtype=qs.dtype))).view(1, -1)  # [1, own+src]
    return slow_attn(query=qs, key=ks, value=vs, scale=scale, attn_mask=bias, dropout_p=0)


def _soft_source_attn_norope(q, k, v, q_raw, k_src_raw, q_idx, key_mask, scale, src_logit: float = 0.0):
    """As _soft_source_attn, but the logits to the SOURCE keys use un-rotated q / k (no RoPE): one SDPA call on
    [q_rot, q_raw] against [k_own_rot, 0] and [0, k_src_raw] gives q_rot.k_own_rot and q_raw.k_src_raw, one softmax."""
    qs = torch.cat((q[EDIT_ROWS][:, :, q_idx], q_raw[EDIT_ROWS][:, :, q_idx].to(q.dtype)), dim=-1)   # [2, H, n, 2c]
    n_e = qs.shape[0]
    k_own = k[EDIT_ROWS]
    k_src = k_src_raw[:, :, key_mask].to(k.dtype).expand(n_e, -1, -1, -1)                      # [2, H, m, c]
    ks = torch.cat((torch.cat((k_own, torch.zeros_like(k_own)), dim=-1),
                    torch.cat((torch.zeros_like(k_src), k_src), dim=-1)), dim=2)               # [2, H, own+m, 2c]
    vs = torch.cat((v[EDIT_ROWS], v[ROW_S:ROW_S + 1][:, :, key_mask].expand(n_e, -1, -1, -1)), dim=2)
    bias = None
    if src_logit != 0.0:
        bias = torch.cat((torch.zeros(k_own.shape[2], device=qs.device, dtype=qs.dtype),
                          torch.full((k_src.shape[2],), src_logit, device=qs.device, dtype=qs.dtype))).view(1, -1)
    return slow_attn(query=qs, key=ks, value=vs, scale=scale, attn_mask=bias, dropout_p=0)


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
    # Raw (pre-RoPE) queries / source keys are needed by no-RoPE retain and by DINO correspondence injection.
    no_rope = (not ctx.cfg.retain_src_rope) and ctx.cfg.retain_object and B > ROW_S
    need_raw_src = B > ROW_S and (no_rope or ctx.cfg.corr_retain)
    q_raw = q if need_raw_src else None                     # un-rotated queries
    k_src_raw = k[ROW_S:ROW_S + 1] if need_raw_src else None
    q, k = apply_rotary_emb(q, k, ctx.scale_schedule, ctx.rope2d_freqs_grid, sa.pad_to_multiplier, sa.rope2d_normalized_by_hw, ctx.si)

    # KV cache over scales (one cache per row; row S's cache is the source K/V)
    if sa.cached_k is None:
        sa.cached_k, sa.cached_v = k, v
        sa.cached_k_src_raw = k_src_raw
    else:
        if k_src_raw is not None:
            if getattr(sa, 'cached_k_src_raw', None) is None:
                sa.cached_k_src_raw = k_src_raw
            else:
                k_src_raw = sa.cached_k_src_raw = torch.cat((sa.cached_k_src_raw, k_src_raw), dim=2)
        k = sa.cached_k = torch.cat((sa.cached_k, k), dim=2)
        v = sa.cached_v = torch.cat((sa.cached_v, v), dim=2)

    oup = slow_attn(query=q, key=k, value=v, scale=sa.scale, attn_mask=None, dropout_p=0)   # own K/V, all rows

    m = ctx.masks
    if ctx.cfg.route and m.q_bg_idx.numel():                # CPAM: background queries -> source background K/V
        oup[EDIT_ROWS, :, m.q_bg_idx] = _masked_source_attn(q, k, v, m.q_bg_idx, m.key_bg, sa.scale).to(oup.dtype)
    if m.q_fg_idx.numel() and ctx.retain_active(layer_idx):  # retain: foreground queries -> source object K/V
        if ctx.cfg.retain_mode == 'soft' and no_rope:
            r = _soft_source_attn_norope(q, k, v, q_raw, k_src_raw, m.q_fg_idx, m.key_obj, sa.scale,
                                         ctx.cfg.retain_src_logit)
        elif ctx.cfg.retain_mode == 'soft':
            r = _soft_source_attn(q, k, v, m.q_fg_idx, m.key_obj, sa.scale, ctx.cfg.retain_src_logit)
        else:
            r = _masked_source_attn(q, k, v, m.q_fg_idx, m.key_obj, sa.scale)
        oup[EDIT_ROWS, :, m.q_fg_idx] = r.to(oup.dtype)
    if ctx.cfg.vacate_bg_kv and m.q_vac_idx.numel():       # vacated: fill from the source background
        vattn = _soft_source_attn if ctx.cfg.vacate_mode == 'soft' else _masked_source_attn
        oup[EDIT_ROWS, :, m.q_vac_idx] = vattn(q, k, v, m.q_vac_idx, m.key_bg, sa.scale).to(oup.dtype)
    if ctx.cfg.retain_bg_kv and not ctx.cfg.route and m.q_bg_idx.numel() and ctx.retain_active(layer_idx):
        oup[EDIT_ROWS, :, m.q_bg_idx] = _masked_source_attn(q, k, v, m.q_bg_idx, m.key_bg, sa.scale).to(oup.dtype)

    # ---- C: DINOv2 correspondence identity injection.
    # Target queries in T attend (content-only, pre-RoPE) to the matched source object K/V from the source
    # row cache, with source tokens chosen by dense semantic correspondence instead of coordinates/RoPE.
    if (ctx.corr_active(layer_idx) and m.q_fg_idx.numel()
            and q_raw is not None and getattr(sa, 'cached_k_src_raw', None) is not None):
        q_idx = m.q_fg_idx
        src_idx = ctx.corr_cur['src_idx_abs'][q_idx]                 # [nq, k] flat indices into source cache
        k_src = sa.cached_k_src_raw[:, :, src_idx]                   # [1, H, nq, k, c]
        v_src = sa.cached_v[ROW_S:ROW_S + 1][:, :, src_idx]          # [1, H, nq, k, c]
        qs = q_raw[EDIT_ROWS][:, :, q_idx].float()                   # [2, H, nq, c]
        ks = k_src.float().expand(qs.shape[0], -1, -1, -1, -1)
        vs = v_src.to(qs.dtype).expand(qs.shape[0], -1, -1, -1, -1)
        scores = torch.einsum('bhnc,bhnkc->bhnk', qs, ks) / max(float(ctx.cfg.corr_sim_temp), 1e-6)
        if ctx.cfg.corr_dino_logit != 0.0:
            sims = ctx.corr_cur['sims'][q_idx].to(device=scores.device, dtype=scores.dtype)
            scores = scores + float(ctx.cfg.corr_dino_logit) * sims.unsqueeze(0).unsqueeze(0)
        w_src = scores.softmax(-1)
        inj = torch.einsum('bhnk,bhnkc->bhnc', w_src, vs)            # [2, H, nq, c]
        oup[EDIT_ROWS, :, q_idx] = (oup[EDIT_ROWS, :, q_idx].float()
                                    + float(ctx.cfg.corr_alpha) * inj).to(oup.dtype)

    oup = oup.transpose(1, 2).reshape(B, L, C)
    return sa.proj_drop(sa.proj(oup))


def ca_probs(blk, xn_e: torch.Tensor, kv_tgt_proj: torch.Tensor) -> torch.Tensor:
    """Row E's cross-attention probabilities over the target text tokens: [H, L, N] (float32), as in CrossAttention."""
    ca = blk.ca
    N = kv_tgt_proj.shape[0]
    with torch.autocast('cuda', enabled=False):
        k = F.linear(kv_tgt_proj.float(), weight=ca.mat_kv.weight[:ca.embed_dim].float()).view(N, ca.num_heads, ca.head_dim)
        L = xn_e.shape[1]
        q = F.linear(xn_e[0].float(), ca.mat_q.weight.float(), ca.mat_q.bias.float()).view(L, ca.num_heads, ca.head_dim)
        return torch.einsum('lhc,nhc->hln', q, k).mul(ca.scale).softmax(-1)  # [H, L, N]


def token_maps(attn: torch.Tensor, token_ids: Sequence[int]) -> torch.Tensor:
    """[H, L, N] -> [H, L]: each (head, token) map min-max normalised over positions, mean over the tokens."""
    a = attn[..., list(token_ids)]                                          # [H, L, T]
    lo = a.amin(1, keepdim=True)
    hi = a.amax(1, keepdim=True)
    return ((a - lo) / (hi - lo).clamp_min(1e-8)).mean(-1)


def _accumulate_ca_map(blk, xn_e: torch.Tensor, ctx: EditContext, layer_idx: int, attn: Optional[torch.Tensor] = None):
    """Refinement cue C (row E, current token grid), mode 'sum' (old) or 'token'; optional (block, head) selection."""
    if attn is None:
        attn = ca_probs(blk, xn_e, ctx.kv_tgt_proj)
    with torch.autocast('cuda', enabled=False):
        if ctx.cfg.refine_ca_mode == 'token':
            per_head = token_maps(attn, ctx.obj_token_ids)                      # [H, L]
        else:
            per_head = attn[..., ctx.obj_token_ids].sum(-1)                     # [H, L]
        if ctx.ca_select is not None:
            per_head = per_head[ctx.ca_select[layer_idx]]
        a = per_head.mean(0)                                                    # [L]
    ctx.ca_map_sum = a if ctx.ca_map_sum is None else ctx.ca_map_sum + a
    ctx.ca_map_cnt += 1


def edited_block(blk, x: torch.Tensor, ctx: EditContext, layer_idx: int) -> torch.Tensor:
    """CrossAttnBlock.forward (inference) with per-token prompt for row E (route) and source-attention control."""
    assert blk.shared_aln, 'editor expects shared_aln=True (Infinity default)'
    fg = ctx.prompt_fg()
    with torch.autocast('cuda', enabled=False):
        g = (blk.ada_gss + ctx.gss).float()                                  # [R, 1, 6, C]
        gamma1, gamma2, scale1, scale2, shift1, shift2 = g.unbind(2)        # each [R, 1, C]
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

    # cross-attention: rows (tgt, null[, null]); with route, row E's background tokens use the null prompt
    xn = blk.ca_norm(x)
    ca_out = blk.ca(xn, ctx.ca_kv_rows).float()
    bg_idx = ctx.masks.q_bg_idx
    if ctx.prompt_mask_active():
        w = fg[0]                                                            # [L, 1]
        ca_null_e = blk.ca(xn[ROW_E:ROW_E + 1], ctx.ca_kv_null1).float()[0]
        ca_out[ROW_E] = ca_null_e + w * (ca_out[ROW_E] - ca_null_e)
    elif ctx.cfg.route and bg_idx.numel():
        ca_out[ROW_E, bg_idx] = blk.ca(xn[ROW_E:ROW_E + 1, bg_idx], ctx.ca_kv_null1).float()[0]
    x = x + ca_out.mul_(blk.ca_gamma)
    collect, probe = ctx.collect_ca(layer_idx), ctx.probe_active()
    if collect or probe:
        attn = ca_probs(blk, xn[ROW_E:ROW_E + 1], ctx.kv_tgt_proj)            # [H, L, N]
        if probe:
            ctx.ca_probe(ctx.si, layer_idx, attn)
        if collect:
            _accumulate_ca_map(blk, xn[ROW_E:ROW_E + 1], ctx, layer_idx, attn)

    # AdaLN -> FFN
    x_ffn = _modulate(blk.ln_wo_grad(x.float()), scale2_e, shift2_e, scale2_r, shift2_r)
    x = x + blk.drop_path(_rowmul(blk.ffn(x_ffn).float(), gamma2_e, gamma2_r))
    return x


def edited_logits(model, h_edit: torch.Tensor, ctx: EditContext) -> torch.Tensor:
    """get_logits for the rows in h_edit (E/U[, S]); row E's head AdaLN mixes cond_tgt by fg, others use null."""
    head_nm = model.head_nm
    assert isinstance(head_nm, AdaLNBeforeHead), 'editor expects head_aln=True (Infinity default)'
    fg = ctx.prompt_fg()
    n_rows = h_edit.shape[0]
    with torch.autocast('cuda', enabled=False):
        ss = head_nm.ada_lin(ctx.cond[:n_rows].float()).view(-1, 1, 2, head_nm.C)    # [R, 1, 2, C]
        scale, shift = ss.unbind(2)
        scale_e = scale[1:2] + fg * (scale[0:1] - scale[1:2])
        shift_e = shift[1:2] + fg * (shift[0:1] - shift[1:2])
        hn = head_nm.ln_wo_grad(h_edit.float())
        out = torch.cat((hn[:1] * (scale_e + 1) + shift_e,
                         hn[1:] * (scale[1:n_rows] + 1) + shift[1:n_rows]), dim=0)
        return model.head(out)


def aredit_bit_drop(logits_e: torch.Tensor, logits_s: torch.Tensor,
                    source_bits: torch.Tensor, thresh: float):
    """AREdit adaptive bit mask from source-vs-target bit probabilities.

    logits_e/logits_s: raw [1, L, V] bit logits before CFG and temperature (target row E; source row S
    teacher-forced with the source bits under the null prompt). source_bits: [L, d'] source bit labels.
    drop = p_src(R_k) - p_tgt(R_k); bit_mask = drop > thresh. Returns (bit_mask [L,d'], token_score [L],
    drop [L,d'], p_src [L,d'], p_tgt [L,d']).
    """
    L, n_bits = source_bits.shape
    if logits_e.numel() != L * n_bits * 2 or logits_s.numel() != L * n_bits * 2:
        raise ValueError('ARedit logits and source bits are misaligned')
    pe = logits_e.reshape(L, n_bits, 2).softmax(-1)
    ps = logits_s.reshape(L, n_bits, 2).softmax(-1)
    idx = source_bits.unsqueeze(-1)
    p_tgt = pe.gather(-1, idx).squeeze(-1)
    p_src = ps.gather(-1, idx).squeeze(-1)
    drop = p_src - p_tgt
    bit_mask = drop > thresh
    return bit_mask, bit_mask.float().mean(-1), drop, p_src, p_tgt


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


def _next_stage(model, summed_e, summed_s, size, up_mode: str, n_rows: int) -> torch.Tensor:
    """Input of the next scale for rows E, U (shared tokens) [and S]."""
    tok_e = _bits_to_tokens(model, summed_e, size, up_mode)
    if n_rows == 3:
        tok_s = _bits_to_tokens(model, summed_s, size, up_mode)
        return torch.cat((tok_e, tok_e, tok_s), dim=0)
    return torch.cat((tok_e, tok_e), dim=0)


def _src_token_bits(model, bits_src: torch.Tensor) -> torch.Tensor:
    """Source bits [1, 1, h', w', d] (VAE grid) -> token layout [L, d'] (long), matching the sampled idx."""
    b = bits_src[:, 0].float()                                   # [1, h', w', d]
    if model.apply_spatial_patchify:
        b = F.pixel_unshuffle(b.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)    # [1, h, w, 4d]
    return b.reshape(-1, b.shape[-1]).round().long()


def _to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def _decode_summed(vae, summed: torch.Tensor) -> np.ndarray:
    """Running residual sum [1, d, 1, fh, fw] -> uint8 HxWx3 RGB image."""
    img = vae.decode(summed.squeeze(-3))
    img = (img + 1) / 2
    return img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()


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
    ca_probe=None,
    source_image=None,
):
    """
    :param scale_schedule: [(1, h_i, w_i)] token grid of each scale (Infinity's scale_schedule)
    :param src_bits: vae.encode(...)[3], the source bit labels per scale, each [1, 1, h', w', d] on the VAE grid
    :param tgt_text_cond: encode_prompt(target_text) = (kv_compact, lens, cu_seqlens_k, Ltext), batch of 1
    :param mask_hw: [H, W] float {0,1} edit mask M_0 on the pixel grid of the encoded image
    :param ca_probe: optional callable(si, layer_idx, attn [H, L, N]) with attribute max_scale (tools/ca_probe.py)
    :param source_image: optional source RGB image (PIL / uint8 HxWx3 / tensor) for DINOv2 correspondence;
                         when None and corr_retain is on, the partial source decode is used instead
    :return: dict(edited, recon: uint8 HxWx3 RGB; mask: final M [H, W]; mask0: M_0 [H, W];
                  blend: per-scale m_i on the finest grid; refine: per-scale maps of the refinement window)
    """
    device = mask_hw.device
    n = len(scale_schedule)
    if cfg.aredit_mask:
        if not 0 <= cfg.aredit_start_scale <= cfg.aredit_end_scale < n:
            raise ValueError('ARedit scales must satisfy 0 <= start <= end < number of scales')
        if not 0 <= cfg.aredit_init_coverage <= 1:
            raise ValueError('aredit_init_coverage must be in [0, 1]')
        if not cfg.refine:
            raise ValueError('aredit_mask requires refine=True')
    up_mode = vae.quantizer.z_interplote_up
    if model.apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = list(scale_schedule)
    _, fh, fw = vae_scale_schedule[-1]
    cfg_list, tau_list = _per_scale(cfg.cfg, n), _per_scale(cfg.tau, n)
    src_bias = [float(b) for b in cfg.src_bias] + [0.0] * n
    n_rows = 3 if cfg.needs_source_row else 2

    # ---- text: target and Infinity's null (cfg_uncond cut to the target's length)
    kv_tgt_raw, lens = tgt_text_cond[0], tgt_text_cond[1]
    assert len(lens) == 1, 'one prompt at a time'
    lt = int(lens[0])
    kv_null_raw = model.cfg_uncond[:lt].to(device=kv_tgt_raw.device, dtype=kv_tgt_raw.dtype)
    cond_tgt, kvp_tgt = _encode_text(model, kv_tgt_raw)
    cond_null, kvp_null = _encode_text(model, kv_null_raw)
    cond = torch.cat([cond_tgt] + [cond_null] * (n_rows - 1), dim=0).float()   # rows (E: tgt, U: null[, S: null])
    with torch.autocast('cuda', enabled=False):
        gss = model.shared_ada_lin(cond.float()).float().contiguous()           # [R, 1, 6, C]
    ca_kv_rows = _pack([kvp_tgt] + [kvp_null] * (n_rows - 1))
    ca_kv_null1 = _pack([kvp_null])

    if obj_token_ids is None or len(obj_token_ids) == 0:
        obj_token_ids = list(range(max(lt - 1, 1)))                              # all tokens except </s>
    obj_token_ids = [i for i in obj_token_ids if i < lt]

    masks = MaskPyramid(mask_hw, scale_schedule, vae_scale_schedule, cfg)
    ctx = EditContext(cfg, masks, scale_schedule, model.rope2d_freqs_grid, gss, cond, ca_kv_rows, ca_kv_null1,
                      kvp_tgt, obj_token_ids)
    ctx.ca_probe = ca_probe

    # ---- refinement state
    # observed scales [observe_start, refine_end); M is updated from the maps of scales >= apply_start
    win = [i for i in range(cfg.observe_start, min(cfg.refine_end_scale, n))] if cfg.refine else []
    betas = dict(zip(win, _window_betas(cfg.refine_beta, len(win))))
    bound = None
    if win:
        bound = dilate_mask(masks.base0, 2 * cfg.refine_bound).clamp(0, 1) > 0.5        # [H, W] bool
    R = None
    if win and cfg.refine_prior > 0:                                                   # prior: R_{-1} = blur(M_0)
        m0 = MaskPyramid.frac(masks.base0, fh, fw)
        k = int(round(cfg.refine_prior * float(m0.sum().sqrt())))
        if k >= 2:
            k += 1 - k % 2
            for _ in range(2):                                                         # box blur twice (~ triangle)
                m0 = F.avg_pool2d(m0[None, None], k, stride=1, padding=k // 2, count_include_pad=False)[0, 0]
        R = m0.float()
    # loose region: blended with instead of M up to apply_start; rebuilt with M right after M is refined there
    loose = False
    if win and cfg.loose_region != 'none':
        # keep_scales > 0 is fine: scales < keep_scales are the source everywhere, the loose blend starts after them
        assert cfg.blend_bg and cfg.blend_start_scale == 0 and cfg.keep_scales <= cfg.observe_start, \
            'loose_region needs blend_bg=1, blend_start_scale=0, keep_scales <= refine_observe_start'
        assert cfg.loose_region in ('bound', 'bbox'), cfg.loose_region
        region = bound.float()
        if cfg.loose_region == 'bbox':
            ys, xs = torch.nonzero(bound, as_tuple=True)
            region = torch.zeros_like(region)
            region[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1] = 1
        masks.region = region
        loose = True
    log_refine = dict(scales=[], C=[], D=[], E=[], R=[], M=[], thresh=[])
    log_blend = []
    corr_out = None

    def _clean_vacated(summed_e_cur, summed_s_cur, si_, stage_):
        """Fill M_0 \\ T cells of the running edit sum with propagated clean source background latent."""
        if (not cfg.vacate_cleanup or masks.obj is None or summed_e_cur is None or summed_s_cur is None
                or si_ < cfg.apply_start):
            return summed_e_cur
        vac_px = ((masks.base0 > 0.5) & (masks.obj <= cfg.vacate_thresh)).float()
        if not bool(vac_px.any()):
            return summed_e_cur
        fill_lat = MaskPyramid.frac(vac_px, fh, fw) > cfg.vacate_fill_thresh
        known_lat = MaskPyramid.frac(masks.base0, fh, fw) <= 0.5
        before = summed_e_cur.float()
        filled = fill_vacated_latent(summed_e_cur, fill_lat, known_lat, reference=summed_s_cur,
                                     iters=cfg.vacate_fill_iters)
        delta = float((filled.float() - before).abs().mean().item()) if filled.numel() else 0.0
        ctx.vacate_stats.append(dict(scale=int(si_), stage=str(stage_),
                                     fill_cells=int(fill_lat.sum().item()),
                                     known_cells=int(known_lat.sum().item()), delta=delta))
        return filled

    rng = None
    if cfg.seed is not None:
        model.rng.manual_seed(cfg.seed)
        rng = model.rng

    # ---- SOS: E <- SOS_target, U (and S) <- SOS_null
    last_stage = cond.unsqueeze(1) + model.pos_start.expand(n_rows, 1, -1)      # [R, 1, C]

    if model.num_block_chunks > 1:
        chunks = [list(c.module) for c in model.block_chunks]
    else:
        chunks = [list(model.blocks)]

    for b in model.unregistered_blocks:
        b.sa.kv_caching(True)
    summed_e = summed_s = summed_a = None          # summed_a: edit residuals, never blended
    try:
        for si, pn in enumerate(scale_schedule):
            ctx.si = si
            ctx.ca_map_sum, ctx.ca_map_cnt = None, 0
            masks.prepare(si)

            # Per-scale DINO correspondence -> source token indices on the chosen source scale grid.
            ctx.corr_cur = None
            if (cfg.corr_retain and ctx.corr_ready and ctx.corr_state is not None
                    and si >= cfg.corr_start_scale and si > cfg.corr_anchor_scale):
                s_src = si if cfg.corr_src_scale < 0 else min(int(cfg.corr_src_scale), si)
                hs, ws = scale_schedule[s_src][1], scale_schedule[s_src][2]
                src_offset = sum(scale_schedule[t][1] * scale_schedule[t][2] for t in range(s_src))
                gm = grid_matches(ctx.corr_state, pn[1], pn[2], hs, ws)
                ctx.corr_cur = dict(src_idx_abs=(gm['src_idx'] + src_offset).to(device),
                                    sims=gm['sims'].to(device), src_scale=s_src)

            layer_idx = 0
            for chunk_idx, chunk in enumerate(chunks):
                if (model.add_lvl_embeding_only_first_block and chunk_idx == 0) or not model.add_lvl_embeding_only_first_block:
                    last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    last_stage = edited_block(blk, last_stage, ctx, layer_idx)
                    layer_idx += 1

            # ---- P: CFG merge on logits (Infinity's add_cfg_on_logits), rows E and U only
            aredit_window = (cfg.aredit_mask
                             and cfg.aredit_start_scale <= si <= cfg.aredit_end_scale)
            if aredit_window:
                # Also evaluate row S (source bits, null prompt) so the AREdit drop can compare the source
                # and target bit probabilities at this scale.
                logits_all = edited_logits(model, last_stage, ctx).float()                # [3, L, V]
                logits_eu = logits_all[EDIT_ROWS]
                logits_src = logits_all[ROW_S:ROW_S + 1]
            else:
                logits_eu = edited_logits(model, last_stage[EDIT_ROWS], ctx).float()      # [2, L, V]
                logits_src = None
            L = logits_eu.shape[1]
            raw_logits_e = logits_eu[ROW_E:ROW_E + 1] if logits_src is not None else None
            D_cue = None
            if si in betas:                       # R: prompt-contrast cue, before temperature
                p = logits_eu.view(2, L, -1, 2).softmax(-1)[..., 1]                       # [2, L, d']
                D_cue = (p[0] - p[1]).abs().mean(-1)                                       # [L]
            logits_eu = logits_eu.mul(1 / tau_list[si])
            w = cfg_list[si]
            logits = w * logits_eu[ROW_E:ROW_E + 1] + (1 - w) * logits_eu[ROW_U:ROW_U + 1]   # [1, L, V]

            _, vh, vw = vae_scale_schedule[si]
            bits_src = src_bits[si].to(device=device).reshape(1, 1, vh, vw, -1)
            lam = src_bias[si]
            b_tok = (_src_token_bits(model, bits_src)
                     if (logits_src is not None or lam > 0) else None)                   # [L, d']

            # ---- AREdit: per-bit adaptive mask from source-vs-target bit probability drop
            aredit_bit_mask = None
            aredit_score = None
            aredit_p_tgt = None
            if logits_src is not None:
                aredit_bit_mask, aredit_token_score, _, _, aredit_p_tgt = aredit_bit_drop(
                    raw_logits_e, logits_src, b_tok, cfg.aredit_bit_thresh)
                aredit_score = aredit_token_score.view(pn[1], pn[2])

            # ---- R: refine the target mask BEFORE sampling/blending at this scale.
            # The target mask T = masks.obj is recomputed from CA/D inside the bounded region; the edit/blend
            # mask is M_0 U T (not a growth-only historical union, so earlier coarse over-growth can be removed).
            mask_updated = False
            if si in betas:
                with torch.autocast('cuda', enabled=False):
                    _, h, w_ = pn
                    Dm = D_cue.view(h, w_)
                    if ctx.ca_map_cnt > 0:
                        C_cue = (ctx.ca_map_sum / ctx.ca_map_cnt).view(h, w_)
                        alpha = cfg.refine_alpha
                    else:                                  # no cross-attention block observed: D alone
                        C_cue, alpha = torch.zeros_like(Dm), 0.0
                    E_cue = alpha * _qnorm(C_cue, cfg.refine_quantile) + \
                        (1 - alpha) * _qnorm(Dm, cfg.refine_quantile)
                    E_f = F.interpolate(E_cue[None, None], size=(fh, fw), mode='bilinear', align_corners=False)[0, 0]
                    beta = betas[si]
                    R = E_f if R is None else (1 - beta) * R + beta * E_f
                    thr = float('nan')
                    if si >= cfg.apply_start:                  # observe-only scales leave M unchanged
                        R_pix = F.interpolate(R[None, None], size=masks.base.shape, mode='bilinear',
                                              align_corners=False)[0, 0]
                        vals = R_pix[bound]
                        if cfg.refine_thresh >= 0:
                            thr = float(cfg.refine_thresh)
                        else:
                            thr = _otsu(vals) if vals.numel() else 1.0
                        grow = ((R_pix > thr) & bound).float()
                        if cfg.refine_close_px > 0 and grow.sum() > 0:
                            grow = close_mask_px(grow, cfg.refine_close_px) * bound.float()
                        if grow.sum() > 0 and si >= cfg.refine_obj_scale:
                            masks.obj = grow
                        if masks.obj is not None:
                            # Current edit mask: old-pose region M_0 (needed to clear it) + current target T.
                            masks.base = torch.maximum(masks.base0, masks.obj)
                        else:
                            masks.base = torch.maximum(masks.base0, grow)
                        mask_updated = True
                log_refine['scales'].append(si)
                log_refine['C'].append(_to_np(C_cue))
                log_refine['D'].append(_to_np(Dm))
                log_refine['E'].append(_to_np(E_cue))
                log_refine['R'].append(_to_np(R))
                log_refine['M'].append(_to_np(MaskPyramid.frac(masks.base, fh, fw)))
                log_refine['thresh'].append(thr)

            # Keep the loose bound through the FIRST applied scale so the coarse target residual can draw the
            # new pose freely; close the loose phase from the next scale on, after CA/D observed that loose state.
            if mask_updated and loose and si > cfg.apply_start:
                loose = False
                masks.region = None

            # Rebuild previous running sums with the updated mask once loose is closed: residuals outside the
            # current edit mask are replaced by the exact source sum (stops earlier growth/old edits propagating).
            if (mask_updated and not loose and cfg.blend_bg and summed_e is not None
                    and si >= max(cfg.keep_scales, cfg.blend_start_scale)):
                with torch.autocast('cuda', enabled=False):
                    m_h = masks.blend_mask(si).to(summed_e.dtype).view(1, 1, 1, fh, fw)
                summed_e = m_h * summed_e + (1 - m_h) * summed_s

            # Old-pose cleanup at rebuild: M_0 \ T (vacated old silhouette) must be background, not an
            # old-object residual. Fill those coarse latent cells from surrounding clean source background.
            if mask_updated and not loose:
                summed_e = _clean_vacated(summed_e, summed_s, si, 'rebuild')

            # ---- L: soft source bias on object tokens
            if lam > 0:
                fgw = masks.q_fg_bool.view(L, 1, 1).float()
                logits = (logits.view(L, -1, 2) + lam * fgw * F.one_hot(b_tok, 2).float()).view(1, L, -1)

            # ---- sample bits once
            idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits.reshape(1, -1, 2), rng=rng, top_k=cfg.top_k, top_p=cfg.top_p, num_samples=1)[:, :, 0]
            idx = idx.reshape(1, pn[1], pn[2], -1)                                      # [1, h, w, d']
            if (cfg.aredit_reassembly and aredit_bit_mask is not None
                    and si >= cfg.aredit_start_scale):
                # Source-anchored AREdit reassembly:
                #   gate = new-object target mask T when available, else M0 (s2 before refinement)
                #   keep the source bit by default inside the gate; flip to the target sample ONLY when the
                #   source-row probability drops (drop > tau) AND the target assigns the source bit a low
                #   probability (<= flip_max_prob) - i.e. the target strongly prefers the opposite bit.
                # This keeps colour/breed/coat identity at coarse scales s2-s3 (which is where the previous
                # runs lost the breed) instead of flipping every bit whose probability merely moved.
                gate = masks.obj if masks.obj is not None else masks.base0
                gate_tok = MaskPyramid.frac(gate, pn[1], pn[2]).flatten() > cfg.q_fg_thresh
                flip_source = aredit_bit_mask & (aredit_p_tgt <= cfg.aredit_flip_max_prob)
                keep_source = (~flip_source) & gate_tok.unsqueeze(-1)
                src_tok = b_tok.view(1, pn[1], pn[2], -1).to(idx.dtype)
                idx = torch.where(keep_source.view(1, pn[1], pn[2], -1), src_tok, idx)
            if model.apply_spatial_patchify:
                idx = F.pixel_shuffle(idx.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)  # [1, 2h, 2w, d]
            bits_edit = idx.unsqueeze(1)                                                # [1, 1, h', w', d]
            bits_src = bits_src.reshape(bits_edit.shape).to(bits_edit.dtype)

            # ---- edited residual of this scale
            if si < cfg.keep_scales:
                if (cfg.loose_free_last_keep and si == cfg.keep_scales - 1
                        and cfg.loose_region != 'none' and masks.region is not None):
                    # Keep s0-s1 source everywhere; at the last kept scale (s2, 4x4) allow the target
                    # residual INSIDE the loose canvas while the source is kept outside it. This gives the
                    # coarse pose freedom without losing the source prefix for background/other tokens.
                    tok_h, tok_w = bits_edit.shape[2], bits_edit.shape[3]
                    region_tok = MaskPyramid.frac(masks.region, tok_h, tok_w) > cfg.q_fg_thresh
                    bits = torch.where(region_tok.view(1, 1, tok_h, tok_w, 1).bool(),
                                       bits_edit, bits_src)
                else:
                    bits = bits_src
            else:
                bits = bits_edit
            codes_e = vae.quantizer.lfq.indices_to_codes(bits, label_type='bit_label')      # [1, d, 1, h', w']
            codes_s = vae.quantizer.lfq.indices_to_codes(bits_src, label_type='bit_label')

            # ---- B: running sums on the finest VAE grid, hard-blended with M
            if si != n - 1:
                up_e = F.interpolate(codes_e, size=vae_scale_schedule[-1], mode=up_mode)
                up_s = F.interpolate(codes_s, size=vae_scale_schedule[-1], mode=up_mode)
            else:
                up_e, up_s = codes_e, codes_s
            summed_a = up_e if summed_a is None else summed_a + up_e
            if cfg.blend_bg and si >= max(cfg.keep_scales, cfg.blend_start_scale):
                with torch.autocast('cuda', enabled=False):
                    m_i = masks.blend_mask(si)
                log_blend.append(_to_np(m_i))
                if si == cfg.blend_start_scale and si > 0 and summed_e is not None:   # late start: rebuild F'
                    m_h = m_i.to(summed_e.dtype).view(1, 1, 1, fh, fw)
                    summed_e = m_h * summed_e + (1 - m_h) * summed_s
                m_i = m_i.to(up_e.dtype).view(1, 1, 1, fh, fw)
                up_e = m_i * up_e + (1 - m_i) * up_s
            summed_e = up_e if summed_e is None else summed_e + up_e
            summed_s = up_s if summed_s is None else summed_s + up_s

            # Keep the vacated old-pose region as clean background after every detail-scale residual too
            # (no old-pose ghost can survive from a single coarse/detail residual or from s0-s2 source bits).
            if not loose:
                summed_e = _clean_vacated(summed_e, summed_s, si, 'after')

            # ---- C: DINOv2 correspondence anchor.
            # Decode the partial edited image after the coarse pose is formed, extract dense source/target
            # features, and cache the top-k semantic source matches for all later scales.
            if (cfg.corr_retain and si == cfg.corr_anchor_scale and si < n - 1
                    and summed_e is not None and not ctx.corr_ready):
                try:
                    src_img = source_image if source_image is not None else _decode_summed(vae, summed_s)
                    ed_partial = _decode_summed(vae, summed_e)
                    f_src = extract_dino_features(src_img, model_name=cfg.corr_model,
                                                  device=summed_e.device, size=cfg.corr_dino_size)
                    f_tgt = extract_dino_features(ed_partial, model_name=cfg.corr_model,
                                                  device=summed_e.device, size=cfg.corr_dino_size)
                    sh, sw = f_src.shape[0], f_src.shape[1]
                    m0_patch = MaskPyramid.frac(masks.base0, sh, sw) > cfg.corr_src_mask_thresh
                    corr_state = compute_correspondence(f_tgt, f_src, m0_patch, topk=cfg.corr_topk)
                    ctx.corr_state = corr_state
                    ctx.corr_ready = True
                    ctx.corr_stats = dict(
                        anchor_scale=int(si), src_grid=[int(sh), int(sw)],
                        tgt_grid=[int(f_tgt.shape[0]), int(f_tgt.shape[1])],
                        candidates=int(m0_patch.sum().item()),
                        mean_sim=float(corr_state['sims'].mean().item()),
                        min_sim=float(corr_state['sims'].min().item()),
                    )
                    corr_out = dict(coords=_to_np(corr_state['coords']),
                                    sims=_to_np(corr_state['sims']),
                                    src_grid=np.asarray([sh, sw]),
                                    tgt_grid=_to_np(corr_state['tgt_grid']))
                    print(f'[corr] anchor s{si}: dino grid {f_tgt.shape[0]}x{f_tgt.shape[1]} <- {sh}x{sw}, '
                          f'candidates={int(m0_patch.sum().item())}, '
                          f'mean_sim={corr_state["sims"].mean().item():.3f}')
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f'[corr] disabled after error at scale {si}: {e}')
                    ctx.corr_ready = False
            if si != n - 1:
                last_stage = _next_stage(model, summed_e, summed_s, vae_scale_schedule[si + 1], up_mode, n_rows)
    finally:
        for b in model.unregistered_blocks:
            b.sa.kv_caching(False)

    return dict(edited=_decode_summed(vae, summed_e), recon=_decode_summed(vae, summed_s),
                mask=_to_np(masks.base), mask0=_to_np(masks.base0),
                obj=None if masks.obj is None else _to_np(masks.obj),        # new-object (target) map, refine only
                blend=log_blend, refine=log_refine,
                corr=corr_out, corr_stats=ctx.corr_stats, vacate_stats=ctx.vacate_stats)


_HEAD_STOP = {'with', 'in', 'on', 'of', 'to', 'next', 'over', 'from', 'for', 'at', 'behind', 'facing', 'and', 'under',
              'holding', 'wearing', 'near', 'by', 'hits', 'sawed'}      # last two: verbs in CPAM object prompts
# function words dropped by find_object_token_ids(mode='content')
_CONTENT_STOP = {'a', 'an', 'the', 'of', 'with', 'in', 'on', 'to', 'at', 'and', 'for', 'by', 'from', 'its', 'their',
                 'his', 'her', 'photo', 'image', 'picture'}


def head_word(object_prompt: str) -> str:
    """Head noun of an object phrase, heuristically: cut at the first preposition / conjunction, then the last word
    that is not an -ing form ('a sitting dog' -> dog, 'A goat jumping over a cat' -> goat, 'A cyclist riding' ->
    cyclist, 'a cat facing the camera' -> cat)."""
    words = [w.strip('.,!?;:"\'') for w in object_prompt.split()]
    words = [w for w in words if w]
    for j, w in enumerate(words):
        if j > 0 and w.lower() in _HEAD_STOP:
            words = words[:j]
            break
    cand = [w for w in words if not w.lower().endswith('ing')] or words
    return cand[-1] if cand else object_prompt


def _find_sub(seq: List[int], sub: List[int], lo: int = 0, hi: Optional[int] = None) -> int:
    hi = len(seq) if hi is None else hi
    for s in range(lo, hi - len(sub) + 1):
        if sub and seq[s:s + len(sub)] == sub:
            return s
    return -1


def find_object_token_ids(tokenizer, target_text: str, object_prompt: Optional[str], mode: str = 'object') -> List[int]:
    """
    Positions of the object's tokens inside target_text's T5 tokens (for the cross-attention cue).
    mode 'object': all tokens of object_prompt; 'head': only the head noun of object_prompt (falls back to 'object').
    """
    tgt = tokenizer(target_text, add_special_tokens=True).input_ids
    if not object_prompt:
        return list(range(max(len(tgt) - 1, 1)))
    obj = tokenizer(object_prompt, add_special_tokens=False).input_ids
    span = None
    s = _find_sub(tgt, obj)                                     # exact sub-sequence
    if s >= 0:
        span = list(range(s, s + len(obj)))
    if mode == 'head':
        word = head_word(object_prompt)
        lo, hi = (span[0], span[-1] + 1) if span else (0, len(tgt) - 1)
        for variant in (word, word.lower(), word.capitalize()):
            sub = tokenizer(variant, add_special_tokens=False).input_ids
            for a, b in ((lo, hi), (0, len(tgt) - 1)):          # inside the object span first, then anywhere
                s = _find_sub(tgt, sub, a, b)
                if s >= 0:
                    return list(range(s, s + len(sub)))
    if span and mode == 'content':                          # object tokens without articles / prepositions / punct.
        pieces = tokenizer.convert_ids_to_tokens([tgt[i] for i in span])
        words, keep = [], []                                # group sentencepiece pieces into words ('▁' starts one)
        for i, p in zip(span, pieces):
            if p.startswith('▁') or not words:
                words.append([i, p.lstrip('▁')])
            else:
                words[-1].extend([i, p])
        for w in words:
            ids, text = w[0::2], ''.join(w[1::2]).lower().strip('.,!?')
            if text and text not in _CONTENT_STOP:
                keep += ids
        return keep if keep else span
    if span:
        return span
    lower = tokenizer(object_prompt.lower(), add_special_tokens=False).input_ids
    ids = [i for i, t in enumerate(tgt[:-1]) if t in set(obj) | set(lower)]
    return ids if ids else list(range(max(len(tgt) - 1, 1)))
