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
    loose_free_last_keep: bool = False  # free the last kept coarse scale (s2 4x4) INSIDE the loose canvas; source outside
    # Scale 3 (4x4, zero-based s2) source-dominant mode: start from source bits inside the loose canvas and
    # allow only strong opposite target bits on at most scale3_change_budget of tokens (minor pose edit).
    scale3_keep_source: bool = False
    scale3_change_budget: float = 0.25  # max fraction of gate tokens allowed to change at scale 3
    scale3_flip_max_prob: float = 0.25  # flip a source bit only if target assigns it <= this probability

    # ---- C: correspondence-aligned source bias (two-pass; docs/EDIT1_SCALE3_MIX.md). A first pass
    # gives the new pose; DINOv2 matches each of its object patches to a source object patch (corr, see
    # tools/run_cpam_edit.py --corr_from). In this pass, at corr_scales and on the first pass's object tokens, the
    # bit logits get + corr_lambda * w * onehot(source bit of the MATCHED source token): source and target vote
    # together instead of the source bit at the same position overwriting the target. w = match confidence,
    # (sim - corr_sim_lo) / (corr_sim_hi - corr_sim_lo) clamped to [0, 1], so parts with no source counterpart
    # (a yawning mouth) follow the target.
    corr_lambda: float = 0.0
    # ---- H: in-pass content-matched source blend (single pass). At match_scales, every target-object token of
    # row E is matched to its most similar source-object token of row S by cosine similarity of the hidden state
    # after block match_layer (rows E and S run in the same batch), and its bit logits get
    # + match_lambda * w * onehot(bit of the MATCHED source token), w = clamp((sim - lo) / (hi - lo), 0, 1).
    # Unlike retain / reassembly this follows the new pose: a moved part takes the bits of the same source part.
    match_lambda: float = 0.0
    match_scales: Sequence[Tuple[int, int]] = ((3, 5),)   # zero-based inclusive; (3, 5) = scales 4-6
    match_layer: int = 15
    match_sim_lo: float = 0.5
    match_sim_hi: float = 0.8
    corr_scales: Sequence[Tuple[int, int]] = ((2, 5),)   # zero-based inclusive; (2, 5) = scales 3-6
    corr_sim_lo: float = 0.55
    corr_sim_hi: float = 0.75
    # lambda at the free scale 3 step (keep_scales - 1) only; < 0 = corr_lambda. A large value (e.g. 50) is close
    # to copying the matched source bits there: the source sets the coarse appearance of each part in the new layout.
    corr_lambda_s3: float = -1.0
    # scale 3 gate on the target's own probability p of the matched source bit (before the bias), so the bias settles
    # what the target leaves open but does not overrule what it is sure of (the new layout / view):
    #   'none'  every bit gets lambda_s3 * w
    #   'bit'   each bit gets lambda_s3 * w * clamp((p - lo) / (hi - lo), 0, 1)
    #   'token' each token gets the same, with p = the token's mean over its bits
    corr_s3_gate: str = 'none'
    corr_s3_gate_lo: float = 0.2
    corr_s3_gate_hi: float = 0.4
    # Scale 4 (6x6, zero-based s3) samples the pose freely, then uses the same AREdit reassembly rule
    # as scales 5-6: keep source bits inside target mask T where drop <= aredit_bit_thresh.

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
    # Which two bit distributions the drop compares (docs/EDIT1_TWEAKS.md, experiment E5):
    #   'src'    drop = p_S(raw)   - p_E(raw)      row S on the source prefix vs row E on the edited prefix (default)
    #   'uncond' drop = p_U(raw)   - p_E(raw)      rows U and E share the edited prefix: the prompt's effect only
    #   'cfg'    drop = p_S(raw)   - p_cfg         p_cfg = the CFG + temperature distribution that is sampled
    aredit_rule: str = 'src'

    # ---- S: identity (self-attention to the source object), for records with retain_object
    retain_object: bool = False
    retain_mode: str = 'soft'           # 'soft': own K/V + source object K/V; 'hard' (CPAM): source object K/V only
    retain_start_scale: int = 8
    retain_start_layer: int = 14
    # Optional inclusive bands overriding the monotonic starts above. Layer bands use block indices
    # 0..depth-1; scale bands use zero-based scale indices (runner converts 1-based CLI scale bands).
    retain_layer_bands: Optional[Sequence[Tuple[int, int]]] = None
    retain_scale_bands: Optional[Sequence[Tuple[int, int]]] = None
    retain_src_min_scale: int = 8       # attend only to source object keys of scales >= this (0 = all scales)
    # soft retain: added to the attention logits of the SOURCE keys (own keys unchanged), i.e. each source key's
    # softmax weight is multiplied by exp(retain_src_logit) (1.39 = x4). 0 = plain concatenation (old behaviour)
    retain_src_logit: float = 0.0
    # soft retain: False = the query-to-SOURCE-key logits use the keys/queries WITHOUT 2D RoPE (content matching, no
    # pull towards the same position in the source); own keys keep RoPE. True = RoPE everywhere (old behaviour)
    retain_src_rope: bool = True
    # soft retain, RoPE kept (docs/EDIT1_TWEAKS.md, experiment E1):
    #   retain_src_pos 'same': source keys keep their own positions (default). 'bbox': each source key is rotated
    #     at its position mapped by the affine box map bbox(M_0) -> bbox(T) (on its own scale grid), so the source
    #     object "sits" in the new box instead of pulling queries back to the old location.
    #   retain_src_exclude r > 0: a retain query ignores source keys whose (mapped) position is within r of its own
    #     position (r = fraction of the image side; SOS always kept), so it cannot copy what was at its own spot.
    retain_src_pos: str = 'same'
    retain_src_exclude: float = 0.0
    # rows written by retain: 'eu' = E and U (default; CFG's E - U then cancels most of the identity signal),
    # 'e' = E only (U stays unretained, so CFG amplifies the source-identity signal by w)
    retain_rows: str = 'eu'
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
        # vacate reads the source background K/V; AREdit reads the source stream's bit probabilities
        return self.route or self.retain_object or self.vacate_bg_kv or self.aredit_mask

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
        # token centres in normalised image coordinates (y, x in [0, 1]), all scales concatenated in cache order,
        # and each token's scale grid; used by retain_src_pos='bbox' and retain_src_exclude
        dev = self.base0.device
        pos, grid, starts, s = [], [], [], 0
        for _, h, w in scale_schedule:
            yy, xx = torch.meshgrid((torch.arange(h, device=dev) + 0.5) / h, (torch.arange(w, device=dev) + 0.5) / w,
                                    indexing='ij')
            pos.append(torch.stack((yy.flatten(), xx.flatten()), -1))
            grid.append(torch.tensor([[h, w, s]], device=dev).expand(h * w, 3))
            starts.append(s)
            s += h * w
        self.tok_pos = torch.cat(pos).float()                 # [N_all, 2]
        self.tok_grid = torch.cat(grid)                       # [N_all, 3]: (h, w, start offset) of the token's scale
        self.scale_starts = starts
        self.src_rope_idx = None                              # [N_cached] rope row per cached source key ('bbox')
        self.src_exclude = None                               # [n_q, n_src_obj] bool: source key hidden from query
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
        self._prepare_src_positions(si)

    @staticmethod
    def _bbox(m: torch.Tensor) -> Optional[torch.Tensor]:
        """Normalised box (y0, x0, y1, x1) of a pixel-grid mask, or None if empty."""
        ys, xs = (m > 0.5).nonzero(as_tuple=True)
        if ys.numel() == 0:
            return None
        H, W = m.shape
        return torch.stack((ys.min() / H, xs.min() / W, (ys.max() + 1) / H, (xs.max() + 1) / W)).float()

    def _prepare_src_positions(self, si: int):
        """retain_src_pos='bbox' / retain_src_exclude: mapped source key positions for this scale's retain."""
        c = self.cfg
        self.src_rope_idx = self.src_exclude = None
        if not c.retain_object or (c.retain_src_pos == 'same' and c.retain_src_exclude <= 0):
            return
        n_cached = self.scale_starts[si] + self.scale_schedule[si][1] * self.scale_schedule[si][2]
        kpos = self.tok_pos[:n_cached]                        # source key positions (cache order)
        if c.retain_src_pos == 'bbox' and self.obj is not None:
            b0, bt = self._bbox(self.base0), self._bbox(self.obj)
            if b0 is not None and bt is not None:
                lo0, sz0 = b0[:2], (b0[2:] - b0[:2]).clamp_min(1e-6)
                lot, szt = bt[:2], (bt[2:] - bt[:2])
                kpos = ((kpos - lo0) / sz0 * szt + lot).clamp(0, 1 - 1e-6)
        if c.retain_src_pos == 'bbox':
            g = self.tok_grid[:n_cached]                      # rope row of the mapped position on the key's own grid
            r = torch.minimum((kpos[:, 0] * g[:, 0]).floor().long(), g[:, 0] - 1)
            col = torch.minimum((kpos[:, 1] * g[:, 1]).floor().long(), g[:, 1] - 1)
            idx = g[:, 2] + r * g[:, 1] + col
            idx[0] = 0                                        # SOS
            self.src_rope_idx = idx
        if c.retain_src_exclude > 0 and self.q_fg_idx.numel():
            qpos = self.tok_pos[self.scale_starts[si] + self.q_fg_idx]             # [n_q, 2]
            kp = kpos[self.key_obj[:n_cached]]                                     # [n_src, 2]
            ex = torch.cdist(qpos, kp) < c.retain_src_exclude                       # [n_q, n_src]
            ex[:, 0] = False                                                       # SOS (first selected key)
            self.src_exclude = ex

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
        if not c.retain_object:
            return False
        if c.retain_layer_bands:
            if not any(lo <= layer_idx <= hi for lo, hi in c.retain_layer_bands):
                return False
        elif layer_idx < c.retain_start_layer:
            return False
        if c.retain_scale_bands:
            if not any(lo <= self.si <= hi for lo, hi in c.retain_scale_bands):
                return False
        elif self.si < c.retain_start_scale:
            return False
        return True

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
        if self.ca_probe is None or self.si > self.ca_probe.max_scale:
            return False
        scales = getattr(self.ca_probe, 'scales', None)
        return scales is None or self.si in scales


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


def _soft_source_attn(q, k, v, q_idx, key_mask, scale, src_logit: float = 0.0,
                      k_src: Optional[torch.Tensor] = None, src_exclude: Optional[torch.Tensor] = None):
    """Rows E and U: queries q_idx attend to their OWN K/V (every cached scale) plus the source row's K/V in key_mask.
    src_logit is added to the attention logits of the source keys (0 = plain concatenation).
    k_src: optional replacement for the selected source keys [1, H, m, c] (e.g. rotated at box-mapped positions).
    src_exclude: optional [n, m] bool, True = that source key is hidden from that query."""
    qs = q[EDIT_ROWS][:, :, q_idx]                         # [2, H, n, c]
    n_e = qs.shape[0]
    if k_src is None:
        k_src = k[ROW_S:ROW_S + 1][:, :, key_mask]
    ks = torch.cat((k[EDIT_ROWS], k_src.to(k.dtype).expand(n_e, -1, -1, -1)), dim=2)
    vs = torch.cat((v[EDIT_ROWS], v[ROW_S:ROW_S + 1][:, :, key_mask].expand(n_e, -1, -1, -1)), dim=2)
    bias = None
    if src_logit != 0.0 or src_exclude is not None:
        n_own, n_src = k.shape[2], ks.shape[2] - k.shape[2]
        src_part = torch.full((1, n_src), src_logit, device=qs.device, dtype=qs.dtype)
        if src_exclude is not None:
            src_part = src_part.expand(src_exclude.shape[0], -1).masked_fill(src_exclude, float('-inf'))  # [n, m]
        own_part = torch.zeros(src_part.shape[0], n_own, device=qs.device, dtype=qs.dtype)
        bias = torch.cat((own_part, src_part), dim=1)                             # [1 or n, own+src]
    return slow_attn(query=qs, key=ks, value=vs, scale=scale, attn_mask=bias, dropout_p=0)


def _rotate_rope(x: torch.Tensor, rope_rows: torch.Tensor) -> torch.Tensor:
    """apply_rotary_emb's rotation for keys at arbitrary rope rows. x: [1, H, m, c]; rope_rows: [2, m, c/2]."""
    with torch.autocast(device_type='cuda', enabled=False):
        xf = x.float().reshape(*x.shape[:-1], -1, 2)
        cos, sin = rope_rows[0], rope_rows[1]
        out = torch.stack((cos * xf[..., 0] - sin * xf[..., 1], sin * xf[..., 0] + cos * xf[..., 1]), dim=-1)
        return out.reshape(x.shape).to(x.dtype)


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
    no_rope = (not ctx.cfg.retain_src_rope) and ctx.cfg.retain_object and B > ROW_S
    box_pos = ctx.cfg.retain_src_pos == 'bbox' and ctx.cfg.retain_object and B > ROW_S and not no_rope
    need_raw = no_rope or box_pos                           # cache un-rotated source keys
    q_raw = q if no_rope else None                          # un-rotated queries / source keys (retain without RoPE)
    k_src_raw = k[ROW_S:ROW_S + 1] if need_raw else None
    q, k = apply_rotary_emb(q, k, ctx.scale_schedule, ctx.rope2d_freqs_grid, sa.pad_to_multiplier, sa.rope2d_normalized_by_hw, ctx.si)

    # KV cache over scales (one cache per row; row S's cache is the source K/V)
    if sa.cached_k is None:
        sa.cached_k, sa.cached_v = k, v
        sa.cached_k_src_raw = k_src_raw
    else:
        if need_raw:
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
            k_src = None
            if box_pos and m.src_rope_idx is not None:      # source keys rotated at box-mapped positions
                rope = ctx.rope2d_freqs_grid[str(tuple(ctx.scale_schedule))].to(k.device)   # [2,1,1,1,N,c/2]
                rows = rope[:, 0, 0, 0][:, m.src_rope_idx[m.key_obj]]                      # [2, m, c/2]
                k_src = _rotate_rope(k_src_raw[:, :, m.key_obj], rows)
            r = _soft_source_attn(q, k, v, m.q_fg_idx, m.key_obj, sa.scale, ctx.cfg.retain_src_logit,
                                  k_src=k_src, src_exclude=m.src_exclude)
        else:
            r = _masked_source_attn(q, k, v, m.q_fg_idx, m.key_obj, sa.scale)
        if ctx.cfg.retain_rows == 'e':                      # retain on row E only; U stays the plain null stream
            oup[ROW_E, :, m.q_fg_idx] = r[0].to(oup.dtype)
        else:
            oup[EDIT_ROWS, :, m.q_fg_idx] = r.to(oup.dtype)
    if ctx.cfg.vacate_bg_kv and m.q_vac_idx.numel():       # vacated: fill from the source background
        vattn = _soft_source_attn if ctx.cfg.vacate_mode == 'soft' else _masked_source_attn
        oup[EDIT_ROWS, :, m.q_vac_idx] = vattn(q, k, v, m.q_vac_idx, m.key_bg, sa.scale).to(oup.dtype)
    if ctx.cfg.retain_bg_kv and not ctx.cfg.route and m.q_bg_idx.numel() and ctx.retain_active(layer_idx):
        oup[EDIT_ROWS, :, m.q_bg_idx] = _masked_source_attn(q, k, v, m.q_bg_idx, m.key_bg, sa.scale).to(oup.dtype)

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
    drop [L,d'], p_src [L,d'], p_tgt [L,d']), where token_score is the fraction of editable bits per token.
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


def corr_token_map(corr: dict, h: int, w: int, lo: float, hi: float):
    """Target token grid (h, w) -> (source token flat index on the same (h, w) grid [L] long, weight [L] float).

    corr: coords [gh, gw, 2] normalised (y, x) of the matched source patch centre for every target DINO patch,
    sims [gh, gw] match cosine similarity, valid [gh, gw] bool (target object patches of the first pass).
    Each token samples s x s points of its cell; the matched source token is the most frequent one among the valid
    points, the weight is (fraction of valid points >= 0.5) * clamp((mean sim - lo) / (hi - lo), 0, 1)."""
    coords, sims, valid = corr['coords'], corr['sims'].float(), corr['valid']
    gh, gw = valid.shape
    dev = coords.device
    s = max(2, 2 * int(np.ceil(max(gh / h, gw / w))))
    off = (torch.arange(s, device=dev, dtype=torch.float32) + 0.5) / s
    py = ((torch.arange(h, device=dev, dtype=torch.float32)[:, None] + off[None]) / h * gh).long().clamp(0, gh - 1)
    px = ((torch.arange(w, device=dev, dtype=torch.float32)[:, None] + off[None]) / w * gw).long().clamp(0, gw - 1)
    pidx = (py[:, None, :, None] * gw + px[None, :, None, :]).reshape(h * w, s * s)      # [L, s*s] patch index
    v = valid.reshape(-1)[pidx]                                                        # [L, s*s]
    c = coords.reshape(-1, 2)[pidx]                                                    # [L, s*s, 2]
    sy = (c[..., 0] * h).long().clamp(0, h - 1)
    sx = (c[..., 1] * w).long().clamp(0, w - 1)
    cand = sy * w + sx                                                                 # [L, s*s]
    L = h * w
    votes = torch.zeros(L, L, device=dev)
    votes.scatter_add_(1, cand, v.float())
    src_idx = votes.argmax(1)
    frac = v.float().mean(1)
    sim = (sims.reshape(-1)[pidx] * v).sum(1) / v.float().sum(1).clamp_min(1)
    conf = ((sim - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
    return src_idx, conf * (frac >= 0.5).float()


def _src_token_bits(model, bits_src: torch.Tensor) -> torch.Tensor:
    """Source bits [1, 1, h', w', d] (VAE grid) -> token layout [L, d'] (long), matching the sampled idx."""
    b = bits_src[:, 0].float()                                   # [1, h', w', d]
    if model.apply_spatial_patchify:
        b = F.pixel_unshuffle(b.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)    # [1, h, w, 4d]
    return b.reshape(-1, b.shape[-1]).round().long()


def _to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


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
    corr: Optional[dict] = None,
):
    """
    :param scale_schedule: [(1, h_i, w_i)] token grid of each scale (Infinity's scale_schedule)
    :param src_bits: vae.encode(...)[3], the source bit labels per scale, each [1, 1, h', w', d] on the VAE grid
    :param tgt_text_cond: encode_prompt(target_text) = (kv_compact, lens, cu_seqlens_k, Ltext), batch of 1
    :param mask_hw: [H, W] float {0,1} edit mask M_0 on the pixel grid of the encoded image
    :param ca_probe: optional callable(si, layer_idx, attn [H, L, N]) with attribute max_scale (tools/ca_probe.py)
    :param corr: optional first-pass correspondence for cfg.corr_lambda > 0 (see corr_token_map)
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
        if cfg.aredit_rule not in ('src', 'uncond', 'cfg'):
            raise ValueError("aredit_rule must be 'src', 'uncond' or 'cfg'")
    if cfg.retain_src_pos not in ('same', 'bbox'):
        raise ValueError("retain_src_pos must be 'same' or 'bbox'")
    if cfg.retain_src_pos == 'bbox' and not cfg.retain_src_rope:
        raise ValueError("retain_src_pos='bbox' needs retain_src_rope=True (it re-rotates the source keys)")
    if cfg.retain_src_exclude > 0 and cfg.retain_mode != 'soft':
        raise ValueError('retain_src_exclude needs retain_mode=soft')
    if cfg.retain_rows not in ('eu', 'e'):
        raise ValueError("retain_rows must be 'eu' or 'e'")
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
    log_corr = []
    log_match = []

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

            match_on = (cfg.match_lambda > 0 and cfg.retain_object and n_rows > ROW_S
                        and any(lo <= si <= hi for lo, hi in cfg.match_scales))
            match_feat = None
            layer_idx = 0
            for chunk_idx, chunk in enumerate(chunks):
                if (model.add_lvl_embeding_only_first_block and chunk_idx == 0) or not model.add_lvl_embeding_only_first_block:
                    last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                for blk in chunk:
                    last_stage = edited_block(blk, last_stage, ctx, layer_idx)
                    if match_on and layer_idx == cfg.match_layer:
                        match_feat = last_stage[[ROW_E, ROW_S]].float()                 # [2, L, C]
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
            raw_logits_u = logits_eu[ROW_U:ROW_U + 1] if logits_src is not None else None   # views: stay raw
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
            aredit_drop = None
            aredit_p_src = None
            aredit_p_tgt = None
            if logits_src is not None:
                # which pair of distributions is compared (aredit_rule): reference = "source-like", target = edit
                if cfg.aredit_rule == 'uncond':          # same edited prefix: prompt effect only
                    ref_logits, tgt_logits = raw_logits_u, raw_logits_e
                elif cfg.aredit_rule == 'cfg':           # against the distribution that is actually sampled
                    ref_logits, tgt_logits = logits_src, logits
                else:                                    # 'src': source row vs raw target row (AREdit-style)
                    ref_logits, tgt_logits = logits_src, raw_logits_e
                aredit_bit_mask, aredit_token_score, aredit_drop, aredit_p_src, aredit_p_tgt = aredit_bit_drop(
                    tgt_logits, ref_logits, b_tok, cfg.aredit_bit_thresh)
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

            # Keep the loose canvas through the FIRST applied scale so the coarse target residual can draw the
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

            # ---- H: in-pass content-matched source blend
            match_pending = None
            if match_feat is not None:
                q_idx = masks.q_fg_idx
                k_idx = masks.k_obj[-1].nonzero(as_tuple=True)[0]
                if q_idx.numel() and k_idx.numel():
                    # centre each row on its mean token: the residual stream has a large component shared by
                    # all tokens (raw cosine is 0.86-0.96 everywhere), which hides the part-specific signal
                    fE = match_feat[0] - match_feat[0].mean(0, keepdim=True)
                    fS = match_feat[1] - match_feat[1].mean(0, keepdim=True)
                    fe = F.normalize(fE[q_idx], dim=-1)
                    fs = F.normalize(fS[k_idx], dim=-1)
                    sim, j = (fe @ fs.T).float().max(1)                                  # [n_q]
                    m_src = k_idx[j]
                    w_m = ((sim - cfg.match_sim_lo) / max(cfg.match_sim_hi - cfg.match_sim_lo, 1e-6)).clamp(0, 1)
                    sb = (b_tok if b_tok is not None else _src_token_bits(model, bits_src)).to(logits.device)
                    tb = sb[m_src]                                                       # [n_q, d']
                    lg = logits.view(L, -1, 2).clone()
                    p_m = lg[q_idx].float().softmax(-1).gather(-1, tb.unsqueeze(-1)).squeeze(-1)
                    lg[q_idx] = lg[q_idx] + cfg.match_lambda * w_m.view(-1, 1, 1).to(lg.dtype) * \
                        F.one_hot(tb, 2).to(lg.dtype)
                    logits = lg.view(1, L, -1)
                    qs = torch.quantile(sim, torch.tensor([0.1, 0.5, 0.9], device=sim.device)).tolist()
                    log_match.append(dict(scale=si, n_q=int(q_idx.numel()), n_k=int(k_idx.numel()),
                                          sim_q10_50_90=qs, mean_w=float(w_m.mean()),
                                          same_pos=float((m_src == q_idx).float().mean()),
                                          p_src_pre=float(p_m.mean()), q_idx=q_idx.tolist(),
                                          src_idx=m_src.tolist(), sim=[round(float(x), 3) for x in sim],
                                          hw=[int(pn[1]), int(pn[2])]))
                    match_pending = (q_idx, tb, w_m > 0)

            # ---- L: soft source bias on object tokens
            if lam > 0:
                fgw = masks.q_fg_bool.view(L, 1, 1).float()
                logits = (logits.view(L, -1, 2) + lam * fgw * F.one_hot(b_tok, 2).float()).view(1, L, -1)

            # ---- C: correspondence-aligned source bias (the matched source token's bit, not the same position)
            corr_pending = None
            lam_c = (cfg.corr_lambda_s3 if (si == cfg.keep_scales - 1 and cfg.corr_lambda_s3 >= 0)
                     else cfg.corr_lambda)
            if (corr is not None and lam_c > 0
                    and any(lo <= si <= hi for lo, hi in cfg.corr_scales)):
                _, h, w_ = pn
                c_idx, c_w = corr_token_map(corr, h, w_, cfg.corr_sim_lo, cfg.corr_sim_hi)
                sb = (b_tok if b_tok is not None else _src_token_bits(model, bits_src)).to(logits.device)
                tgt_bits = sb[c_idx]                                                     # [L, d'] matched source bits
                act = c_w > 0
                p_pre = logits.view(L, -1, 2).float().softmax(-1).gather(-1, tgt_bits.unsqueeze(-1)).squeeze(-1)
                gate = torch.ones_like(p_pre)                                            # [L, d']
                is_s3 = si == cfg.keep_scales - 1
                if is_s3 and cfg.corr_s3_gate != 'none':
                    pg = p_pre if cfg.corr_s3_gate == 'bit' else p_pre.mean(1, keepdim=True).expand_as(p_pre)
                    span = max(cfg.corr_s3_gate_hi - cfg.corr_s3_gate_lo, 1e-6)
                    gate = ((pg - cfg.corr_s3_gate_lo) / span).clamp(0, 1)
                bias = lam_c * (c_w.view(L, 1) * gate).unsqueeze(-1) * F.one_hot(tgt_bits, 2).float()
                logits = (logits.view(L, -1, 2) + bias).view(1, L, -1)
                same = (c_idx == torch.arange(L, device=c_idx.device)) & act
                log_corr.append(dict(scale=si, lam=float(lam_c), n_active=int(act.sum()),
                                     mean_w=float(c_w[act].mean()) if act.any() else 0.0,
                                     same_pos=float(same.sum()) / max(int(act.sum()), 1),
                                     p_src_pre=float(p_pre[act].mean()) if act.any() else float('nan')))
                if act.any():
                    pa, ga = p_pre[act], gate[act]
                    q = torch.quantile(pa.flatten(), torch.tensor([0.1, 0.25, 0.5], device=pa.device)).tolist()
                    qt = torch.quantile(pa.mean(1), torch.tensor([0.1, 0.5, 0.9], device=pa.device)).tolist()
                    log_corr[-1].update(gate=float(ga.mean()), gate_zero=float((ga == 0).float().mean()),
                                        pre_q10_25_50=q, tok_pre_q10_50_90=qt)
                corr_pending = (act, tgt_bits)

            # ---- sample bits once
            idx = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits.reshape(1, -1, 2), rng=rng, top_k=cfg.top_k, top_p=cfg.top_p, num_samples=1)[:, :, 0]
            idx = idx.reshape(1, pn[1], pn[2], -1)                                      # [1, h, w, d']
            if corr_pending is not None and corr_pending[0].any():
                # fraction of sampled bits on biased tokens that equal the matched source bit
                act, tgt_bits = corr_pending
                log_corr[-1]['agree'] = float((idx.reshape(L, -1)[act].long() == tgt_bits[act]).float().mean())
            if match_pending is not None and match_pending[2].any():
                q_idx, tb, act_m = match_pending
                log_match[-1]['agree'] = float((idx.reshape(L, -1)[q_idx][act_m].long() == tb[act_m]).float().mean())
            reassembly_gate = None
            scale3_source_mode = False
            if cfg.aredit_reassembly and aredit_bit_mask is not None:
                if masks.obj is not None and si >= cfg.apply_start:
                    # scales 4-6: target masks T are refined from CA maps; target sampled bits may be
                    # pose-free, then AREdit reassembly keeps source bits inside T where drop <= tau
                    reassembly_gate = masks.obj
                elif (cfg.loose_free_last_keep and si == cfg.keep_scales - 1
                      and cfg.loose_region != 'none' and masks.region is not None):
                    # scale 3 (4x4): source-dominant selective reuse inside the loose canvas
                    reassembly_gate = masks.region
                    scale3_source_mode = cfg.scale3_keep_source
            if reassembly_gate is not None:
                gate_tok = MaskPyramid.frac(reassembly_gate, pn[1], pn[2]).flatten() > cfg.q_fg_thresh
                src_tok = b_tok.view(1, pn[1], pn[2], -1).to(idx.dtype)
                if scale3_source_mode:
                    # Keep source bits by default inside the loose canvas; allow target bits only for
                    # strong opposite preferences (target assigns the source bit <= flip_max_prob) on at
                    # most scale3_change_budget of gate tokens (minor pose modification, identity kept).
                    strong = (aredit_drop > cfg.aredit_bit_thresh) & (aredit_p_tgt <= cfg.scale3_flip_max_prob)
                    tok_strong = strong.float().mean(-1)
                    n_gate = int(gate_tok.sum().item())
                    selected = torch.zeros_like(gate_tok)
                    if cfg.scale3_change_budget > 0 and n_gate > 0:
                        k = min(n_gate, max(1, int(np.ceil(cfg.scale3_change_budget * n_gate))))
                        scores = torch.where(gate_tok, tok_strong, torch.full_like(tok_strong, -1.0))
                        vals, inds = torch.topk(scores, k)
                        selected[inds[vals > 0]] = True
                    flip = strong & selected.unsqueeze(-1) & gate_tok.unsqueeze(-1)
                    keep_source = gate_tok.unsqueeze(-1) & (~flip)
                else:
                    # scales 4-6 standard AREdit reassembly: keep source bit if drop <= tau, gated to T
                    keep_source = (~aredit_bit_mask) & gate_tok.unsqueeze(-1)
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
                    # residual inside the loose canvas while source stays outside it.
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
            if si != n - 1:
                last_stage = _next_stage(model, summed_e, summed_s, vae_scale_schedule[si + 1], up_mode, n_rows)
    finally:
        for b in model.unregistered_blocks:
            b.sa.kv_caching(False)

    def _decode(summed):
        img = vae.decode(summed.squeeze(-3))                          # [1, 3, H, W] in [-1, 1], RGB
        img = (img + 1) / 2
        return img[0].permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()

    return dict(edited=_decode(summed_e), recon=_decode(summed_s),
                mask=_to_np(masks.base), mask0=_to_np(masks.base0),
                obj=None if masks.obj is None else _to_np(masks.obj),        # new-object (target) map, refine only
                blend=log_blend, refine=log_refine,
                corr=log_corr, match=log_match)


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
