"""
edit4 guide: correct the object's bits at the coarse scales towards a guide image (docs/EDIT4_MATCH.md, "Guide").
No extra network and no training.

The guide is an image whose latent F_guide (sum of its residuals over all scales) shows the source object where the new
object should be. At a guided scale k, with E the running sum of the edit before that scale and V the guided region:

    b_guide  = [ down_k( V * (F_guide - E) ) > 0 ]              the bits that pull the edit towards the guide inside V
    residual = V * ( w_k * code(b_guide) + (1 - w_k) * sampled ) + (1 - V) * (what the edit uses without a guide)

The bits are recomputed against E, as Infinity's quantiser does at every scale. The guide image's own bits would be
wrong here: they assume the guide's earlier scales, but the edit's earlier scales are different.

Guide images:
    source   the source image itself, V = where the source object and the new object overlap
    box      the source object moved from its old box to the new object's box, on the restored background
"""
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from infinity.models.cpam_editor import dilate_mask


@dataclass
class Guide:
    latent: torch.Tensor                # [1, d, 1, H, W] latent of the guide image on the finest VAE grid
    region: torch.Tensor                # [H, W] in 0..1: V on the same grid
    weights: Dict[int, float]           # 0-based scale -> w_k
    veto: Optional[float] = None        # the model may refuse a guide bit whose log-odds under the target prompt
                                        # (before CFG and temperature) are below -veto: its own bit stays. None = never
    trust: Optional[torch.Tensor] = None  # [H, W] in 0..1: no veto where it is above 0.5


def scale_weights(bands: Sequence[Tuple[int, int]], weights: Sequence[float]) -> Dict[int, float]:
    """0-based inclusive bands + one weight for all scales, or one per scale -> {scale: weight}."""
    scales = [s for lo, hi in bands for s in range(lo, hi + 1)]
    weights = list(weights) * len(scales) if len(weights) == 1 else list(weights)
    if len(weights) != len(scales):
        raise ValueError(f'{len(scales)} guided scales but {len(weights)} weights')
    if not all(0 <= w <= 1 for w in weights):
        raise ValueError('guide weights must be in 0..1')
    return dict(zip(scales, weights))


# ---------------------------------------------------------------------------------------------- guide image

def warp_box(x: torch.Tensor, src_box, dst_box, padding: str = 'border') -> torch.Tensor:
    """[1, c, H, W] moved so that the content of src_box fills dst_box (y0, x0, y1, x1 in image fractions)."""
    H, W = x.shape[-2:]
    (a0, a1, a2, a3), (b0, b1, b2, b3) = src_box, dst_box
    y = (torch.arange(H, device=x.device, dtype=torch.float32) + 0.5) / H
    u = (torch.arange(W, device=x.device, dtype=torch.float32) + 0.5) / W
    y = (y - b0) / max(b2 - b0, 1e-6) * (a2 - a0) + a0
    u = (u - b1) / max(b3 - b1, 1e-6) * (a3 - a1) + a1
    grid = torch.stack((u[None].expand(H, W), y[:, None].expand(H, W)), -1)[None] * 2 - 1
    return F.grid_sample(x.float(), grid, mode='bilinear', padding_mode=padding, align_corners=False)


def paste(image: torch.Tensor, background: torch.Tensor, obj: torch.Tensor) -> torch.Tensor:
    """image where obj ([H, W] in 0..1), background elsewhere."""
    return obj * image.float() + (1 - obj) * background.float()


def guide_region(obj: torch.Tensor, new_obj: torch.Tensor, size: Tuple[int, int], pad: float) -> torch.Tensor:
    """V [h, w] in 0..1: the guide's object near the new object. pad (kernel / sqrt(area), as dilate_mask) leaves room
    for parts that the new object lacks, such as upright ears, without letting the old outline back in."""
    keep = (dilate_mask(new_obj, pad) > 0).float()
    return F.interpolate((obj.float() * keep)[None, None], size=size, mode='area')[0, 0]


# ---------------------------------------------------------------------------------------------- guided scale

def guide_bits(guide: Guide, edit: torch.Tensor, size: Tuple[int, int, int]) -> torch.Tensor:
    """b_guide [1, 1, h, w, d] (0/1, long) at a scale of size (1, h, w); edit = running sum [1, d, 1, H, W]."""
    diff = guide.latent.float() - edit.float()
    v = guide.region.float()[None, None, None]
    down = lambda t: F.interpolate(t, size=tuple(size), mode='area')
    # cells outside V have weight 0, but upsampling spreads their code into V: give them the plain difference
    d = torch.where(down(v) > 0, down(v * diff), down(diff))
    return (d > 0).long().permute(0, 2, 3, 4, 1)


def veto_bits(bits_g: torch.Tensor, bits_e: torch.Tensor, z: torch.Tensor, veto: float,
              trust: Optional[torch.Tensor] = None) -> torch.Tensor:
    """bits_g / bits_e: guide's / sampled bits [1, 1, h, w, d]; z: log-odds of bit = 1, same shape."""
    support = torch.where(bits_g > 0, z, -z)
    refuse = support < -veto
    if trust is not None:
        t = F.interpolate(trust.float()[None, None], size=tuple(bits_g.shape[2:4]), mode='area')[0, 0]
        refuse = refuse & (t <= 0.5)[None, None, :, :, None]
    return torch.where(refuse, bits_e, bits_g)


def mix_guide(base: torch.Tensor, sampled: torch.Tensor, guided: torch.Tensor, guide: Guide, si: int) -> torch.Tensor:
    """Residual of scale si. base: used outside V; sampled / guided: residuals of the prompt / of b_guide.
    All [1, d, 1, H, W] on the finest grid."""
    v, w = guide.region.to(base.dtype)[None, None, None], guide.weights[si]
    return v * (w * guided + (1 - w) * sampled) + (1 - v) * base


def bit_disagreement(bits_a: torch.Tensor, bits_b: torch.Tensor, guide: Guide) -> float:
    """Share of the bits [1, 1, h, w, d] that differ, cells weighted by their coverage of V (NaN when V is empty)."""
    cover = F.interpolate(guide.region.float()[None, None], size=tuple(bits_a.shape[2:4]), mode='area')[0, 0]
    diff = (bits_a.long() != bits_b.long()).float().mean(-1)[0, 0]
    return float((diff * cover).sum() / cover.sum()) if float(cover.sum()) > 0 else float('nan')
