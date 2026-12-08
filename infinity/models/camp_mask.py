"""Cross-Attention Mask Posterior (CAMP).

CAMP treats the user edit mask as a spatial prior and the target prompt's
cross-attention as evidence. At each VAR scale the target mask is the Bernoulli
posterior

    M_t = sigmoid(logit(prior) + lambda_s * evidence)

where

* ``prior`` is the area coverage of the user edit mask in each scale cell
  (a fraction in [0, 1], not a max-pooled binary decision);
* ``evidence`` is target-prompt cross-attention from a probe on the source
  prefix, normalised inside a fixed edit canvas;
* ``lambda_s`` is a scale-dependent weight: 0 before the probe, then ramping to
  ``base_lambda`` at ``probe_scale + 1`` and constant thereafter.

The formulation is intentionally small: one attention map, one prior, one
log-odds addition. The user mask anchors the silhouette; attention can move and
sharpen it without a grow-only union. The probe depends only on the source
prefix, the canvas, and the target prompt, so it uses no edited bits and no
future scales.

All functions operate on CPU or CUDA tensors and have no model dependency, so
they can be unit-tested without loading Infinity.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-6


def _as_map(tensor: torch.Tensor, name: str, ndim: int) -> torch.Tensor:
    if tensor.ndim != ndim:
        raise ValueError(f'{name} must have {ndim} dimensions, got {tensor.shape}')
    if not torch.is_floating_point(tensor):
        tensor = tensor.float()
    return tensor


def area_coverage(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Fraction of each ``height x width`` cell covered by a [B, 1, H, W] mask.

    This is the CAMP prior. Unlike ``adaptive_max_pool2d``, a cell touched by a
    tiny mask is *not* marked fully editable: a 5% object contributes 0.05 to
    the cell, not 1.0.

    Returns a flattened [B, height * width] tensor in [0, 1].
    """
    mask = _as_map(mask, 'mask', 4)
    if mask.shape[1] != 1:
        raise ValueError(f'mask must have one channel, got {mask.shape}')
    if height <= 0 or width <= 0:
        raise ValueError('height and width must be positive')
    batch = mask.shape[0]
    if height * width == 1:
        return mask.mean(dim=(2, 3)).reshape(batch, 1)
    return F.adaptive_avg_pool2d(mask, (height, width)).reshape(batch, -1)


def area_mask(mask: torch.Tensor, height: int, width: int,
              threshold: float = 0.5) -> torch.Tensor:
    """Binary cell mask from area coverage. See :func:`area_coverage`."""
    return (area_coverage(mask, height, width) > threshold).float()


def normalize_evidence(evidence: torch.Tensor, canvas: torch.Tensor) -> torch.Tensor:
    """Zero evidence outside the canvas and scale it to [0, 1] inside.

    ``evidence`` and ``canvas`` are flattened per-scale tensors [B, L] (or
    [B, 1, h, w], which is flattened). The canvas is a hard allowed region: any
    evidence outside it is discarded.
    """
    if evidence.ndim == 4:
        evidence = evidence.reshape(evidence.shape[0], -1)
    if canvas.ndim == 4:
        canvas = canvas.reshape(canvas.shape[0], -1)
    evidence = _as_map(evidence, 'evidence', 2).clamp_min(0)
    canvas = _as_map(canvas, 'canvas', 2)
    if evidence.shape != canvas.shape:
        raise ValueError(f'evidence {evidence.shape} and canvas {canvas.shape} must match')
    inside = (canvas > 0.5).to(evidence.dtype)
    evidence = evidence * inside
    peak = evidence.amax(dim=1, keepdim=True)
    return torch.where(peak > EPS, evidence / peak.clamp_min(EPS), torch.zeros_like(evidence))


def aggregate_attention(history, height: int, width: int, canvas: torch.Tensor,
                        aggregation: str = 'mean') -> torch.Tensor:
    """Aggregate probe maps at the current grid.

    ``history`` is a list of [B, 1, h_i, w_i] probe attention maps. Each map is
    resized to ``(height, width)`` and normalised before aggregation, so a
    high-magnitude coarse map cannot dominate a fine one.
    """
    if aggregation not in ('mean', 'last'):
        raise ValueError("aggregation must be 'mean' or 'last'")
    if not history:
        return torch.zeros_like(canvas)
    # Normalise each past scale before aggregation so a high-magnitude coarse
    # map cannot dominate a fine map.
    maps = [
        normalize_evidence(
            F.interpolate(m.float(), size=(height, width), mode='bilinear',
                          align_corners=False),
            canvas,
        )
        for m in history
    ]
    if aggregation == 'last':
        return maps[-1]
    return torch.stack(maps, dim=0).mean(dim=0)


def camp_lambda_at(scale_index: int, num_scales: int, base_lambda: float,
                   start_scale: int, full_scale: int | None = None) -> float:
    """Scale-dependent evidence weight.

    Zero before ``start_scale``, a linear ramp to ``base_lambda`` at
    ``full_scale``, then constant. The default full scale is the finest scale;
    the editor passes ``camp_probe_scale + 1`` so evidence reaches full strength
    as soon as the probe map is available.
    """
    if base_lambda < 0:
        raise ValueError('base_lambda must be nonnegative')
    if num_scales <= 1 or scale_index < start_scale:
        return 0.0
    if full_scale is None:
        full_scale = num_scales - 1
    full_scale = min(full_scale, num_scales - 1)
    if full_scale <= start_scale or scale_index >= full_scale:
        return float(base_lambda)
    return float(base_lambda) * (scale_index - start_scale) / (full_scale - start_scale)


def camp_posterior(prior: torch.Tensor, evidence: torch.Tensor,
                   canvas: torch.Tensor, lam: float,
                   prior_floor: float = 0.0) -> torch.Tensor:
    """Bernoulli posterior for the target mask.

    ``posterior = sigmoid(logit(prior) + lam * evidence)``, restricted to the
    canvas. All inputs are flattened per-scale tensors [B, L].

    ``prior_floor`` is a weak prior inside the canvas but outside the user
    mask. Without it, ``logit(0)`` is so negative that attention cannot grow
    the mask into a new location. The user mask remains the strong prior; the
    floor expresses uncertainty only inside the allowed canvas.
    """
    if not 0 <= prior_floor < 0.5:
        raise ValueError('prior_floor must be in [0, 0.5)')
    prior = _as_map(prior, 'prior', 2)
    evidence = _as_map(evidence, 'evidence', 2)
    canvas = _as_map(canvas, 'canvas', 2)
    if prior.shape != evidence.shape or prior.shape != canvas.shape:
        raise ValueError('prior, evidence, and canvas must have the same shape')
    inside = (canvas > 0.5).to(prior.dtype)
    if prior_floor:
        prior = torch.maximum(prior, prior_floor * inside)
    prior = prior.clamp(EPS, 1 - EPS)
    logit = torch.log(prior) - torch.log1p(-prior)
    posterior = torch.sigmoid(logit + float(lam) * evidence)
    return posterior * inside
