"""CPU-only mask proposal for an Infinity target-draft scout."""

from __future__ import annotations

import numpy as np


def square_dilate(mask: np.ndarray, fraction: float) -> np.ndarray:
    """Dilate a binary source mask using the editor's equivalent-width radius.

    A summed-area table avoids a very large max-pool kernel on 1024 px images.
    """
    mask = np.asarray(mask) > 0
    if mask.ndim != 2 or not mask.any() or fraction < 0:
        raise ValueError('Expected a nonempty 2D mask and nonnegative fraction')
    if fraction == 0:
        return mask
    radius = max(1, round(np.sqrt(mask.sum()) * fraction))
    padded = np.pad(mask.astype(np.int64), radius)
    summed = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    side = 2 * radius + 1
    windows = (summed[side:, side:] - summed[:-side, side:]
               - summed[side:, :-side] + summed[:-side, :-side])
    return windows > 0


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=64, range=(0.0, 1.0))
    prob = hist.astype(np.float64) / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    mass = np.cumsum(prob)
    mean = np.cumsum(prob * centers)
    total = mean[-1]
    between = (total * mass - mean) ** 2 / np.maximum(mass * (1 - mass), 1e-12)
    between[(mass <= 0) | (mass >= 1)] = -1
    return float(centers[int(np.argmax(between))])


def propose_target_mask(attention: np.ndarray, source_coverage: np.ndarray,
                        canvas_coverage: np.ndarray, *, min_area_ratio: float = 0.5,
                        max_area_ratio: float = 2.5) -> tuple[np.ndarray, np.ndarray, dict]:
    """Threshold draft object attention with a broad source-area sanity bound.

    The source mask is used only to estimate plausible object area. No source
    pixels are unioned into the target mask, so a moved object can vacate them.
    An almost-flat attention map returns an empty mask and a low-confidence flag.
    """
    attention = np.asarray(attention, dtype=np.float32)
    source_coverage = np.asarray(source_coverage, dtype=np.float32)
    canvas_coverage = np.asarray(canvas_coverage, dtype=np.float32)
    if attention.ndim != 2 or source_coverage.shape != attention.shape or canvas_coverage.shape != attention.shape:
        raise ValueError('Attention, source coverage, and canvas coverage must share a 2D grid')
    if not np.isfinite(attention).all() or not np.isfinite(source_coverage).all():
        raise ValueError('Attention and source coverage must be finite')
    if not 0 < min_area_ratio <= max_area_ratio:
        raise ValueError('Expected 0 < min_area_ratio <= max_area_ratio')
    canvas = canvas_coverage > 0.5
    if not canvas.any() or source_coverage.sum() <= 0:
        raise ValueError('Source object and scout canvas must be nonempty')
    nonnegative_attention = np.maximum(attention, 0)
    canvas_mass_fraction = float(nonnegative_attention[canvas].sum() /
                                 max(float(nonnegative_attention.sum()), 1e-12))

    padded = np.pad(nonnegative_attention, 1, mode='edge')
    smoothed = sum(padded[dy:dy + attention.shape[0], dx:dx + attention.shape[1]]
                   for dy in range(3) for dx in range(3)) / 9.0
    lo, hi = np.quantile(smoothed[canvas], [0.05, 0.95])
    contrast = float((hi - lo) / max(float(hi), 1e-8))
    score = np.clip((smoothed - lo) / max(hi - lo, 1e-8), 0, 1)
    score[~canvas] = 0
    result = np.zeros_like(canvas)
    details = {'contrast': contrast, 'source_cells': float(source_coverage.sum()),
               'canvas_cells': int(canvas.sum()), 'selected_cells': 0,
               'canvas_attention_mass_fraction': canvas_mass_fraction,
               'threshold': None, 'low_confidence': True}
    if hi <= 1e-8 or contrast < 0.08:
        return score.astype(np.float32), result, details

    values = score[canvas]
    threshold = _otsu(values)
    proposed_count = int((values > threshold).sum())
    source_area = float(source_coverage.sum())
    minimum = max(1, min(int(canvas.sum()), round(source_area * min_area_ratio)))
    maximum = max(minimum, min(int(canvas.sum()), round(source_area * max_area_ratio)))
    count = int(np.clip(proposed_count, minimum, maximum))
    positions = np.flatnonzero(canvas)
    selected = positions[np.argsort(-values, kind='stable')[:count]]
    result.flat[selected] = True
    details.update(selected_cells=count, threshold=threshold, low_confidence=False,
                   proposed_cells_before_bounds=proposed_count,
                   selected_to_source_area=count / source_area)
    return score.astype(np.float32), result, details
