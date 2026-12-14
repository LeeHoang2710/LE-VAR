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


def vision_object_match(source_features: np.ndarray, draft_features: np.ndarray,
                        source_coverage: np.ndarray, canvas_coverage: np.ndarray
                        ) -> tuple[np.ndarray, dict]:
    """Training-free source-object matching on a frozen VAE feature grid.

    This substitutes a prototype classifier for SAMControl's trained vision MLP.
    It compares source and draft *features*, not aligned pixel locations, so a
    moved object can still receive a high score.
    """
    src = np.asarray(source_features, dtype=np.float32)
    dst = np.asarray(draft_features, dtype=np.float32)
    coverage = np.asarray(source_coverage, dtype=np.float32)
    canvas = np.asarray(canvas_coverage, dtype=np.float32) > 0.5
    if (src.ndim != 3 or src.shape != dst.shape or src.shape[:2] != coverage.shape
            or canvas.shape != coverage.shape or not np.isfinite(src).all()
            or not np.isfinite(dst).all()):
        raise ValueError('Expected finite source/draft HWC features and matching masks')
    if not canvas.any() or coverage.sum() <= 0 or (1 - coverage).sum() <= 0:
        raise ValueError('Source object, background, and canvas must be nonempty')
    object_weight = np.clip(coverage, 0, 1)
    background_weight = 1 - object_weight
    center = src.mean(axis=(0, 1), keepdims=True)
    spread = np.maximum(src.std(axis=(0, 1), keepdims=True), 0.1)
    src = (src - center) / spread
    dst = (dst - center) / spread
    object_proto = (src * object_weight[..., None]).sum(axis=(0, 1)) / object_weight.sum()
    background_proto = (src * background_weight[..., None]).sum(axis=(0, 1)) / background_weight.sum()

    def cosine(features: np.ndarray, prototype: np.ndarray) -> np.ndarray:
        numerator = np.sum(features * prototype, axis=-1)
        denominator = np.linalg.norm(features, axis=-1) * np.linalg.norm(prototype)
        return numerator / np.maximum(denominator, 1e-6)

    def evidence(features: np.ndarray) -> np.ndarray:
        return cosine(features, object_proto) - cosine(features, background_proto)

    source_evidence = evidence(src)
    object_level = float((source_evidence * object_weight).sum() / object_weight.sum())
    background_level = float((source_evidence * background_weight).sum() / background_weight.sum())
    separation = object_level - background_level
    confident = bool(separation >= 0.05 and np.linalg.norm(object_proto) > 1e-5)
    if confident:
        midpoint = (object_level + background_level) / 2
        logits = np.clip(4 * (evidence(dst) - midpoint) / separation, -20, 20)
        vision = 1 / (1 + np.exp(-logits))
        vision[~canvas] = 0
    else:
        vision = np.zeros(coverage.shape, dtype=np.float32)
    return vision.astype(np.float32), {
        'separation': separation, 'object_level': object_level,
        'background_level': background_level, 'low_confidence': not confident,
    }


def fuse_soft_target_mask(token_score: np.ndarray, vision_score: np.ndarray,
                          canvas_coverage: np.ndarray, *, token_confident: bool,
                          vision_confident: bool, alpha: float = 0.5
                          ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fuse SAMControl-style soft evidence; binary mask is only a preview."""
    token = np.asarray(token_score, dtype=np.float32)
    vision = np.asarray(vision_score, dtype=np.float32)
    canvas = np.asarray(canvas_coverage, dtype=np.float32) > 0.5
    if (token.ndim != 2 or vision.shape != token.shape or canvas.shape != token.shape
            or not np.isfinite(token).all() or not np.isfinite(vision).all()
            or not 0 <= alpha <= 1):
        raise ValueError('Expected finite matching score grids and alpha in [0, 1]')
    if token_confident and vision_confident:
        effective_alpha = alpha
    elif token_confident:
        effective_alpha = 1.0
    elif vision_confident:
        effective_alpha = 0.0
    else:
        effective_alpha = None
    soft = (np.zeros_like(token) if effective_alpha is None else
            effective_alpha * token + (1 - effective_alpha) * vision)
    soft = np.clip(soft, 0, 1)
    soft[~canvas] = 0
    binary = (soft >= 0.5) & canvas if effective_alpha is not None else np.zeros_like(canvas)
    return soft.astype(np.float32), binary, {
        'effective_alpha': effective_alpha,
        'selected_cells': int(binary.sum()),
        'low_confidence': effective_alpha is None,
        'binary_preview_threshold': 0.5,
    }
