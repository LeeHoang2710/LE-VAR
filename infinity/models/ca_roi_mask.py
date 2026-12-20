"""ROI-restricted cross-attention-difference mask helpers for PIE-Bench.

The experiment only cares about the attention difference *inside* the given
PIE-Bench edit mask.  All normalization, quantile thresholding and heatmap
rendering in this module therefore use only pixels inside that mask; output is
guaranteed to be a subset of the given mask.
"""
import re

import numpy as np
from PIL import Image


def strip_edit_brackets(text):
    """Remove PIE-Bench [...] edit markers and normalize whitespace."""
    s = str(text or "").replace("[", "").replace("]", "")
    return re.sub(r"\s+", " ", s).strip()


def resize_map_2d(arr, size_hw):
    """Bilinear resize of a 2D float map to (height, width)."""
    arr = np.asarray(arr, dtype=np.float32)
    h, w = int(size_hw[0]), int(size_hw[1])
    if arr.ndim != 2:
        raise ValueError(f"expected 2D map, got shape {arr.shape}")
    if arr.shape == (h, w):
        return arr.copy()
    im = Image.fromarray(arr, mode="F").resize((w, h), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32)


def resize_mask_to(mask, size_hw):
    """Nearest-neighbor resize of a boolean mask to (height, width)."""
    m = np.asarray(mask, dtype=np.float32)
    h, w = int(size_hw[0]), int(size_hw[1])
    if m.shape == (h, w):
        return m > 0.5
    im = Image.fromarray((m > 0.5).astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
    return np.asarray(im) > 127


def minmax_normalize_inside(arr, roi):
    """Min-max normalize ``arr`` using only pixels where ``roi`` is True.

    Returns (normalized_map, lo, hi).  Values outside the ROI are zero.
    If the ROI is empty or its range is degenerate the map is all zeros.
    """
    arr = np.asarray(arr, dtype=np.float32)
    roi = np.asarray(roi, dtype=bool)
    if arr.shape != roi.shape:
        raise ValueError(f"map shape {arr.shape} != roi shape {roi.shape}")
    out = np.zeros_like(arr, dtype=np.float32)
    if not roi.any():
        return out, 0.0, 0.0
    vals = arr[roi]
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo <= 1e-8:
        return out, lo, hi
    out[roi] = (vals - lo) / (hi - lo)
    return out, lo, hi


def fuse_signal_and_scales(fine_components, coarse_components, roi,
                           signal="ca", fuse_weight=0.5,
                           coarse_weight=0.6, multiscale=True):
    """Build one continuous difference map at pixel resolution inside ``roi``.

    ``fine_components`` / ``coarse_components`` are lists (or mappings) of
    per-scale maps already resized to the pixel grid.  Each entry is a dict:
        {'ca': raw_ca_diff, 'drop': raw_drop_diff}
    Maps are normalized **inside the ROI**, optionally fused (CA + drop), then
    optionally combined across coarse scales.  The returned map is normalized
    inside the ROI to [0, 1] (zeros outside); it is ready for thresholding and
    heatmap rendering.
    """
    roi = np.asarray(roi, dtype=bool)
    fw = float(np.clip(fuse_weight, 0.0, 1.0))
    cw = float(np.clip(coarse_weight, 0.0, 1.0))
    signal = str(signal).lower()
    if signal not in ("ca", "drop", "fused"):
        raise ValueError("signal must be 'ca', 'drop' or 'fused'")

    def _one(components):
        ca, _, _ = minmax_normalize_inside(components["ca"], roi)
        if signal == "ca":
            return ca
        dr, _, _ = minmax_normalize_inside(components["drop"], roi)
        if signal == "drop":
            return dr
        fused = fw * ca + (1.0 - fw) * dr
        fused_n, _, _ = minmax_normalize_inside(fused, roi)
        return fused_n

    fine = _one(fine_components)
    coarse_mean = None
    if multiscale and coarse_components:
        coarse_list = [_one(c) for c in coarse_components]
        coarse_mean = np.mean(np.stack(coarse_list, axis=0), axis=0)
        mixed = cw * coarse_mean + (1.0 - cw) * fine
    else:
        mixed = fine
    norm, _, _ = minmax_normalize_inside(mixed, roi)
    # if mixed is spatially constant inside the ROI, keep a zero map
    return norm, fine, coarse_mean


def threshold_inside_roi(score_map, roi, quantile=0.90):
    """Threshold top (1 - quantile) fraction of pixels inside ``roi``.

    Quantile is computed only on pixels inside ``roi``.  The returned mask is
    always a subset of ``roi``.  A flat score map yields an empty mask.
    """
    score_map = np.asarray(score_map, dtype=np.float32)
    roi = np.asarray(roi, dtype=bool)
    if score_map.shape != roi.shape:
        raise ValueError(f"map shape {score_map.shape} != roi shape {roi.shape}")
    out = np.zeros_like(roi, dtype=bool)
    if not roi.any():
        return out
    vals = score_map[roi]
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo <= 1e-8:
        return out
    q = float(np.clip(quantile, 0.0, 1.0))
    thr = float(np.quantile(vals, q))
    sel = roi & (score_map > thr)
    if not sel.any():
        sel = roi & (score_map >= float(vals.max()))
    return sel


# Inferno-like colormap (low = dark purple, high = bright yellow)
_LUT_STOPS = np.array([
    [0.00, 0, 0, 4],
    [0.13, 31, 12, 72],
    [0.25, 85, 15, 109],
    [0.38, 136, 34, 106],
    [0.50, 186, 54, 85],
    [0.63, 227, 89, 51],
    [0.75, 249, 140, 10],
    [0.88, 249, 201, 50],
    [1.00, 252, 255, 164],
], dtype=np.float32)


def _colormap_lut():
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.stack(
        [np.interp(xs, _LUT_STOPS[:, 0], _LUT_STOPS[:, c]) for c in (1, 2, 3)],
        axis=-1,
    )
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


_LUT = _colormap_lut()


def colorize_diff_inside_roi(norm_map, roi):
    """Render normalized difference map as RGB; pixels outside ROI are black."""
    norm_map = np.asarray(norm_map, dtype=np.float32)
    roi = np.asarray(roi, dtype=bool)
    if norm_map.shape != roi.shape:
        raise ValueError(f"map shape {norm_map.shape} != roi shape {roi.shape}")
    rgb = np.zeros((*norm_map.shape, 3), dtype=np.uint8)
    if roi.any():
        idx = np.clip(np.round(norm_map[roi] * 255.0), 0, 255).astype(np.int32)
        rgb[roi] = _LUT[idx]
    return rgb


def _dilate_bool(mask, radius=1):
    m = np.asarray(mask, dtype=bool)
    for _ in range(max(0, int(radius))):
        p = np.pad(m, 1, mode="edge")
        m = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return m


def _mask_boundary(mask):
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.zeros_like(m)
    p = np.pad(m, 1, mode="edge")
    interior = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & (~interior)


def overlay_mask_on_source(src_rgb, mask_pix,
                           color=(255, 55, 55), alpha=0.42,
                           outline=(255, 235, 0)):
    """Source image with red mask fill + yellow contour (only where mask is True)."""
    src = np.asarray(src_rgb, dtype=np.float32)
    m = np.asarray(mask_pix, dtype=bool)
    if m.shape != src.shape[:2]:
        m = resize_mask_to(m, src.shape[:2])
    out = src.copy()
    if m.any():
        out[m] = out[m] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
        edge = _dilate_bool(_mask_boundary(m), 1) & m
        out[edge] = np.array(outline, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def decode_rle_mask(encoded_mask, h=512, w=512):
    """Decode PIE-Bench RLE mask (pairs of start index, run length)."""
    if isinstance(encoded_mask, str):
        vals = [int(x) for x in encoded_mask.split()]
    else:
        vals = [int(x) for x in (encoded_mask or [])]
    total = h * w
    arr = np.zeros(total, dtype=bool)
    for i in range(0, len(vals) - 1, 2):
        start, length = vals[i], vals[i + 1]
        if start >= total:
            continue
        end = min(total, start + length)
        if end > start:
            arr[start:end] = True
    return arr.reshape(h, w)
