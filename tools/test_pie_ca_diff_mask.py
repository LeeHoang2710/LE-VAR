#!/usr/bin/env python3
"""CPU-only tests for ROI-restricted CA-diff mask helpers (no model weights needed)."""
import importlib.util
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_path = os.path.join(ROOT, 'infinity', 'models', 'ca_roi_mask.py')
_spec = importlib.util.spec_from_file_location('ca_roi_mask', _path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
(colorize_diff_inside_roi, decode_rle_mask, fuse_signal_and_scales,
 minmax_normalize_inside, overlay_mask_on_source, resize_map_2d,
 resize_mask_to, strip_edit_brackets, threshold_inside_roi) = (
    _mod.colorize_diff_inside_roi, _mod.decode_rle_mask, _mod.fuse_signal_and_scales,
    _mod.minmax_normalize_inside, _mod.overlay_mask_on_source, _mod.resize_map_2d,
    _mod.resize_mask_to, _mod.strip_edit_brackets, _mod.threshold_inside_roi)


def main():
    assert strip_edit_brackets("a cartoon dog [with tail down] [jumping] on  the ground") == \
        "a cartoon dog with tail down jumping on the ground"

    # synthetic 512x512 map with a big outlier/difference OUTSIDE the given mask
    h = w = 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    roi = np.zeros((h, w), dtype=bool)
    roi[256:356, 256:356] = True                     # 100x100 given mask
    arr = np.zeros((h, w), dtype=np.float32)
    arr[roi] = (xx[roi] - 256.0)                      # linear inside mask
    arr[~roi] = 1e6                                   # huge outside; must be ignored

    norm, lo, hi = minmax_normalize_inside(arr, roi)
    assert lo == 0.0 and abs(hi - 99.0) < 1e-5
    assert norm[~roi].max() == 0.0
    assert np.isclose(norm[roi].min(), 0.0) and np.isclose(norm[roi].max(), 1.0)

    out = threshold_inside_roi(norm, roi, quantile=0.90)
    assert out.dtype == bool
    assert out.shape == roi.shape
    assert not np.any(out & ~roi), "output mask must be a subset of given mask"
    frac_sel = out.sum() / roi.sum()
    assert 0.08 <= frac_sel <= 0.11, frac_sel

    # flat map -> empty mask (not whole mask)
    flat = np.ones((h, w), dtype=np.float32)
    assert not threshold_inside_roi(flat, roi, 0.90).any()

    # resizing map / mask
    small = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    up = resize_map_2d(small, (512, 512))
    assert up.shape == (512, 512)
    m64 = resize_mask_to(roi, (64, 64))
    assert m64.shape == (64, 64) and m64.any()

    # signal + multiscale fusion, all inside ROI only
    fine = {"ca": arr.copy(), "drop": arr[::-1, :].copy()}
    coarse1 = {"ca": np.flipud(arr).copy(), "drop": np.fliplr(arr).copy()}
    coarse2 = {"ca": arr.T.copy(), "drop": arr.T.copy()}
    for sig in ("ca", "drop", "fused"):
        s, f, c = fuse_signal_and_scales(
            fine, [coarse1, coarse2], roi, signal=sig, fuse_weight=0.5,
            coarse_weight=0.6, multiscale=True)
        assert s.shape == (h, w) and s[~roi].max() == 0.0
        assert np.isclose(s[roi].min(), 0.0) and np.isclose(s[roi].max(), 1.0)
        assert f.shape == (h, w) and c.shape == (h, w)

    # heatmap: black outside ROI; non-black inside
    rgb = colorize_diff_inside_roi(norm, roi)
    assert rgb.shape == (h, w, 3)
    assert rgb[~roi].max() == 0
    assert rgb[roi].max() > 0

    # overlay: outside mask unchanged
    src = np.full((h, w, 3), 120, dtype=np.uint8)
    ov = overlay_mask_on_source(src, out)
    untouched = ~np.pad(out, 1, mode='edge')[1:-1, 1:-1]  # not needed; just check far outside
    far = ~roi
    assert np.array_equal(ov[far], src[far])
    assert not np.array_equal(ov[out], src[out])

    # RLE decoder smoke test (full mask)
    full = decode_rle_mask([0, 512 * 512])
    assert full.shape == (512, 512) and full.all()
    print("pie ca-diff mask helper tests passed")


if __name__ == "__main__":
    main()
