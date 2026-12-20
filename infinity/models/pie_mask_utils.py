"""MLN-style mask post-processing and PIE-Bench ROI helpers."""
import re

import numpy as np
from PIL import Image


# Fixed function words excluded from per-word attention comparison, in the spirit
# of MLN's STOPWORDS set. Applied to T5 token pieces after stripping SentencePiece
# markers and punctuation.
DEFAULT_STOPWORDS = {
    '', 'a', 'an', 'the', 'of', 'with', 'on', 'in', 'at', 'to', 'from', 'and',
    'or', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'this', 'that',
    'these', 'those', 'its', 'their', 'his', 'her', 'by', 'for', 'as', 'into',
    'onto', 'over', 'under', 'near', 'next', 'very', 'while', 'when', 'then',
    'than', 'that', 'photo', 'picture', 'image', 'photograph',
}
SPECIAL_TOKEN_TEXT = {
    '<pad>', '</s>', '<unk>', '<s>', '<mask>', '<extra_id_0>', '<extra_id_1>',
    '▁<', '▁</', '▁<pad>', '▁</s>',
}


def strip_edit_brackets(text):
    """Remove PIE-Bench [...] edit markers and normalize whitespace."""
    s = str(text or '').replace('[', '').replace(']', '')
    return re.sub(r'\s+', ' ', s).strip()


def normalize_token_piece(piece):
    """Normalize a tokenizer token (T5/SentencePiece or CLIP-style) for stopword checks."""
    s = str(piece or '').strip()
    if s in SPECIAL_TOKEN_TEXT:
        return ''
    if s.endswith('</w>'):
        s = s[:-4]
    s = s.replace('▁', ' ').strip().lower()
    if not re.search(r'[a-z0-9]', s):
        return ''
    s = re.sub(r'^[^a-z0-9]+|[^a-z0-9]+$', '', s)
    return s


def select_prompt_word_positions(token_texts, token_ids=None, special_ids=None,
                                 stopwords=None):
    """Return indices of content-word tokens used for MLN per-word comparison."""
    stop = DEFAULT_STOPWORDS if stopwords is None else set(stopwords)
    special = set(int(x) for x in (special_ids or []))
    positions = []
    for i, text in enumerate(token_texts or []):
        if token_ids is not None and i < len(token_ids):
            if int(token_ids[i]) in special:
                continue
        norm = normalize_token_piece(text)
        if not norm or norm in stop:
            continue
        positions.append(i)
    return positions


def build_mln_diff_map(attn_src, attn_tgt,
                       src_token_ids, src_token_texts,
                       tgt_token_ids, tgt_token_texts,
                       special_ids=None, stopwords=None,
                       grid_hw=None):
    """MLN-style source-target cross-attention difference map on the final grid.

    Matches the official MLN edit_mask math:
      - per-prompt-token attention maps (raw cross-attention averaged over
        selected transformer blocks and heads);
      - keep content words only (special tokens / stopwords removed);
      - zero-pad the shorter prompt's word maps to the longer word count;
      - D = abs(pad(source_maps) - pad(target_maps));
      - D = (D / max(D)).mean(over words); D = D / max(D);
      - threshold later with the q-quantile.
    """
    attn_src = np.asarray(attn_src, dtype=np.float32)   # [L, N_src]
    attn_tgt = np.asarray(attn_tgt, dtype=np.float32)   # [L, N_tgt]
    if attn_src.ndim != 2 or attn_tgt.ndim != 2:
        raise ValueError('attn_src/attn_tgt must be [L, N_text] matrices')
    L = attn_src.shape[0]
    if attn_tgt.shape[0] != L:
        raise ValueError('source and target attention maps have different spatial sizes')
    if grid_hw is None:
        side = int(round(L ** 0.5))
        if side * side != L:
            raise ValueError(f'cannot infer square grid from L={L}; pass grid_hw')
        grid_hw = (side, side)
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    if gh * gw != L:
        raise ValueError(f'grid_hw={grid_hw} does not match L={L}')

    pos_s = select_prompt_word_positions(src_token_texts, src_token_ids,
                                         special_ids, stopwords)
    pos_t = select_prompt_word_positions(tgt_token_texts, tgt_token_ids,
                                         special_ids, stopwords)
    # fallback: if filtering removed everything, use all non-special tokens
    if not pos_s and src_token_texts:
        pos_s = [i for i in range(min(attn_src.shape[1], len(src_token_texts)))
                 if not (src_token_ids and i < len(src_token_ids)
                         and int(src_token_ids[i]) in set(int(x) for x in (special_ids or [])))]
    if not pos_t and tgt_token_texts:
        pos_t = [i for i in range(min(attn_tgt.shape[1], len(tgt_token_texts)))
                 if not (tgt_token_ids and i < len(tgt_token_ids)
                         and int(tgt_token_ids[i]) in set(int(x) for x in (special_ids or [])))]

    maps_s = attn_src[:, pos_s].T if pos_s else np.zeros((0, L), dtype=np.float32)
    maps_t = attn_tgt[:, pos_t].T if pos_t else np.zeros((0, L), dtype=np.float32)
    n = max(maps_s.shape[0], maps_t.shape[0])
    if n == 0:
        return np.zeros((gh, gw), dtype=np.float32), dict(
            src_word_positions=[], tgt_word_positions=[], n_words=0, max_diff=0.0)

    def _pad(a):
        if a.shape[0] == n:
            return a
        return np.concatenate([a, np.zeros((n - a.shape[0], a.shape[1]), dtype=np.float32)], axis=0)

    d = np.abs(_pad(maps_s) - _pad(maps_t))
    dmax = float(d.max())
    if dmax <= 1e-8:
        return np.zeros((gh, gw), dtype=np.float32), dict(
            src_word_positions=[int(x) for x in pos_s],
            tgt_word_positions=[int(x) for x in pos_t],
            n_words=int(n), max_diff=dmax)
    d = (d / dmax).mean(axis=0)
    dmax2 = float(d.max())
    if dmax2 <= 1e-8:
        d = np.zeros_like(d)
    else:
        d = d / dmax2
    return d.reshape(gh, gw).astype(np.float32), dict(
        src_word_positions=[int(x) for x in pos_s],
        tgt_word_positions=[int(x) for x in pos_t],
        n_words=int(n), max_diff=dmax,
    )


def resize_map_2d(arr, size_hw):
    """Bilinear resize of a 2D float map to (height, width)."""
    arr = np.asarray(arr, dtype=np.float32)
    h, w = int(size_hw[0]), int(size_hw[1])
    if arr.ndim != 2:
        raise ValueError(f'expected 2D map, got shape {arr.shape}')
    if arr.shape == (h, w):
        return arr.copy()
    im = Image.fromarray(arr, mode='F').resize((w, h), Image.BILINEAR)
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
    """Min-max normalize ``arr`` using only pixels where ``roi`` is True."""
    arr = np.asarray(arr, dtype=np.float32)
    roi = np.asarray(roi, dtype=bool)
    if arr.shape != roi.shape:
        raise ValueError(f'map shape {arr.shape} != roi shape {roi.shape}')
    out = np.zeros_like(arr, dtype=np.float32)
    if not roi.any():
        return out, 0.0, 0.0
    vals = arr[roi]
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo <= 1e-8:
        return out, lo, hi
    out[roi] = (vals - lo) / (hi - lo)
    return out, lo, hi


def threshold_inside_roi(score_map, roi, quantile=0.90):
    """Threshold the top (1 - quantile) fraction of pixels inside the given mask."""
    score_map = np.asarray(score_map, dtype=np.float32)
    roi = np.asarray(roi, dtype=bool)
    if score_map.shape != roi.shape:
        raise ValueError(f'map shape {score_map.shape} != roi shape {roi.shape}')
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
        raise ValueError(f'map shape {norm_map.shape} != roi shape {roi.shape}')
    rgb = np.zeros((*norm_map.shape, 3), dtype=np.uint8)
    if roi.any():
        idx = np.clip(np.round(norm_map[roi] * 255.0), 0, 255).astype(np.int32)
        rgb[roi] = _LUT[idx]
    return rgb


def _dilate_bool(mask, radius=1):
    m = np.asarray(mask, dtype=bool)
    for _ in range(max(0, int(radius))):
        p = np.pad(m, 1, mode='edge')
        m = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return m


def _mask_boundary(mask):
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.zeros_like(m)
    p = np.pad(m, 1, mode='edge')
    interior = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & (~interior)


def overlay_mask_on_source(src_rgb, mask_pix,
                           color=(255, 55, 55), alpha=0.42,
                           outline=(255, 235, 0)):
    """Source image with red mask fill + yellow contour (only inside mask)."""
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
