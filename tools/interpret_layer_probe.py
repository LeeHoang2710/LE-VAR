"""
Interpret a per-layer target-probe attention grid (32 layers x attention map at one scale).

Input:
1) Image grid like "LE-VAR target-probe attention | scale 13", rows x cols tiles (default 4 x 8 = 32):
       python tools/interpret_layer_probe.py --image probe_layers.png --rows 4 --cols 8 \
           --out_dir outputs/interpret/layer_probe
2) Array file .npy/.npz of shape [N, H, W] (or [N, 3, H, W] / [N, H, W, 3]):
       python tools/interpret_layer_probe.py --maps maps.npy --out_dir ...
3) Optional --mask of the object (target/source/CLIPSeg) for a supervised AUROC per layer.
   Without a mask, an unsupervised clarity score is computed (see below).

Unsupervised per-layer clarity score (0..1):
    otsu_sep * largest_component_fraction * blur_gate * spread_gate * solidity_factor
- otsu_sep: between-class variance / total variance; high when a clear bright object vs dark bg exists
- largest_component_fraction: largest connected bright component / all bright pixels; low for speckle noise
- blur_gate: suppresses very early diffuse/brightness-only layers (low spatial gradient)
- spread_gate: penalises images where foreground is too dominant (>40% bright)
- solidity_factor: area / bounding-box area; penalises rings/edge halos vs solid silhouettes
It is a heuristic for map interpretability (clean silhouette vs noise), not a semantic mask metric.

Outputs:
    layer_probe_metrics.json : per-layer metrics + detected good bands + config audit
    layer_probe_summary.md   : human-readable interpretation and project mapping
    layer_probe_profile.png  : per-layer score profile with good band / current bands marked

How it maps to edit1:
- Mask refinement CA cue (`REFINE_LAYER_START_FRAC`..`REFINE_LAYER_END_FRAC`, default blocks 8..23,
  all heads) should average reliable/clean probe layers only.
- Soft retain (`RETAIN_START_LAYER_FRAC`, default blocks 14..31) currently starts at block 14 and runs
  to the end; the probe tells which depth bands are clean vs noisy for object localization, but note:
  - figure may be at scale 13 while the mask CA cue is used at scales 4-6;
  - probe attention is cross-attention localization; retain is self-attention source-KV injection.
  Verify at the relevant scales before changing retain, and prefer clean bands over noisy bands.
"""
import argparse
import json
import os
import os.path as osp
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------------------------------------------------
# image / tile loading
# ---------------------------------------------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _to_gray(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr).astype(np.float32)
    if a.ndim == 3 and a.shape[0] == 3:          # CHW
        a = a.mean(0)
    elif a.ndim == 3:                             # HWC
        a = a.mean(-1)
    if a.max() > 1.5:
        a = a / 255.0
    return a.clip(0, 1)


def tiles_from_grid_image(path: str, rows: int, cols: int, tile: int = 128) -> List[np.ndarray]:
    gray = _to_gray(np.asarray(Image.open(path).convert('L')))
    # tile rows are dark/non-white bands; label bars are white
    row_runs = [r for r in _runs((gray < 0.94).mean(1) > 0.5) if r[1] - r[0] > 24]
    # drop tiny runs and keep the `rows` longest runs, sorted top-to-bottom
    row_runs = sorted(row_runs, key=lambda r: r[1] - r[0], reverse=True)[:rows]
    row_runs = sorted(row_runs)
    if len(row_runs) < rows:
        raise ValueError(f'found {len(row_runs)} tile rows in image, expected {rows}')
    # horizontal tile region: split full non-white extent into cols; fall back to full width
    sub = gray[row_runs[0][0]:row_runs[-1][1]]
    col_mask = (sub < 0.94).mean(0) > 0.5
    ccr = _runs(col_mask)
    if ccr:
        x0, x1 = max(ccr, key=lambda r: r[1] - r[0])
    else:
        x0, x1 = 0, gray.shape[1]
    tiles = []
    for y0, y1 in row_runs:
        cw = (x1 - x0) / cols
        for c in range(cols):
            xa = int(round(x0 + c * cw))
            xb = int(round(x0 + (c + 1) * cw))
            im = Image.fromarray((gray[y0:y1, xa:xb] * 255).astype(np.uint8))
            im = im.resize((tile, tile), Image.BILINEAR)
            tiles.append(np.asarray(im).astype(np.float32) / 255.0)
    return tiles


def tiles_from_array(path: str) -> List[np.ndarray]:
    if path.endswith('.npz'):
        z = np.load(path)
        key = 'maps' if 'maps' in z else (z.files[0] if len(z.files) == 1 else None)
        if key is None:
            key = next(k for k in z.files if 'map' in k.lower() or 'attn' in k.lower())
        arr = z[key]
    else:
        arr = np.load(path)
    if arr.ndim == 4:
        arr = arr[..., :3] if arr.shape[-1] == 3 else arr[:, :3]
    if arr.ndim == 2:
        arr = arr[None]
    return [_to_gray(a) for a in arr]


# ---------------------------------------------------------------------------------------------------------------------
# per-layer metrics
# ---------------------------------------------------------------------------------------------------------------------
def otsu(x: np.ndarray, bins: int = 64) -> Tuple[float, float]:
    """Return (threshold, separability = between-class variance / total variance)."""
    hist, edges = np.histogram(x, bins=bins, range=(0.0, 1.0))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    w0 = p.cumsum()
    mu = (p * centers).cumsum()
    w1 = 1.0 - w0
    mu_t = mu[-1]
    var = (mu_t * w0 - mu) ** 2 / np.maximum(w0 * w1, 1e-12)
    i = int(np.argmax(var))
    total = float((p * (centers - mu_t) ** 2).sum())
    sep = float(var[i] / max(total, 1e-12))
    return float(centers[i]), sep


def largest_component_fraction(mask: np.ndarray) -> float:
    h, w = mask.shape
    vis = np.zeros_like(mask, dtype=bool)
    best = 0
    total = int(mask.sum())
    if total == 0:
        return 0.0
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys, xs):
        if vis[y0, x0]:
            continue
        stack = [(int(y0), int(x0))]
        vis[y0, x0] = True
        cnt = 0
        while stack:
            y, x = stack.pop()
            cnt += 1
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                    vis[ny, nx] = True
                    stack.append((ny, nx))
        best = max(best, cnt)
    return float(best / max(total, 1))


def layer_metrics(tile: np.ndarray) -> Dict[str, float]:
    thr, sep = otsu(tile)
    mask = tile > thr
    frac = float(mask.mean())
    lcc = largest_component_fraction(mask)
    if bool(mask.any()):
        ys, xs = np.where(mask)
        bh = int(ys.max() - ys.min() + 1)
        bw = int(xs.max() - xs.min() + 1)
        solid = float(mask.sum() / max(bh * bw, 1))
    else:
        solid = 0.0
    grad = float(np.abs(np.diff(tile, axis=0)).mean() + np.abs(np.diff(tile, axis=1)).mean())
    blur_gate = float(np.clip((grad - 0.015) / 0.025, 0.0, 1.0))
    spread_gate = float(np.clip((0.55 - frac) / 0.15, 0.0, 1.0)) if frac > 0.40 else 1.0
    solid_factor = 0.4 + 0.6 * min(1.0, solid / 0.25)
    score = float(sep * lcc * blur_gate * spread_gate * solid_factor)
    return dict(otsu_thr=thr, otsu_sep=sep, bright_frac=frac, largest_comp_frac=lcc,
                solidity=solid, gradient=grad, blur_gate=blur_gate, spread_gate=spread_gate,
                clarity_score=score)


def auroc(scores: np.ndarray, mask: np.ndarray) -> float:
    y = mask.astype(bool).ravel()
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    s = scores.ravel().astype(np.float64)
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, s.size + 1, dtype=np.float64)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _bands(indices: List[int], min_len: int) -> List[List[int]]:
    if not indices:
        return []
    out, cur = [], [indices[0]]
    for i in indices[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            if len(cur) >= min_len:
                out.append(cur)
            cur = [i]
    if len(cur) >= min_len:
        out.append(cur)
    return out


def _range_audit(lo: int, hi_exclusive: int, scores: np.ndarray, good_set: set) -> Dict[str, object]:
    blocks = list(range(max(0, lo), min(len(scores), hi_exclusive)))
    good = [b for b in blocks if b in good_set]
    noisy = [b for b in blocks if b not in good_set]
    all_good = sorted(good_set)
    return dict(
        blocks=f'{blocks[0]}..{blocks[-1]}' if blocks else 'empty',
        mean_score=float(np.mean(scores[blocks])) if blocks else float('nan'),
        good_blocks_in_range=good,
        noisy_blocks_in_range=noisy,
        fraction_of_good_layers_included=float(len(good) / max(len(all_good), 1)),
        fraction_of_range_noisy=float(len(noisy) / max(len(blocks), 1)),
    )


# ---------------------------------------------------------------------------------------------------------------------
# plotting / reporting
# ---------------------------------------------------------------------------------------------------------------------
def plot_profile(scores: np.ndarray, good_set: set, bands: List[List[int]], audit: Dict[str, object],
                 out_path: str, title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(scores)
    colors = ['#0f766e' if i in good_set else '#cbd5e1' for i in range(n)]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(range(n), scores, color=colors, edgecolor='white', linewidth=0.4)
    for band in bands:
        ax.axvspan(band[0] - 0.5, band[-1] + 0.5, color='#99f6e4', alpha=0.25, zorder=0)
    ax.set_xticks(range(n))
    ax.set_xticklabels([f'{i:02d}' for i in range(n)], fontsize=7)
    ax.set_xlabel('layer / block')
    ax.set_ylabel('clarity score')
    ax.set_title(title, loc='left', fontsize=11)
    ax.grid(axis='y', color='#e5e7eb', lw=0.8)
    # mark current config bands
    for label, rng, col in (
        ('current mask CA blocks', (8, 23), '#c2410c'),
        ('current retain blocks', (14, 31), '#6d28d9'),
    ):
        lo, hi = rng
        if hi < n:
            ax.axvspan(lo - 0.5, hi + 0.5, fill=False, edgecolor=col, lw=1.2, ls='--', label=label)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=8, frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor='white')
    plt.close(fig)


def write_summary(out_dir: str, data: Dict[str, object]) -> None:
    rows = data['layers']
    good_set = set(data['good_layers'])
    bands = data['good_bands']
    audit = data['audit']
    lines = [
        '# Target-probe attention layer interpretation', '',
        f"Source: `{data['source']}` · {len(rows)} layers · "
        f"threshold good_score>={data['good_thresh']:.2f}, min_band={data['min_band']}", '',
        '## Per-layer clarity scores', '',
        '| layer | clarity | otsu_sep | largest_comp | bright_frac | solidity | gradient | AUROC(mask) |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        au = '' if r.get('auroc') is None else f"{r['auroc']:.3f}"
        lines.append(f"| {r['layer']:02d} | {r['clarity_score']:.3f} | {r['otsu_sep']:.3f} | "
                     f"{r['largest_comp_frac']:.3f} | {r['bright_frac']:.3f} | {r['solidity']:.3f} | "
                     f"{r['gradient']:.3f} | {au} |")
    lines += [
        '',
        '## Detected reliable layer bands', '',
        ('- High-score layers (>= threshold): `' +
         (', '.join(map(str, data.get('high_score_layers', data['good_layers']))) or 'none') + '`'),
        ('- Contiguous bands (length >= %d): ' % data['min_band']) +
        (', '.join(f"{b[0]}–{b[-1]}" for b in bands) if bands else 'none'),
        ('- Isolated high-score layers (not part of a band): `' +
         (', '.join(map(str, data.get('isolated_high_layers', []))) or 'none') + '`'),
        f"- Primary band: **{data['primary_band']}**",
        '',
        '## What this experiment says for edit1', '',
        '1. **Mask refinement cue `C`** (row E cross-attention to prompt content tokens) should use '
        'reliable layers where attention localises one coherent object, not noisy/speckled mid layers. '
        'Current default averages blocks 8–23 uniformly and all heads.',
        '2. **Soft retain** injects source object K/V via self-attention; noisy probe layers indicate '
        'where object-localisation is unreliable. Current retain uses blocks 14–31 uniformly; consider '
        'restricting to reliable layer bands / excluding noisy bands (requires a retain layer-band option).',
        '3. **Caveats**: this probe figure is at scale 13 while the mask `T` cue is collected at scales 4–6; '
        'verify layer reliability at those scales before changing mask config. Also this is target-probe '
        'attention localisation, not directly a measure of self-attention identity transport.',
        '',
        '## Current config audit (edit1 defaults, n_blocks=32)', '',
        f"- current mask CA blocks `{audit['mask_refine']['blocks']}`: mean score "
        f"{audit['mask_refine']['mean_score']:.3f}, good blocks included "
        f"{audit['mask_refine']['good_blocks_in_range']}, noisy blocks in range "
        f"{audit['mask_refine']['noisy_blocks_in_range']} "
        f"({audit['mask_refine']['fraction_of_range_noisy']*100:.0f}% of range).",
        f"- current retain blocks `{audit['retain']['blocks']}`: mean score "
        f"{audit['retain']['mean_score']:.3f}, good blocks included "
        f"{audit['retain']['good_blocks_in_range']}, noisy blocks in range "
        f"{audit['retain']['noisy_blocks_in_range']} "
        f"({audit['retain']['fraction_of_range_noisy']*100:.0f}% of range).",
        '',
        '## Suggested commands to test', '',
        f"Mask CA cue restricted to primary reliable band: set "
        f"`REFINE_LAYER_START_FRAC={audit['suggested_env']['REFINE_LAYER_START_FRAC']}` and "
        f"`REFINE_LAYER_END_FRAC={audit['suggested_env']['REFINE_LAYER_END_FRAC']}` "
        f"(maps to blocks {audit['suggested_env']['mask_blocks']}).",
        '',
        '```bash',
        f"REFINE_LAYER_START_FRAC={audit['suggested_env']['REFINE_LAYER_START_FRAC']} \\",
        f"REFINE_LAYER_END_FRAC={audit['suggested_env']['REFINE_LAYER_END_FRAC']} \\",
        'VARIANTS=refine OUT_DIR=outputs/edit1_masklayers bash scripts/edit1_aredit.sh',
        '```',
        '',
        'For retain, the current code only exposes a start layer (`RETAIN_START_LAYER_FRAC`) and runs to the end; '
        'to skip noisy bands (e.g. 15–22, 28–31) add a retain layer-band/end option in cpam_editor.py.',
    ]
    with open(osp.join(out_dir, 'layer_probe_summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Interpret per-layer target-probe attention maps.')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--image', help='montage image of layer maps')
    src.add_argument('--maps', help='.npy or .npz with per-layer maps [N,H,W]')
    ap.add_argument('--rows', type=int, default=4)
    ap.add_argument('--cols', type=int, default=8)
    ap.add_argument('--mask', type=str, default='', help='optional object mask image for AUROC per layer')
    ap.add_argument('--good_thresh', type=float, default=0.60)
    ap.add_argument('--min_band', type=int, default=3)
    ap.add_argument('--n_blocks', type=int, default=32)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.image:
        tiles = tiles_from_grid_image(args.image, args.rows, args.cols)
        source = args.image
    else:
        tiles = tiles_from_array(args.maps)
        source = args.maps
    if len(tiles) != args.n_blocks:
        print(f'[layer-probe] warning: got {len(tiles)} layers, expected {args.n_blocks}; using {len(tiles)}')
    mask = None
    if args.mask:
        mask_img = Image.open(args.mask).convert('L')
        mask = np.asarray(mask_img.resize((tiles[0].shape[1], tiles[0].shape[0]), Image.NEAREST)) > 127

    layers = []
    for i, t in enumerate(tiles):
        m = layer_metrics(t)
        m['layer'] = i
        if mask is not None:
            m['auroc'] = auroc(t, mask)
        layers.append(m)
    scores = np.array([m['clarity_score'] for m in layers], dtype=np.float64)
    raw_good = [i for i in range(len(scores)) if scores[i] >= args.good_thresh]
    bands = _bands(raw_good, args.min_band)
    primary = None
    if bands:
        best = max(bands, key=lambda b: (len(b), float(np.mean(scores[b]))))
        primary = [int(best[0]), int(best[-1])]
    band_good = sorted({i for b in bands for i in b}) if bands else raw_good
    isolated_high = sorted(set(raw_good) - set(band_good))
    good_set = set(band_good)

    n_blocks = args.n_blocks
    mask_lo = int(round(0.25 * n_blocks))
    mask_hi = int(round(0.75 * n_blocks))       # exclusive -> blocks mask_lo..mask_hi-1
    ret_lo = int(round(0.45 * n_blocks))
    mask_audit = _range_audit(mask_lo, mask_hi, scores, set(raw_good))
    ret_audit = _range_audit(ret_lo, n_blocks, scores, set(raw_good))
    if primary is not None:
        a, b = primary
        env = dict(
            REFINE_LAYER_START_FRAC=round(a / n_blocks, 4),
            REFINE_LAYER_END_FRAC=round((b + 1) / n_blocks, 4),
            mask_blocks=f'{a}..{b}',
        )
    else:
        env = dict(REFINE_LAYER_START_FRAC=None, REFINE_LAYER_END_FRAC=None, mask_blocks='none')

    data = dict(
        source=source, good_thresh=args.good_thresh, min_band=args.min_band,
        layers=layers, good_layers=band_good, high_score_layers=raw_good,
        isolated_high_layers=isolated_high, good_bands=bands,
        primary_band=None if primary is None else f'{primary[0]}–{primary[1]}',
        audit=dict(mask_refine=mask_audit, retain=ret_audit, suggested_env=env),
    )
    with open(osp.join(args.out_dir, 'layer_probe_metrics.json'), 'w') as f:
        json.dump(data, f, indent=2)
    plot_profile(scores, good_set, bands, data['audit'],
                 osp.join(args.out_dir, 'layer_probe_profile.png'),
                 f'Target-probe layer clarity ({osp.basename(source)})')
    write_summary(args.out_dir, data)
    print(open(osp.join(args.out_dir, 'layer_probe_summary.md')).read())


if __name__ == '__main__':
    main()
