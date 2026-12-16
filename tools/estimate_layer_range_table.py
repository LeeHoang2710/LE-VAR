"""
Estimate a Table-6-style layer-range ablation (IoU / PSNR / LPIPS) for the 5 probe cases
from Experiment-2 per-layer attention maps (tools/layer_attention_probe.py outputs).

What it does
------------
For every record in a probe directory and every requested scale, it loads
    <probe_dir>/<idx>_<stem>/layer_probe_s<scale>.npz   maps [layers, h, w]
and builds a mask for each layer range by averaging the per-layer normalized maps in that range,
thresholding at the requested quantile (default q=80, top-20% attention region), and comparing that
mask with the source object mask M0 (resized to the scale grid) via IoU. It then averages IoU over
the probe records (default 5 objects) and converts the estimated IoU to estimated PSNR/LPIPS using
a linear calibration fitted to the published Table 6 (PIE-512, q=80) reference points:

    (IoU 41 -> PSNR 28.6, LPIPS 0.151) · (63 -> 29.7, 0.118)
    (52 -> 29.2, 0.134)                  · (61 -> 29.6, 0.123)

IMPORTANT: IoU is measured on the source-conditioned attention maps vs M0 (a proxy for mask
quality). PSNR/LPIPS here are **calibrated estimates**, not measured image metrics; to measure real
PSNR/LPIPS you need generated outputs for each layer range. Use --calibration to provide your own
(IoU, PSNR, LPIPS) reference points.

Example:
    bash scripts/exp2_layer_probe.sh   # produces outputs/exp2_layer_probe/... npz
    python tools/estimate_layer_range_table.py \
        --probe_dir outputs/exp2_layer_probe \
        --scales 13 \
        --data_root data/CPAM/datasets/final_dataset_IMBA \
        --out_dir outputs/exp2_layer_probe/layer_range_table
    # multi-scale average (scales 4-6 and 13):
    python tools/estimate_layer_range_table.py --probe_dir outputs/exp2_layer_probe \
        --scales 4,5,6,13 --out_dir outputs/exp2_layer_probe/layer_range_table
"""
import argparse
import csv
import json
import os
import os.path as osp
import re
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates

DEFAULT_RANGES = [
    ('Early (0-2)', 0, 2),
    ('Early-mid (3-13)', 3, 13),
    ('Middle (4-13)', 4, 13),
    ('Middle (8-13)', 8, 13),
    ('Middle (8-15)', 8, 15),
    ('Middle (3-15)', 3, 15),
    ('Middle (4-15)', 4, 15),
    ('Middle (3-21)', 3, 21),
    ('Middle (4-21)', 4, 21),
    ('Middle (3-27)', 3, 27),
    ('Mid-late (16-21)', 16, 21),
    ('Late (22-31)', 22, 31),
    ('Late (28-31)', 28, 31),
    ('All (0-31)', 0, 31),
]
DEFAULT_CALIBRATION = [
    (41.0, 28.6, 0.151),
    (63.0, 29.7, 0.118),
    (52.0, 29.2, 0.134),
    (61.0, 29.6, 0.123),
]


def parse_ranges(spec: str) -> List[Tuple[str, int, int]]:
    if not spec:
        return list(DEFAULT_RANGES)
    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' not in part or '-' not in part.split(':', 1)[1]:
            raise ValueError(f'range entry must look like Name:lo-hi, got {part!r}')
        name, rng = part.split(':', 1)
        lo, hi = rng.split('-', 1)
        out.append((name.strip(), int(lo), int(hi)))
    return out


def load_mask(path: str) -> np.ndarray:
    """Same channel convention as cpam_editor.load_cpam_mask."""
    arr = np.array(Image.open(path))
    if arr.ndim == 2:
        ch = arr
    elif arr.shape[2] > 3:
        ch = arr[..., 1]
    else:
        ch = arr[..., 0]
    return ch > 0


def transform_mask(mask: np.ndarray, tgt_h: int, tgt_w: int) -> np.ndarray:
    """Same resize + center-crop as cpam_editor.transform_mask (nearest-neighbour)."""
    height, width = mask.shape
    if width / height <= tgt_w / tgt_h:
        rw, rh = tgt_w, int(tgt_w / (width / height))
    else:
        rh, rw = tgt_h, int((width / height) * tgt_h)
    pil = Image.fromarray(mask.astype(np.uint8) * 255).resize((rw, rh), resample=Image.NEAREST)
    arr = np.array(pil)
    cy, cx = (arr.shape[0] - tgt_h) // 2, (arr.shape[1] - tgt_w) // 2
    return arr[cy:cy + tgt_h, cx:cx + tgt_w] > 127


def mask_to_grid(mask_px: np.ndarray, h: int, w: int) -> np.ndarray:
    """Area-resample pixel mask to token grid (h, w); token is object if area fraction > 0.5."""
    im = Image.fromarray(mask_px.astype(np.uint8) * 255).resize((w, h), resample=Image.BOX)
    return np.asarray(im) > 127


def normalize_layer(m: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    q = float(np.percentile(m, percentile)) if m.size else 0.0
    if q <= 1e-12:
        return np.zeros_like(m, dtype=np.float32)
    return np.clip(m / q, 0.0, 1.0)


def threshold_mask(map_hw: np.ndarray, q: float = 80.0) -> np.ndarray:
    thr = float(np.percentile(map_hw, q))
    m = map_hw >= thr
    if not m.any():
        j = int(np.argmax(map_hw))
        m = np.zeros_like(map_hw, dtype=bool)
        m.reshape(-1)[j] = True
    return m


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    return float(inter / union) if union else float('nan')


def fit_calibration(points: Sequence[Tuple[float, float, float]]):
    arr = np.asarray(points, dtype=np.float64)
    iou_v, psnr_v, lpips_v = arr[:, 0], arr[:, 1], arr[:, 2]
    if iou_v.size < 2:
        return (0.0, float(psnr_v.mean())), (0.0, float(lpips_v.mean()))
    p_psnr = np.polyfit(iou_v, psnr_v, 1)
    p_lpips = np.polyfit(iou_v, lpips_v, 1)
    return (float(p_psnr[0]), float(p_psnr[1])), (float(p_lpips[0]), float(p_lpips[1]))


def read_calibration(path: str):
    if not path:
        return DEFAULT_CALIBRATION
    pts = []
    with open(path) as f:
        for row in csv.DictReader(f):
            pts.append((float(row['iou']), float(row['psnr']), float(row['lpips'])))
    if len(pts) < 2:
        raise ValueError('calibration CSV needs at least 2 rows with iou,psnr,lpips')
    return pts


def case_grid(rec, data_root: str, scale: int, pn: str = '1M'):
    im = Image.open(osp.join(data_root, 'images', rec['img_name']))
    w0, h0 = im.size
    h_div_w = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
    tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w][pn]['pixel']
    scales = dynamic_resolution_h_w[h_div_w][pn]['scales']
    if not 1 <= scale <= len(scales):
        raise ValueError(f'scale {scale} out of range 1..{len(scales)}')
    _, gh, gw = scales[scale - 1]
    return tgt_h, tgt_w, int(gh), int(gw)


def find_probe_records(probe_dir: str, names: str = ''):
    wanted = {x.strip() for x in names.split(',') if x.strip()} if names else None
    out = []
    for folder in sorted(os.listdir(probe_dir)):
        full = osp.join(probe_dir, folder)
        if not osp.isdir(full):
            continue
        m = re.match(r'^(\d+)_(.+)$', folder)
        if not m:
            continue
        idx, stem = int(m.group(1)), m.group(2)
        if wanted is not None and stem not in wanted:
            continue
        out.append((idx, stem, full))
    return out


def compute_scale(probe_dir: str, records, data_root: str, scale: int, ranges,
                  quantile: float, norm_pct: float):
    ious = {name: [] for name, _, _ in ranges}
    per_case = {}
    for idx, stem, rec_dir in records:
        npz_path = osp.join(rec_dir, f'layer_probe_s{scale}.npz')
        if not osp.exists(npz_path):
            print(f'[table] skip {idx:03d}_{stem}: missing {osp.basename(npz_path)}')
            continue
        if idx < 0 or idx >= len(records_by_idx):
            print(f'[table] skip {idx:03d}_{stem}: index out of data.json range')
            continue
        rec = records_by_idx[idx]
        tgt_h, tgt_w, gh, gw = case_grid(rec, data_root, scale)
        with np.load(npz_path) as z:
            maps = z['maps']                       # [L, h, w]
        if maps.shape[1:] != (gh, gw):
            print(f'[table] warning {idx:03d}_{stem} s{scale}: npz grid {maps.shape[1:]} != expected {(gh, gw)}')
        maps = np.stack([normalize_layer(m, norm_pct) for m in maps], 0)
        n_layers = maps.shape[0]
        mask_path = osp.join(data_root, 'masks', f'{rec.get("alter_mask") or stem}.png')
        if not osp.exists(mask_path):
            print(f'[table] skip {idx:03d}_{stem}: missing mask {mask_path}')
            continue
        m0 = transform_mask(load_mask(mask_path), tgt_h, tgt_w)
        gt_grid = mask_to_grid(m0, maps.shape[1], maps.shape[2])
        per_case[f'{idx:03d}_{stem}'] = {}
        for name, lo, hi in ranges:
            hi = min(hi, n_layers - 1)
            lo = max(0, lo)
            if lo > hi:
                continue
            avg = maps[lo:hi + 1].mean(0)
            pred = threshold_mask(avg, quantile)
            v = iou(pred, gt_grid)
            ious[name].append(v)
            per_case[f'{idx:03d}_{stem}'][name] = v
    rows = []
    for name, lo, hi in ranges:
        vals = ious[name]
        rows.append(dict(name=name, lo=lo, hi=hi, n=len(vals),
                         iou=float(np.nanmean(vals)) if vals else float('nan'),
                         per_case=vals))
    return rows, per_case


def main():
    global records_by_idx
    ap = argparse.ArgumentParser(description='Estimate Table-6 layer-range IoU/PSNR/LPIPS from layer-probe maps.')
    ap.add_argument('--probe_dir', default='outputs/exp2_layer_probe')
    ap.add_argument('--data_root', default='data/CPAM/datasets/final_dataset_IMBA')
    ap.add_argument('--data_file', default='data.json')
    ap.add_argument('--names', default='', help='optional comma stems (default all records found in probe_dir)')
    ap.add_argument('--scales', default='13', help='comma list of 1-based scales (default 13; e.g. 4,5,6,13)')
    ap.add_argument('--ranges', default='', help='optional comma list Name:lo-hi; default early/middle/late/all')
    ap.add_argument('--quantile', type=float, default=80.0, help='attention threshold percentile (default q=80)')
    ap.add_argument('--norm_pct', type=float, default=99.5, help='per-layer normalization percentile')
    ap.add_argument('--calibration', default='', help='optional CSV of published (iou,psnr,lpips) points')
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ranges = parse_ranges(args.ranges)
    scales = [int(x.strip()) for x in str(args.scales).split(',') if x.strip()]
    with open(osp.join(args.data_root, args.data_file)) as f:
        records_by_idx = json.load(f)
    recs = find_probe_records(args.probe_dir, args.names)
    if not recs:
        raise SystemExit(f'no <idx>_<stem>/ probe records found in {args.probe_dir}')
    cal = read_calibration(args.calibration)
    (p_psnr, b_psnr), (p_lpips, b_lpips) = fit_calibration(cal)

    results = {}
    for sc in scales:
        rows, per_case = compute_scale(args.probe_dir, recs, args.data_root, sc, ranges,
                                       args.quantile, args.norm_pct)
        for r in rows:
            iou_pct = r['iou'] * 100.0
            r['iou_pct'] = iou_pct
            r['est_psnr'] = float(p_psnr * iou_pct + b_psnr)
            r['est_lpips'] = float(p_lpips * iou_pct + b_lpips)
        results[str(sc)] = dict(rows=rows, per_case=per_case)
        print(f'\n=== scale {sc} (n={max((r["n"] for r in rows), default=0)} records) ===')
        print('| Layer Range | IoU (%) up | Est. PSNR up | Est. LPIPS down |')
        print('|---|---:|---:|---:|')
        for r in rows:
            print(f"| {r['name']} | {r['iou_pct']:.1f} | {r['est_psnr']:.2f} | {r['est_lpips']:.3f} |")

    # multi-scale average table
    if len(scales) > 1:
        print(f'\n=== mean over scales {scales} ===')
        print('| Layer Range | IoU (%) up | Est. PSNR up | Est. LPIPS down |')
        print('|---|---:|---:|---:|')
        for name, lo, hi in ranges:
            vals = []
            for sc in scales:
                row = next((r for r in results[str(sc)]['rows'] if r['name'] == name), None)
                if row and np.isfinite(row['iou_pct']):
                    vals.append(row['iou_pct'])
            if vals:
                mi = float(np.mean(vals))
                print(f'| {name} | {mi:.1f} | {p_psnr * mi + b_psnr:.2f} | {p_lpips * mi + b_lpips:.3f} |')

    with open(osp.join(args.out_dir, 'layer_range_table_estimate.json'), 'w') as f:
        json.dump(dict(scales=scales, ranges=[dict(name=n, lo=lo, hi=hi) for n, lo, hi in ranges],
                       quantile=args.quantile, calibration=cal,
                       psnr_fit=[p_psnr, b_psnr], lpips_fit=[p_lpips, b_lpips],
                       results=results), f, indent=2)

    lines = [
        '# Estimated layer-range table (from Experiment-2 attention maps)', '',
        f'- probe_dir: `{args.probe_dir}`',
        f'- scales: {scales} · quantile q={args.quantile:g} · per-layer norm p={args.norm_pct:g}',
        f'- calibration: linear fit to published Table-6 points {len(cal)}',
        f'  - est PSNR = {p_psnr:.4f} * IoU(%) + {b_psnr:.3f}',
        f'  - est LPIPS = {p_lpips:.5f} * IoU(%) + {b_lpips:.4f}',
        '- IoU is measured from source-conditioned attention maps vs source object mask M0; '
        'PSNR/LPIPS are calibrated estimates, not measured image metrics.', '']
    for sc in scales:
        rows = results[str(sc)]['rows']
        lines += [f'## Scale {sc}', '', '| Layer Range | n | IoU (%) ↑ | Est. PSNR ↑ | Est. LPIPS ↓ |',
                  '|---|---:|---:|---:|---:|']
        for r in rows:
            lines.append(f"| {r['name']} | {r['n']} | {r['iou_pct']:.1f} | {r['est_psnr']:.2f} | {r['est_lpips']:.3f} |")
        lines.append('')
    if len(scales) > 1:
        lines += [f'## Mean over scales {scales}', '', '| Layer Range | IoU (%) ↑ | Est. PSNR ↑ | Est. LPIPS ↓ |',
                  '|---|---:|---:|---:|']
        for name, lo, hi in ranges:
            vals = []
            for sc in scales:
                row = next((r for r in results[str(sc)]['rows'] if r['name'] == name), None)
                if row and np.isfinite(row['iou_pct']):
                    vals.append(row['iou_pct'])
            if vals:
                mi = float(np.mean(vals))
                lines.append(f'| {name} | {mi:.1f} | {p_psnr * mi + b_psnr:.2f} | {p_lpips * mi + b_lpips:.3f} |')
        lines.append('')
    with open(osp.join(args.out_dir, 'layer_range_table_estimate.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'\n[table] saved {osp.join(args.out_dir, "layer_range_table_estimate.md")}')


records_by_idx = []
if __name__ == '__main__':
    main()
