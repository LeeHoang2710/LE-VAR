"""
Side-by-side montage of edit runs: one row per record, columns = source (input mask outlined in red) and each run's
edited image (predicted mask outlined in green).

usage: python -I tools/montage_runs.py --variant refine --out <png> <run_dir> [<run_dir> ...]
       (--per_image 1: one montage per source image, written as <out stem>_<image>.png)
"""
import argparse
import json
import os
import os.path as osp

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

H = 256          # tile height
LABEL_H = 18


def outline(img: Image.Image, mask: Image.Image, color) -> Image.Image:
    m = mask.convert('L').resize(img.size, Image.NEAREST)
    edge = np.array(m.filter(ImageFilter.MaxFilter(5))) != np.array(m.filter(ImageFilter.MinFilter(5)))
    arr = np.array(img).copy()
    arr[edge] = color
    return Image.fromarray(arr)


def tile(img: Image.Image) -> Image.Image:
    w = int(round(img.width * H / img.height))
    return img.resize((w, H), Image.BILINEAR)


def records(run):
    out = {}
    path = osp.join(run, 'results.jsonl')
    if osp.exists(path):
        for line in open(path):
            r = json.loads(line)
            out.setdefault((r['idx'], r['variant']), r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--variant', default='refine')
    ap.add_argument('--out', required=True)
    ap.add_argument('--per_image', type=int, default=1)
    args = ap.parse_args()
    runs = [r.rstrip('/') for r in args.runs]
    recs = [records(r) for r in runs]
    idxs = sorted({i for (i, v) in recs[0] if v == args.variant})
    groups = {}
    for i in idxs:
        r = recs[0][(i, args.variant)]
        groups.setdefault(osp.splitext(r['img_name'])[0] if args.per_image else 'all', []).append(i)

    os.makedirs(osp.dirname(osp.abspath(args.out)) or '.', exist_ok=True)
    names = [osp.basename(r) for r in runs]
    for gname, gidx in groups.items():
        rows = []
        for i in gidx:
            r0 = recs[0][(i, args.variant)]
            d0 = osp.join(runs[0], f"{i:03d}_{osp.splitext(r0['img_name'])[0]}")
            src = Image.open(osp.join(d0, 'source.png')).convert('RGB')
            cells = [tile(outline(src, Image.open(osp.join(d0, 'mask_input.png')), (255, 40, 40)))]
            for run, rr in zip(runs, recs):
                d = osp.join(run, osp.basename(d0))
                p = osp.join(d, f'{args.variant}_edited.png')
                if (i, args.variant) in rr and osp.exists(p):
                    ed = Image.open(p).convert('RGB')
                    cells.append(tile(outline(ed, Image.open(osp.join(d, f'{args.variant}_mask_pred.png')), (0, 220, 0))))
                else:
                    cells.append(Image.new('RGB', cells[0].size, (240, 240, 240)))
            row = Image.new('RGB', (sum(c.width for c in cells) + 4 * (len(cells) - 1), H + LABEL_H), 'white')
            ImageDraw.Draw(row).text((4, 2), r0['target_text'][:90], fill=(25, 25, 25))
            x = 0
            for c in cells:
                row.paste(c, (x, LABEL_H))
                x += c.width + 4
            rows.append(row)
        widths = [cells[0].width] + [cells[0].width] * len(runs)
        header = Image.new('RGB', (max(r.width for r in rows), LABEL_H), 'white')
        dh = ImageDraw.Draw(header)
        x = 0
        for name, w in zip(['source (M_0 red)'] + names, widths):
            dh.text((x + 4, 2), name[:40], fill=(25, 25, 25))
            x += w + 4
        canvas = Image.new('RGB', (header.width, LABEL_H + sum(r.height + 4 for r in rows)), 'white')
        canvas.paste(header, (0, 0))
        y = LABEL_H
        for r in rows:
            canvas.paste(r, (0, y))
            y += r.height + 4
        stem, ext = osp.splitext(args.out)
        path = f'{stem}_{gname}{ext or ".png"}' if args.per_image else args.out
        canvas.save(path)
        print(f'[montage] {path}')


if __name__ == '__main__':
    main()
