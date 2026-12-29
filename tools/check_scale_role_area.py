#!/usr/bin/env python3
"""Compare the area found by the scale-role editor with the area changed in reference targets.

Evaluation only: the editor never reads the reference images.
usage: check_scale_role_area.py RUN_DIR TARGET_DIR   (targets named 000.png, 001.png, ...)
"""
import glob
import json
import os.path as osp
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

N = 128


def load(path, size=(512, 512)):
    return np.asarray(Image.open(path).convert('RGB').resize(size, Image.BICUBIC), np.float32)


def diff(a, b):
    d = gaussian_filter(np.abs(a - b).mean(-1), 4)
    return np.asarray(Image.fromarray(d).resize((N, N), Image.BILINEAR))


def small(path):
    return np.asarray(Image.open(path).convert('L').resize((N, N), Image.BOX), np.float32) / 255


def main():
    run, targets = sys.argv[1:3]
    rows = []
    for d in sorted(glob.glob(osp.join(run, '*', 'edited.png'))):
        d = osp.dirname(d)
        cid = osp.basename(d)
        ref = osp.join(targets, cid[:3] + '.png')
        if not osp.exists(ref):
            continue
        src, out = load(osp.join(d, 'source.png')), load(osp.join(d, 'edited.png'))
        rec = load(osp.join(d, 'recon.png'))
        true = diff(src, load(ref)) > 20
        area, mask = small(osp.join(d, 'area.png')) > .5, small(osp.join(d, 'mask.png')) > .5
        meta = json.load(open(osp.join(d, 'meta.json')))
        iou = lambda a, b: (a & b).sum() / max(1, (a | b).sum())
        rows.append(dict(case=cid, prompt=meta['target_prompt'], area_iou=iou(area, true),
                         mask_iou=iou(mask, true), covered=(area & true).sum() / max(1, true.sum()),
                         area=area.mean(), true=true.mean(), mask=mask.mean(),
                         changed=(diff(out, rec) > 20).mean()))
        print('{case:28s} area IoU {area_iou:.2f} (mask {mask_iou:.2f})  covered {covered:.2f}  size '
              'area {area:.2f} target {true:.2f} mask {mask:.2f}  edited {changed:.2f}  {prompt}'
              .format(**rows[-1]))
    if rows:
        m = lambda k: float(np.mean([r[k] for r in rows]))
        print(f'mean of {len(rows)}: area IoU {m("area_iou"):.3f}, mask IoU {m("mask_iou"):.3f}, '
              f'covered {m("covered"):.3f}')


if __name__ == '__main__':
    main()
