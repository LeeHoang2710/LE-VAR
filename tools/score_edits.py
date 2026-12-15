"""
Score edit runs (outputs of tools/run_cpam_edit.py).

    gain     CLIP-L/14: cos(edited, target_text) - cos(source, target_text)   (how much the edit follows the prompt)
    dino_id  DINOv2-base: cos(CLS of source crop, CLS of edited crop), crop = bbox of the predicted mask (identity;
             high also when nothing was edited: read with gain and the images)
    bg_out   mean |edited - source| outside the predicted mask (0-255; VAE reconstruction error is ~3.5)
    area0 / area   input / predicted mask area (fraction of the image)

usage: python -I tools/score_edits.py --out <csv> <run_dir> [<run_dir> ...]
Runs are labelled by their path relative to the common parent, so runs with the same folder name do not mix.
Prints the mean per (run, variant) and per (run, variant, image).
"""
import argparse
import csv
import json
import os
import os.path as osp
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', required=True, help='CSV with one row per (run, variant, record)')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    clip = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').to(dev).eval()
    clip_p = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')
    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    dino_p = AutoImageProcessor.from_pretrained('facebook/dinov2-base')

    def _feat(f):
        f = f if torch.is_tensor(f) else f.pooler_output
        return torch.nn.functional.normalize(f, dim=-1)[0]

    @torch.no_grad()
    def clip_img(im):
        return _feat(clip.get_image_features(**clip_p(images=im, return_tensors='pt').to(dev)))

    @torch.no_grad()
    def clip_txt(t):
        return _feat(clip.get_text_features(**clip_p(text=[t], return_tensors='pt', padding=True).to(dev)))

    @torch.no_grad()
    def dino_cls(im):
        out = dino(**dino_p(images=im, return_tensors='pt').to(dev))
        return torch.nn.functional.normalize(out.last_hidden_state[:, 0], dim=-1)[0]

    def bbox_crop(im, m):
        ys, xs = np.nonzero(m)
        return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)) if len(ys) else im

    runs = [r.rstrip('/') for r in args.runs]
    parent = osp.commonpath([osp.abspath(r) for r in runs]) if len(runs) > 1 else osp.dirname(osp.abspath(runs[0]))
    rows = []
    for run in runs:
        label = osp.relpath(osp.abspath(run), parent)
        path = osp.join(run, 'results.jsonl')
        if not osp.exists(path):
            print(f'[score] skip {run}: no results.jsonl')
            continue
        seen = set()
        for line in open(path):
            r = json.loads(line)
            key = (r['idx'], r['variant'])
            if key in seen:                                   # re-runs append: keep the first line per record
                continue
            seen.add(key)
            d = osp.join(run, f"{r['idx']:03d}_{osp.splitext(r['img_name'])[0]}")
            v = r['variant']
            src = Image.open(osp.join(d, 'source.png')).convert('RGB')
            ed = Image.open(osp.join(d, f'{v}_edited.png')).convert('RGB')
            m = np.array(Image.open(osp.join(d, f'{v}_mask_pred.png')).convert('L').resize(src.size)) > 127
            t = clip_txt(r['target_text'])
            clip_t = float(clip_img(ed) @ t)
            rows.append(dict(run=label, variant=v, idx=r['idx'], img=osp.splitext(r['img_name'])[0],
                             prompt=r['target_text'], clip_t=clip_t, gain=clip_t - float(clip_img(src) @ t),
                             dino_id=float(dino_cls(bbox_crop(src, m)) @ dino_cls(bbox_crop(ed, m))),
                             bg_out=r['change_out'], area0=r['mask_area_input'], area=r['mask_area_pred']))
    if not rows:
        print('[score] nothing to score')
        return
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    keys = ('gain', 'dino_id', 'bg_out', 'area0', 'area')
    for title, group in (('run / variant', lambda r: (r['run'], r['variant'])),
                         ('run / variant / image', lambda r: (r['run'], r['variant'], r['img']))):
        agg = defaultdict(list)
        for r in rows:
            agg[group(r)].append(r)
        print(f'\n{title:<52} {"n":>3} ' + ' '.join(f'{k:>8}' for k in keys))
        for g, rs in sorted(agg.items()):
            print(f'{" / ".join(map(str, g)):<52} {len(rs):>3} ' +
                  ' '.join(f'{np.mean([x[k] for x in rs]):8.3f}' for k in keys))
    print(f'\n[score] {len(rows)} rows -> {args.out}')


if __name__ == '__main__':
    main()
