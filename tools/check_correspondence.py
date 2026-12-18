"""
Feasibility check for correspondence-aligned source transfer (docs/EDIT1_SCALE3_MIX.md).

For each record of a finished run: DINOv2 dense features of the source (patches inside M_0) and of the edited image
(patches inside T), then every target patch is matched to its nearest source patch. Rendered per record:

    source parts      k-means (--parts) of the source object's DINO features, one colour per part
    target by part    each target patch coloured by the part of its matched source patch (head -> head?)
    source position   source object patches coloured by (x, y)
    target by pos     each target patch coloured by the position of its matched source patch
    match sim         cosine similarity of the match (low = no good source counterpart)

Rows: the final edit, and the same edit blurred to a ~12x12-token decode (--coarse), which is what pass 1 of a
two-pass scheme would see. Printed per record: mean similarity and mutual nearest-neighbour rate inside T.

usage: python -I tools/check_correspondence.py --out <dir> <run_dir> [--cases dog_01,dog2_standing]
"""
import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..'))
from infinity.models.corr_utils import extract_dino_features  # noqa: E402


def kmeans(x, k, iters=50, seed=0):
    g = torch.Generator(device='cpu').manual_seed(seed)
    c = x[torch.randperm(x.shape[0], generator=g)[:k]].clone()
    for _ in range(iters):
        lab = (x @ c.T).argmax(1)
        for j in range(k):
            if (lab == j).any():
                c[j] = F.normalize(x[lab == j].mean(0), dim=0)
    return lab


def grid_mask(m, gh, gw):
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return (F.interpolate(t, size=(gh, gw), mode='area')[0, 0] > 0.5).numpy()


PAL = np.array([(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
                (70, 240, 240), (240, 50, 230)], np.uint8)


def paint(img, gh, gw, cols, mask, size):
    """img resized to size, patches in mask painted (50% alpha) with cols[gh, gw, 3]."""
    base = np.array(img.resize((size, size)), np.float32)
    over = np.array(Image.fromarray(cols).resize((size, size), Image.NEAREST), np.float32)
    mk = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)) > 127
    base[mk] = 0.35 * base[mk] + 0.65 * over[mk]
    return Image.fromarray(base.astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', default='', help='comma list of image stems (empty = all)')
    ap.add_argument('--parts', type=int, default=5)
    ap.add_argument('--coarse', type=int, default=96, help='blur proxy: downsample side in px before upsampling')
    ap.add_argument('--size', type=int, default=448)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    want = {c for c in args.cases.split(',') if c}
    S = 320
    for line in open(osp.join(args.run, 'results.jsonl')):
        r = json.loads(line)
        stem = osp.splitext(r['img_name'])[0]
        if want and stem not in want:
            continue
        d = osp.join(args.run, f"{r['idx']:03d}_{stem}")
        src = Image.open(osp.join(d, 'source.png')).convert('RGB')
        ed = Image.open(osp.join(d, 'refine_edited.png')).convert('RGB')
        m0 = np.array(Image.open(osp.join(d, 'mask_input.png')).convert('L').resize(src.size)) > 127
        mt = np.array(Image.open(osp.join(d, 'refine_mask_obj.png')).convert('L').resize(src.size)) > 127
        fs = extract_dino_features(src, size=args.size).cpu()
        gh, gw = fs.shape[:2]
        sm, tm = grid_mask(m0, gh, gw), grid_mask(mt, gh, gw)
        src_idx = np.flatnonzero(sm.reshape(-1))
        xs = fs.reshape(gh * gw, -1)[src_idx]
        lab = kmeans(xs, args.parts).numpy()
        part_map = np.zeros((gh, gw, 3), np.uint8)
        part_map.reshape(-1, 3)[src_idx] = PAL[lab % len(PAL)]
        yy, xx = np.divmod(src_idx, gw)
        def pos_col(y, x):
            return np.stack([255 * (x / max(gw - 1, 1)), 255 * (y / max(gh - 1, 1)),
                             np.full_like(x, 128, dtype=np.float64)], -1).astype(np.uint8)
        pos_map = np.zeros((gh, gw, 3), np.uint8)
        pos_map.reshape(-1, 3)[src_idx] = pos_col(yy, xx)
        rows = []
        variants = [('edit', ed),
                    (f'coarse {args.coarse}px', ed.resize((args.coarse, args.coarse), Image.BILINEAR)
                     .resize(ed.size, Image.BICUBIC))]
        for name, im in variants:
            ft = extract_dino_features(im, size=args.size).cpu()
            assert ft.shape[:2] == (gh, gw)
            tgt_idx = np.flatnonzero(tm.reshape(-1))
            xt = ft.reshape(gh * gw, -1)[tgt_idx]
            sim = xt @ xs.T                                         # [T, S]
            best_s, best = sim.max(1)
            back = sim.argmax(0)                                    # source -> target
            mutual = float((back[best] == torch.arange(len(tgt_idx))).float().mean())
            tpart = np.zeros((gh, gw, 3), np.uint8)
            tpart.reshape(-1, 3)[tgt_idx] = PAL[lab[best.numpy()] % len(PAL)]
            tpos = np.zeros((gh, gw, 3), np.uint8)
            tpos.reshape(-1, 3)[tgt_idx] = pos_col(yy[best.numpy()], xx[best.numpy()])
            smap = np.zeros((gh, gw), np.float32)
            smap.reshape(-1)[tgt_idx] = best_s.numpy()
            sim_rgb = (np.stack([smap, smap, smap], -1).clip(0, 1) * 255).astype(np.uint8)
            rows.append((name, im, tpart, tpos, sim_rgb, tm, float(best_s.mean()), mutual))
            print(f'{stem:16s} {name:12s} T patches {len(tgt_idx):4d}  mean sim {float(best_s.mean()):.3f}  '
                  f'mutual NN {mutual:.2f}')
        W = Image.new('RGB', (5 * S, (1 + len(rows)) * (S + 18)), 'white')
        D = ImageDraw.Draw(W)
        def put(i, j, im, title):
            W.paste(im, (j * S, i * (S + 18) + 18)); D.text((j * S + 4, i * (S + 18) + 3), title, fill='black')
        put(0, 0, src.resize((S, S)), f'source  "{r["target_text"]}"')
        put(0, 1, paint(src, gh, gw, part_map, sm, S), f'source parts (k={args.parts})')
        put(0, 2, paint(src, gh, gw, pos_map, sm, S), 'source position (x red, y green)')
        for i, (name, im, tpart, tpos, sim_rgb, _, ms, mu) in enumerate(rows, 1):
            put(i, 0, im.resize((S, S)), f'{name}')
            put(i, 1, paint(im, gh, gw, tpart, tm, S), 'target by matched part')
            put(i, 2, paint(im, gh, gw, tpos, tm, S), 'target by matched position')
            put(i, 3, Image.fromarray(sim_rgb).resize((S, S), Image.NEAREST), f'match sim (mean {ms:.2f})')
            put(i, 4, paint(im, gh, gw, np.zeros((gh, gw, 3), np.uint8), tm, S), f'T  mutual NN {mu:.2f}')
        W.save(osp.join(args.out, f'corr_{stem}.png'))


if __name__ == '__main__':
    main()
