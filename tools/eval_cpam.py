"""CPAM / IMBA evaluation metrics (Vo et al., arXiv 2506.18438, Sec. V-C, Table II) for run directories of
tools/run_cpam_edit.py.

The paper names the metrics but its repository ships no evaluation code, so the details below are our choices:

  CLIP   ↑  CLIPScore of the whole edited image and target_text: 100 * max(cos, 0), openai/clip-vit-large-patch14
            (the torchmetrics CLIPScore default)
  LPIPS  ↓  LPIPS, AlexNet backbone (official lpips package), on the background: both images with the edit region
            set to 0 (the PIE-Bench convention), at the edit resolution
  DS     ↓  DreamSim (ensemble, official package) on the same masked images
  RMSE   ↓  root mean squared error in 0-255 over the ground-truth background pixels only

Ground-truth background = the complement of the record's mask (masks/<alter_mask or image stem>.png, read like
CPAM), not dilated, with the same resize + centre crop as the edit. For object=background records the edit region
is the background, so the preserved region is the object mask. The reference is the edit's source.png (the source
after that same resize + crop); recon.png (the VAE reconstruction of the source) is scored too, as the floor every
Infinity edit pays.

Usage: python tools/eval_cpam.py --out scores.csv RUN_DIR [RUN_DIR ...]
"""
import argparse
import csv
import glob
import json
import os
import os.path as osp
from collections import defaultdict

import numpy as np
import torch
from PIL import Image


def load_cpam_mask(path):
    arr = np.array(Image.open(path))
    ch = arr if arr.ndim == 2 else (arr[..., 1] if arr.shape[2] > 3 else arr[..., 0])
    return ch > 0


def transform_mask(mask, tgt_h, tgt_w):
    height, width = mask.shape
    if width / height <= tgt_w / tgt_h:
        rw, rh = tgt_w, int(tgt_w / (width / height))
    else:
        rh, rw = tgt_h, int((width / height) * tgt_h)
    arr = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((rw, rh), resample=Image.NEAREST))
    cy, cx = (arr.shape[0] - tgt_h) // 2, (arr.shape[1] - tgt_w) // 2
    return arr[cy: cy + tgt_h, cx: cx + tgt_w] > 127


class Metrics:
    def __init__(self, device, cache):
        import lpips
        from dreamsim import dreamsim
        from transformers import CLIPModel, CLIPProcessor
        self.dev = device
        self.clip = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').to(device).eval()
        self.proc = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')
        self.lpips = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
        self.ds, self.ds_pre = dreamsim(pretrained=True, device=device, cache_dir=cache)

    @torch.no_grad()
    def clip_score(self, img, text):
        x = self.proc(text=[text], images=img, return_tensors='pt', padding=True, truncation=True).to(self.dev)
        out = self.clip(**x)
        i = torch.nn.functional.normalize(out.image_embeds, dim=-1)
        t = torch.nn.functional.normalize(out.text_embeds, dim=-1)
        return float(100 * (i * t).sum().clamp_min(0))

    @torch.no_grad()
    def background(self, ed, src, keep):
        """ed, src uint8 [H, W, 3]; keep bool [H, W] (preserved region)."""
        k = keep[..., None]
        e_m, s_m = ed * k, src * k
        to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(self.dev)
        lp = float(self.lpips(to_t(e_m), to_t(s_m)))
        ds = float(self.ds(self.ds_pre(Image.fromarray(e_m.astype(np.uint8))).to(self.dev),
                           self.ds_pre(Image.fromarray(s_m.astype(np.uint8))).to(self.dev)))
        d = (ed.astype(np.float64) - src.astype(np.float64))[keep]
        rmse = float(np.sqrt((d ** 2).mean())) if d.size else float('nan')
        return lp, ds, rmse


def group_of(rec):
    if rec['object'] == 'background':
        return 'background'
    return 'retain' if rec['retain_object'] else 'replace'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--data', default='data/CPAM/datasets/final_dataset_IMBA/data.json')
    ap.add_argument('--out', default='')
    ap.add_argument('--no_recon', action='store_true', help='skip the VAE reconstruction floor row')
    args = ap.parse_args()
    records = json.load(open(args.data))
    mask_dir = osp.join(osp.dirname(args.data), 'masks')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cache = osp.join(os.environ.get('HF_HOME', osp.expanduser('~/.cache')), 'dreamsim')
    M = Metrics(dev, cache)

    rows = []
    recon_done = set()
    for run in args.runs:
        name = osp.normpath(run).replace('outputs/', '')
        for rd in sorted(glob.glob(osp.join(run, '[0-9][0-9][0-9]_*'))):
            idx = int(osp.basename(rd)[:3])
            rec = records[idx]
            ed_p = next((p for p in (osp.join(rd, 'refine_edited.png'), osp.join(rd, 'fixed_edited.png'))
                         if osp.exists(p)), None)
            if ed_p is None or not osp.exists(osp.join(rd, 'source.png')):
                continue
            src = np.array(Image.open(osp.join(rd, 'source.png')).convert('RGB'))
            h, w = src.shape[:2]
            m = load_cpam_mask(osp.join(mask_dir, f"{rec.get('alter_mask') or osp.splitext(rec['img_name'])[0]}.png"))
            if rec['object'] == 'background':
                m = ~m
            keep = ~transform_mask(m, h, w)
            cands = [(name, ed_p)]
            if not args.no_recon and idx not in recon_done and osp.exists(osp.join(rd, 'recon.png')):
                cands.append(('recon (VAE floor)', osp.join(rd, 'recon.png')))
                recon_done.add(idx)
            for rn, p in cands:
                ed_img = Image.open(p).convert('RGB')
                ed = np.array(ed_img)
                lp, ds, rmse = M.background(ed, src, keep)
                rows.append(dict(run=rn, idx=idx, img=rec['img_name'], group=group_of(rec), text=rec['target_text'],
                                 clip=M.clip_score(ed_img, rec['target_text']), lpips=lp, ds=ds, rmse=rmse,
                                 bg_frac=float(keep.mean())))
            print(f'{name:28s} {idx:3d} clip {rows[-len(cands)]["clip"]:.2f} lpips {rows[-len(cands)]["lpips"]:.3f}',
                  flush=True)

    if args.out:
        with open(args.out, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[(r['run'], 'all')].append(r)
        by[(r['run'], r['group'])].append(r)
    print(f'\n{"run":28s} {"group":10s} {"n":>4s} {"CLIP↑":>7s} {"LPIPS↓":>7s} {"DS↓":>7s} {"RMSE↓":>7s}')
    for (rn, g), rs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1] != 'all', kv[0][1])):
        mean = lambda k: np.nanmean([r[k] for r in rs])
        print(f'{rn:28s} {g:10s} {len(rs):4d} {mean("clip"):7.2f} {mean("lpips"):7.3f} {mean("ds"):7.3f} '
              f'{mean("rmse"):7.2f}')
    print('\nCPAM Table II (SD, IMBA, all 104): CPAM-SDXL 29.77 / 0.118 / 0.044 / 18.90; '
          'CPAM-SD1.5 29.26 / 0.180 / 0.072 / 23.42; PnP 29.03 / 0.238 / 0.075 / 24.36')


if __name__ == '__main__':
    main()
