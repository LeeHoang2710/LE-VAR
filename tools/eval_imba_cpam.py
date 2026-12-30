"""CPAM-paper style evaluation for IMBA editing runs.

Metrics follow Table II of CPAM (Vo et al., arXiv 2506.18438):
  CLIP  ↑  CLIPScore(edited image, target_text), 100 * max(cos, 0),
           openai/clip-vit-large-patch14 (--clip_b16: also ViT-B/16; the paper does not say which one it used)
  LPIPS ↓  LPIPS AlexNet on the preserved background (edit region zeroed)
  DS    ↓  DreamSim (official package, ensemble) on the same masked images
  RMSE  ↓  RMSE (0-255) over ground-truth background pixels only
Also, as in PIE-Bench, on images whose edit region is zeroed: PSNR ↑, SSIM ↑, MSE ↓ (values in 0..1), and
  STR   ↓  structure distance, DINO ViT-B/8 key self-similarity, whole image (--structure)

Ground-truth background = complement of the edit mask:
  foreground/object: keep = ~transform_mask(mask)
  background:       edit region is complement of mask; keep = transform_mask(mask)

Usage:
  python tools/eval_imba_cpam.py outputs/imba_aredit_all \
      --out outputs/imba_aredit_all/cpam_metrics.csv
  --pixels_only: RMSE, PSNR, SSIM, MSE only. Needs no model and no download.
"""
import argparse
import csv
import glob
import json
import os
import os.path as osp
import sys
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)


def _resolve_data_json(arg):
    cands = [arg, 'data/IMBA/final_dataset_IMBA/data.json',
             '/workspace/LE-VAR/data/IMBA/final_dataset_IMBA/data.json',
             '/workspace/LE-VAR/datasets/final_dataset_IMBA/data.json',
             '/home/ubuntu/Hoang/Research/LE-VAR/datasets/final_dataset_IMBA/data.json']
    for c in cands:
        if c and osp.isfile(c):
            return c
    raise FileNotFoundError('IMBA data.json not found; pass --data')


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
    arr = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (rw, rh), resample=Image.NEAREST))
    cy = (arr.shape[0] - tgt_h) // 2
    cx = (arr.shape[1] - tgt_w) // 2
    return arr[cy:cy + tgt_h, cx:cx + tgt_w] > 127


def _fallback_source(image_path, h, w):
    img = Image.open(image_path).convert('RGB')
    iw, ih = img.size
    if iw / ih <= w / h:
        rw, rh = w, int(w / (iw / ih))
    else:
        rh, rw = h, int((iw / ih) * h)
    img = img.resize((rw, rh), resample=Image.LANCZOS)
    arr = np.asarray(img)
    cy = (arr.shape[0] - h) // 2
    cx = (arr.shape[1] - w) // 2
    return arr[cy:cy + h, cx:cx + w]


def ssim(a, b, size=11, sigma=1.5):
    """Mean SSIM of two [1,C,H,W] images in 0..1, Gaussian window (as torchmetrics, data_range=1)."""
    t = torch.arange(size, dtype=a.dtype) - size // 2
    g = torch.exp(-(t / sigma) ** 2 / 2)
    g, c, p = (g / g.sum()).to(a), a.shape[1], size // 2
    z = torch.cat([a, b, a * a, b * b, a * b])
    z = torch.nn.functional.pad(z, (p, p, p, p), mode='reflect')
    z = torch.nn.functional.conv2d(z, g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    z = torch.nn.functional.conv2d(z, g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    ma, mb, aa, bb, ab = z.unbind(0)
    va, vb, vab, k1, k2 = aa - ma * ma, bb - mb * mb, ab - ma * mb, 0.01 ** 2, 0.03 ** 2
    s = (2 * ma * mb + k1) * (2 * vab + k2) / ((ma * ma + mb * mb + k1) * (va + vb + k2))
    return float(s[..., p:-p, p:-p].mean())


class Metrics:
    def __init__(self, device, cache, skip_lpips=False, skip_dreamsim=False, structure=False, pixels_only=False,
                 clip_b16=False):
        self.dev, self.clip = device, {}
        self.lpips = self.ds = self.ds_pre = self.structure = None
        if pixels_only:
            return
        if structure:
            sys.path.insert(0, osp.join(ROOT, 'tools'))
            from eval_pie_bench import DINOStructureDistance
            self.structure = DINOStructureDistance(device)
        from transformers import CLIPModel, CLIPProcessor
        for key, name in [('clip', 'openai/clip-vit-large-patch14')] + [('clip_b16', 'openai/clip-vit-base-patch16')] * clip_b16:
            self.clip[key] = (CLIPModel.from_pretrained(name).to(device).eval(), CLIPProcessor.from_pretrained(name))
        if not skip_lpips:
            try:
                import lpips
                self.lpips = lpips.LPIPS(net='alex', verbose=False).to(device).eval()
            except Exception as exc:
                print(f'[eval_cpam] warning: lpips unavailable ({exc}); LPIPS = NaN. '
                      f'Install with: pip install lpips', flush=True)
        if not skip_dreamsim:
            try:
                from dreamsim import dreamsim
                self.ds, self.ds_pre = dreamsim(pretrained=True, device=device, cache_dir=cache)
            except Exception as exc:
                print(f'[eval_cpam] warning: dreamsim unavailable ({exc}); DS = NaN. '
                      f'Install with: pip install dreamsim', flush=True)

    @torch.no_grad()
    def clip_score(self, img, text, key='clip'):
        if key not in self.clip:
            return float('nan')
        model, proc = self.clip[key]
        x = proc(text=[text], images=img, return_tensors='pt',
                      padding=True, truncation=True).to(self.dev)
        out = model(**x)
        i = torch.nn.functional.normalize(out.image_embeds, dim=-1)
        t = torch.nn.functional.normalize(out.text_embeds, dim=-1)
        return float(100 * (i * t).sum().clamp_min(0))

    @torch.no_grad()
    def background(self, ed, src, keep):
        """ed, src uint8 [H,W,3]; keep bool [H,W] preserved background."""
        k = keep[..., None]
        e_m, s_m = ed * k, src * k
        lp = float('nan')
        ds = float('nan')
        if self.lpips is not None:
            to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(self.dev)
            lp = float(self.lpips(to_t(e_m), to_t(s_m)))
        if self.ds is not None:
            ds = float(self.ds(
                self.ds_pre(Image.fromarray(e_m.astype(np.uint8))).to(self.dev),
                self.ds_pre(Image.fromarray(s_m.astype(np.uint8))).to(self.dev)))
        d = (ed.astype(np.float64) - src.astype(np.float64))[keep]
        rmse = float(np.sqrt((d ** 2).mean())) if d.size else float('nan')
        p, q = (torch.from_numpy(z.astype(np.float32) / 255).permute(2, 0, 1)[None].to(self.dev) for z in (e_m, s_m))
        mse = float(((p - q) ** 2).mean())
        return dict(lpips=lp, ds=ds, rmse=rmse, psnr=10 * float(np.log10(1 / max(mse, 1e-10))), ssim=ssim(p, q), mse=mse,
                    structure=float('nan') if self.structure is None else self.structure(ed, src))


def group_of(rec):
    if rec['object'] == 'background':
        return 'background'
    return 'retain' if rec['retain_object'] else 'replace'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='output run directories (e.g. outputs/imba_aredit_all)')
    ap.add_argument('--data', default='data/IMBA/final_dataset_IMBA/data.json')
    ap.add_argument('--out', default='', help='optional per-case CSV path')
    ap.add_argument('--no_recon', action='store_true', help='skip VAE recon floor row')
    ap.add_argument('--skip_lpips', action='store_true')
    ap.add_argument('--skip_dreamsim', action='store_true')
    ap.add_argument('--structure', action='store_true', help='add the DINO structure distance')
    ap.add_argument('--pixels_only', action='store_true', help='RMSE, PSNR, SSIM, MSE only: no model needed')
    ap.add_argument('--clip_b16', action='store_true', help='also CLIPScore with ViT-B/16 (its values are higher than those of ViT-L/14)')
    ap.add_argument('--part', default='0/1', help='a/n: only every n-th case, starting with a; run the parts side by side')
    args = ap.parse_args()
    part, parts = map(int, args.part.split('/'))

    data_json = _resolve_data_json(args.data)
    data_root = osp.dirname(data_json)
    records = json.load(open(data_json))
    mask_dir = osp.join(data_root, 'masks')
    image_dir = osp.join(data_root, 'images')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cache = osp.join(os.environ.get('HF_HOME', osp.expanduser('~/.cache')), 'dreamsim')
    M = Metrics(dev, cache, skip_lpips=args.skip_lpips,
                skip_dreamsim=args.skip_dreamsim, structure=args.structure, pixels_only=args.pixels_only,
                clip_b16=args.clip_b16)

    rows = []
    recon_done = set()
    for run in args.runs:
        name = osp.normpath(run).replace('outputs/', '')
        for rd in sorted(glob.glob(osp.join(run, '[0-9][0-9][0-9]_*')))[part::parts]:
            idx = int(osp.basename(rd)[:3])
            if idx < 0 or idx >= len(records):
                continue
            rec = records[idx]
            ed_p = None
            for fn in ('edited.png', 'refine_edited.png', 'fixed_edited.png'):
                p = osp.join(rd, fn)
                if osp.exists(p):
                    ed_p = p
                    break
            if ed_p is None:
                continue
            ed_img = Image.open(ed_p).convert('RGB')
            ed = np.array(ed_img)
            h, w = ed.shape[:2]
            src_p = osp.join(rd, 'source.png')
            if osp.exists(src_p):
                src = np.array(Image.open(src_p).convert('RGB'))
                if src.shape[:2] != (h, w):
                    src = np.array(Image.open(src_p).convert('RGB').resize((w, h), Image.LANCZOS))
            else:
                src = _fallback_source(osp.join(image_dir, rec['img_name']), h, w)

            stem = rec.get('alter_mask') or osp.splitext(rec['img_name'])[0]
            mask_p = osp.join(mask_dir, f'{stem}.png')
            if not osp.exists(mask_p):
                print(f'[eval_cpam] skip {rd}: mask missing {mask_p}', flush=True)
                continue
            m = load_cpam_mask(mask_p)
            if rec.get('object') == 'background':
                m = ~m
            keep = ~transform_mask(m, h, w)

            cands = [(name, ed_img)]
            if (not args.no_recon) and idx not in recon_done and osp.exists(osp.join(rd, 'recon.png')):
                cands.append(('recon (VAE floor)', Image.open(osp.join(rd, 'recon.png')).convert('RGB')))
                recon_done.add(idx)

            for rn, img in cands:
                arr = np.array(img)
                if arr.shape[:2] != src.shape[:2]:
                    src_use = np.array(Image.fromarray(src).resize((arr.shape[1], arr.shape[0]), Image.LANCZOS))
                else:
                    src_use = src
                bg = M.background(arr, src_use, keep)
                rows.append(dict(
                    run=rn, idx=idx, img=rec['img_name'], group=group_of(rec),
                    text=rec['target_text'],
                    clip=M.clip_score(img, rec['target_text']),
                    clip_b16=M.clip_score(img, rec['target_text'], 'clip_b16'),
                    **bg,
                    bg_frac=float(keep.mean())))
            print(f'{name:28s} {idx:3d} clip {rows[-len(cands)]["clip"]:.2f} '
                  f'lpips {rows[-len(cands)]["lpips"]:.3f} ds {rows[-len(cands)]["ds"]:.3f} '
                  f'rmse {rows[-len(cands)]["rmse"]:.2f} psnr {rows[-len(cands)]["psnr"]:.1f} '
                  f'ssim {rows[-len(cands)]["ssim"]:.3f}', flush=True)

    if not rows:
        print('[eval_cpam] no editable outputs found', flush=True)
        return
    if args.out:
        os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[(r['run'], 'all')].append(r)
        by[(r['run'], r['group'])].append(r)
    print(f'\n{"run":28s} {"group":10s} {"n":>4s} {"CLIP↑":>7s} {"B/16↑":>7s} {"LPIPS↓":>7s} '
          f'{"DS↓":>7s} {"RMSE↓":>7s} {"PSNR↑":>7s} {"SSIM↑":>7s} {"MSE↓":>8s} {"STR↓":>7s}')
    for (rn, g), rs in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1] != 'all', kv[0][1])):
        mean = lambda k: np.nanmean(v) if (v := [r[k] for r in rs if r[k] == r[k]]) else float('nan')
        print(f'{rn:28s} {g:10s} {len(rs):4d} {mean("clip"):7.2f} {mean("clip_b16"):7.2f} '
              f'{mean("lpips"):7.3f} {mean("ds"):7.3f} {mean("rmse"):7.2f} {mean("psnr"):7.2f} {mean("ssim"):7.3f} '
              f'{mean("mse"):8.5f} {mean("structure"):7.4f}')
    print('\nCPAM Table II reference (IMBA, all 104): CPAM-SDXL 29.77 / 0.118 / 0.044 / 18.90; '
          'CPAM-SD1.5 29.26 / 0.180 / 0.072 / 23.42; PnP 29.03 / 0.238 / 0.075 / 24.36')


if __name__ == '__main__':
    main()
