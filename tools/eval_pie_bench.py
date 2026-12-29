#!/usr/bin/env python3
"""PIE-Bench quantitative evaluation for SPACE-VAR outputs.

Follows the official cure-lab/PnPInversion PIE-Bench metric protocol:
  - mask_decode with border forced to 1 (edited)
  - background metrics on 1 - edit_mask (nan for full-image masks, excluded from mean)
  - CLIP whole source / whole target / target edited region
  - structure distance with DINO ViT-B/8 self-similarity (optional)

Install evaluation dependencies on the server venv (NOT /home/ubuntu):
  python3 -m pip install torchmetrics lpips scikit-image
"""
import argparse
import csv
import json
import math
import os
import traceback
import os.path as osp
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

DEFAULT_METRICS = [
    'structure_distance',
    'psnr_unedit_part',
    'lpips_unedit_part',
    'mse_unedit_part',
    'ssim_unedit_part',
    'clip_similarity_source_image',
    'clip_similarity_target_image',
    'clip_similarity_target_image_edit_part',
]

# Reported PIE-Bench results from the VAR editing papers (different backbones/protocols;
# see the paper sources in docs/SPACE_VAR_RUNBOOK.md for caveats).
REFERENCE_METHODS = [
    dict(method='AREdit', backbone='Infinity-2B', psnr=24.19, lpips=0.08700, mse=None, ssim=0.8370, clip_w=25.42, clip_e=22.77, sd=0.0305),
    dict(method='EditInfinity', backbone='Infinity-2B', psnr=27.95, lpips=0.03308, mse=0.002427, ssim=0.9212, clip_w=26.41, clip_e=23.47, sd=None),
    dict(method='MLN', backbone='Switti-2.5B', psnr=29.70, lpips=0.03650, mse=0.002330, ssim=0.8680, clip_w=26.15, clip_e=22.72, sd=None),
    dict(method='VAREdit-2.2B', backbone='Infinity-2B', psnr=None, lpips=None, mse=None, ssim=None, clip_w=26.0, clip_e=22.5, sd=None),
    dict(method='VAREdit-8.4B', backbone='Infinity-8B', psnr=None, lpips=None, mse=None, ssim=None, clip_w=25.5, clip_e=22.4, sd=None),
    dict(method='VARIN', backbone='HART VAR', psnr=26.54, lpips=0.05404, mse=0.003833, ssim=0.8539, clip_w=25.05, clip_e=21.49, sd=0.01146),
    dict(method='BitResEdit', backbone='Infinity-2B', psnr=26.67, lpips=0.04321, mse=0.003161, ssim=0.9171, clip_w=27.13, clip_e=24.54, sd=None),
]


def mask_decode(encoded_mask, image_shape):
    """Official PIE-Bench RLE decode with border forced to 1 (edit)."""
    h, w = int(image_shape[0]), int(image_shape[1])
    length = h * w
    if isinstance(encoded_mask, str):
        vals = [int(x) for x in encoded_mask.split()]
    else:
        vals = [int(x) for x in (encoded_mask or [])]
    arr = np.zeros(length, dtype=np.float64)
    for i in range(0, len(vals) - 1, 2):
        start = int(vals[i])
        if start >= length or start < 0:
            continue
        run = min(int(vals[i + 1]), length - start)
        if run > 0:
            arr[start:start + run] = 1.0
    mask = arr.reshape(h, w)
    mask[0, :] = 1; mask[-1, :] = 1; mask[:, 0] = 1; mask[:, -1] = 1
    return mask


class DINOStructureDistance:
    """Official DINO ViT-B/8 self-similarity structure distance."""

    def __init__(self, device):
        from torchvision import transforms
        self.device = device
        self.model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb8', trust_repo=True)
        self.model = self.model.to(device).eval()
        norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        self.transform = transforms.Compose([transforms.Resize(224, max_size=480), norm])
        self.heads = 12
        self.embed_dim = getattr(self.model, 'embed_dim', 768)
        self.block_idx = 11

    @torch.no_grad()
    def _keys_self_sim(self, img_pred_np):
        # official path passes float 0..255 [C,H,W] through Resize + ImageNet Normalize
        x = torch.from_numpy(np.transpose(img_pred_np.astype(np.float32), (2, 0, 1)))
        x = self.transform(x).unsqueeze(0).to(self.device)
        qkv_out = []
        def hook(_m, _i, o):
            qkv_out.append(o[0] if isinstance(o, tuple) else o)
        handle = self.model.blocks[self.block_idx].attn.qkv.register_forward_hook(hook)
        self.model(x)
        handle.remove()
        qkv = qkv_out[0].detach().float()
        if qkv.ndim == 3:
            qkv = qkv[0]
        elif qkv.ndim > 3:
            qkv = qkv.reshape(-1, qkv.shape[-2], qkv.shape[-1])[0]
        # qkv: [N, 3*C] -> keys [H, T, d]
        n_tokens = qkv.shape[0]
        c = qkv.shape[-1] // 3
        h = self.heads
        d = c // h
        keys = qkv.reshape(n_tokens, 3, h, d).permute(1, 2, 0, 3)[1]  # [H,T,d]
        t = keys.shape[1]
        flat = keys.transpose(0, 1).reshape(t, h * d)
        norm = flat.norm(dim=1, keepdim=True)
        factor = torch.clamp(norm @ norm.t(), min=1e-8)
        sim = (flat @ flat.t()) / factor
        return sim.unsqueeze(0)  # [1,T,T]

    def __call__(self, pred_np, gt_np):
        s_pred = self._keys_self_sim(pred_np)
        s_gt = self._keys_self_sim(gt_np)
        return float(torch.nn.functional.mse_loss(s_pred, s_gt).item())


class MetricsCalculator:
    def __init__(self, device, need_structure=True):
        self.device = device
        try:
            from torchmetrics.multimodal import CLIPScore
            from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
            from torchmetrics.regression import MeanSquaredError
        except Exception as exc:
            raise RuntimeError(
                'Missing evaluation packages. Install on server venv: '
                'python3 -m pip install torchmetrics lpips scikit-image\n'
                f'Original error: {type(exc).__name__}: {exc}') from exc
        self.clip = CLIPScore(model_name_or_path=os.environ.get('CLIP_MODEL', 'openai/clip-vit-large-patch14')).to(device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='squeeze').to(device)
        self.mse = MeanSquaredError().to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.structure = None
        self.structure_error = None
        if need_structure:
            try:
                self.structure = DINOStructureDistance(device)
            except Exception as exc:
                self.structure_error = f'{type(exc).__name__}: {exc}'
                print(f'[eval] WARNING: structure_distance unavailable: {self.structure_error}', flush=True)

    def calculate_clip_similarity(self, img, txt, mask=None):
        img = np.array(img)
        if mask is not None:
            mask = np.array(mask)
            img = np.uint8(img * mask)
        img_tensor = torch.tensor(img).permute(2, 0, 1).contiguous().to(self.device)
        return float(self.clip(img_tensor, txt).cpu().item())

    def _prep(self, img_pred, img_gt, mask_pred=None, mask_gt=None, to_tensor=True):
        p = np.array(img_pred).astype(np.float32) / 255.0
        g = np.array(img_gt).astype(np.float32) / 255.0
        if p.shape != g.shape:
            raise ValueError(f'Image shapes differ: {p.shape} vs {g.shape}')
        if mask_pred is not None:
            p = p * np.array(mask_pred).astype(np.float32)
        if mask_gt is not None:
            g = g * np.array(mask_gt).astype(np.float32)
        if not to_tensor:
            return p, g
        pt = torch.tensor(p).permute(2, 0, 1).unsqueeze(0).contiguous().to(self.device)
        gt = torch.tensor(g).permute(2, 0, 1).unsqueeze(0).contiguous().to(self.device)
        return pt, gt

    def calculate_psnr(self, img_pred, img_gt, mask_pred=None, mask_gt=None):
        p, g = self._prep(img_pred, img_gt, mask_pred, mask_gt)
        return float(self.psnr(p, g).cpu().item())

    def calculate_lpips(self, img_pred, img_gt, mask_pred=None, mask_gt=None):
        p, g = self._prep(img_pred, img_gt, mask_pred, mask_gt)
        return float(self.lpips(p * 2 - 1, g * 2 - 1).cpu().item())

    def calculate_mse(self, img_pred, img_gt, mask_pred=None, mask_gt=None):
        p, g = self._prep(img_pred, img_gt, mask_pred, mask_gt)
        return float(self.mse(p, g).cpu().item())

    def calculate_ssim(self, img_pred, img_gt, mask_pred=None, mask_gt=None):
        p, g = self._prep(img_pred, img_gt, mask_pred, mask_gt)
        return float(self.ssim(p, g).cpu().item())

    def calculate_structure_distance(self, img_pred, img_gt, mask_pred=None, mask_gt=None):
        if self.structure is None:
            return float('nan')
        p = np.array(img_pred).astype(np.float32)
        g = np.array(img_gt).astype(np.float32)
        if p.shape != g.shape:
            raise ValueError(f'Image shapes differ: {p.shape} vs {g.shape}')
        if mask_pred is not None:
            p = p * np.array(mask_pred).astype(np.float32)
        if mask_gt is not None:
            g = g * np.array(mask_gt).astype(np.float32)
        return float(self.structure(p, g))


def target_path_for(out_dir, case_id, row):
    # Our runner writes <out_dir>/<case_id>/edited.png
    p = osp.join(out_dir, case_id, 'edited.png')
    if osp.exists(p):
        return p
    # alternative fallback: <out_dir>/<image_path>
    p2 = osp.join(out_dir, row.get('image_path', ''))
    return p2 if osp.exists(p2) else p


def load_pair(src_path, tgt_path):
    src = Image.open(src_path).convert('RGB')
    tgt = Image.open(tgt_path).convert('RGB')
    if tgt.size != src.size:
        # Infinity outputs 1024x1024; PIE-Bench reference images are 512x512.
        tgt = tgt.resize(src.size, Image.LANCZOS)
    return src, tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', default='outputs/space_var_all',
                    help='SPACE-VAR output directory with <case_id>/edited.png')
    ap.add_argument('--pie_root', default='data/PIE_Bench')
    ap.add_argument('--result_dir', default='',
                    help='where to save metrics.csv/json/md (default <out_dir>/eval)')
    ap.add_argument('--metrics', nargs='+', default=DEFAULT_METRICS)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--limit', type=int, default=-1)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--ids', type=str, default='')
    ap.add_argument('--skip_structure_distance', action='store_true')
    args = ap.parse_args()

    pie_root = args.pie_root
    mapping = json.loads(open(osp.join(pie_root, 'mapping_file.json')).read())
    src_root = osp.join(pie_root, 'annotation_images')
    result_dir = args.result_dir or osp.join(args.out_dir, 'eval')
    os.makedirs(result_dir, exist_ok=True)

    metrics = list(args.metrics)
    if args.skip_structure_distance:
        metrics = [m for m in metrics if 'structure_distance' not in m]
    if not metrics:
        raise SystemExit('No metrics selected')

    items = list(mapping.items())
    wanted = [x.strip() for x in str(args.ids).split(',') if x.strip()]
    if wanted:
        items = [(cid, r) for cid, r in items if str(cid) in set(wanted)]
    if args.start:
        items = items[int(args.start):]
    if args.limit is not None and int(args.limit) >= 0:
        items = items[:int(args.limit)]
    print(f'[eval] cases={len(items)} metrics={metrics} device={args.device}', flush=True)

    calc = MetricsCalculator(args.device, need_structure=any('structure_distance' in m for m in metrics))
    per_case_path = osp.join(result_dir, 'per_case_metrics.csv')
    per_case_rows = []

    for idx, (case_id, row) in enumerate(items, 1):
        case_id = str(case_id)
        tgt_path = target_path_for(args.out_dir, case_id, row)
        src_path = osp.join(src_root, row.get('image_path', ''))
        if not osp.exists(tgt_path) or not osp.exists(src_path):
            print(f'[{idx}/{len(items)}] {case_id} SKIP: missing '
                  f'{tgt_path if not osp.exists(tgt_path) else src_path}', flush=True)
            continue
        try:
            src, tgt = load_pair(src_path, tgt_path)
            H, W = np.array(src).shape[:2]
            edit_mask = mask_decode(row.get('mask'), (H, W))
            unedit_mask = 1.0 - edit_mask
            edit3 = edit_mask[:, :, None].repeat(3, axis=2)
            unedit3 = unedit_mask[:, :, None].repeat(3, axis=2)
            src_prompt = str(row.get('original_prompt', '')).replace('[', '').replace(']', '')
            tgt_prompt = str(row.get('editing_prompt', '')).replace('[', '').replace(']', '')
            out = {'id': case_id, 'editing_type_id': str(row.get('editing_type_id', ''))}
            for m in metrics:
                if m == 'psnr':
                    val = calc.calculate_psnr(src, tgt)
                elif m == 'lpips':
                    val = calc.calculate_lpips(src, tgt)
                elif m == 'mse':
                    val = calc.calculate_mse(src, tgt)
                elif m == 'ssim':
                    val = calc.calculate_ssim(src, tgt)
                elif m == 'structure_distance':
                    val = calc.calculate_structure_distance(tgt, src)
                elif m == 'psnr_unedit_part':
                    val = float('nan') if unedit_mask.sum() == 0 else calc.calculate_psnr(src, tgt, unedit3, unedit3)
                elif m == 'lpips_unedit_part':
                    val = float('nan') if unedit_mask.sum() == 0 else calc.calculate_lpips(src, tgt, unedit3, unedit3)
                elif m == 'mse_unedit_part':
                    val = float('nan') if unedit_mask.sum() == 0 else calc.calculate_mse(src, tgt, unedit3, unedit3)
                elif m == 'ssim_unedit_part':
                    val = float('nan') if unedit_mask.sum() == 0 else calc.calculate_ssim(src, tgt, unedit3, unedit3)
                elif m == 'structure_distance_unedit_part':
                    val = float('nan') if unedit_mask.sum() == 0 else calc.calculate_structure_distance(tgt, src, unedit3, unedit3)
                elif m == 'psnr_edit_part':
                    val = calc.calculate_psnr(src, tgt, edit3, edit3)
                elif m == 'lpips_edit_part':
                    val = calc.calculate_lpips(src, tgt, edit3, edit3)
                elif m == 'mse_edit_part':
                    val = calc.calculate_mse(src, tgt, edit3, edit3)
                elif m == 'ssim_edit_part':
                    val = calc.calculate_ssim(src, tgt, edit3, edit3)
                elif m == 'structure_distance_edit_part':
                    val = calc.calculate_structure_distance(tgt, src, edit3, edit3)
                elif m == 'clip_similarity_source_image':
                    val = calc.calculate_clip_similarity(src, src_prompt, None)
                elif m == 'clip_similarity_target_image':
                    val = calc.calculate_clip_similarity(tgt, tgt_prompt, None)
                elif m == 'clip_similarity_target_image_edit_part':
                    val = calc.calculate_clip_similarity(tgt, tgt_prompt, edit3)
                else:
                    raise ValueError(f'Unknown metric: {m}')
                out[m] = val
            per_case_rows.append(out)
            if idx % 10 == 0 or idx == 1 or idx == len(items):
                print(f'[{idx}/{len(items)}] {case_id} done', flush=True)
        except Exception as exc:
            print(f'[{idx}/{len(items)}] {case_id} FAILED: {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc()
            continue

    metric_names = metrics
    summary = {'n_cases': len(per_case_rows), 'metrics': {}, 'categories': {}}
    for m in metric_names:
        vals = [r[m] for r in per_case_rows if not (isinstance(r.get(m), float) and math.isnan(r[m]))]
        summary['metrics'][m] = {
            'mean': float(np.mean(vals)) if vals else None,
            'n': len(vals),
        }
    for cid in sorted(set(r['editing_type_id'] for r in per_case_rows), key=lambda x: (len(x), x)):
        cat = {}
        for m in metric_names:
            vals = [r[m] for r in per_case_rows if r['editing_type_id'] == cid and not math.isnan(r[m])]
            cat[m] = {'mean': float(np.mean(vals)) if vals else None, 'n': len(vals)}
        summary['categories'][cid] = cat

    with open(osp.join(result_dir, 'metrics.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    # per-case CSV
    with open(per_case_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'editing_type_id'] + metric_names)
        w.writeheader()
        for r in per_case_rows:
            w.writerow(r)

    # compact markdown report + reference comparison
    def fmt(v, scale=1.0, nd=4):
        if v is None:
            return '–'
        return f'{v * scale:.{nd}f}'

    our = summary['metrics']
    lines = []
    lines.append('# PIE-Bench evaluation — SPACE-VAR (simple unified, commit c80c4ec)\n')
    lines.append(f'Cases evaluated: **{len(per_case_rows)}** (missing outputs skipped)\n')
    lines.append('## Our results\n')
    lines.append('| Metric | Mean | n |')
    lines.append('|---|---:|---:|')
    for m in metric_names:
        mean = our[m]['mean']
        if mean is None:
            val = '–'
        elif m in ('lpips_unedit_part', 'lpips_edit_part', 'lpips'):
            val = f'{mean:.4f}'
        elif m in ('mse_unedit_part', 'mse_edit_part', 'mse'):
            val = f'{mean:.6f} ({mean * 1e4:.2f} ×10⁻⁴)'
        elif m in ('clip_similarity_source_image', 'clip_similarity_target_image', 'clip_similarity_target_image_edit_part'):
            val = f'{mean:.4f}'
        elif m.startswith('ssim'):
            val = f'{mean:.4f}'
        elif m.startswith('psnr'):
            val = f'{mean:.4f}'
        else:
            val = f'{mean:.6f}'
        lines.append(f'| {m} | {val} | {our[m]["n"]} |')
    lines.append('\n## Comparison with published PIE-Bench results\n')
    lines.append('Note: different backbones/protocols; background metrics use unedited region '
                 '(556 local masks for most papers); CLIP values are on the CLIPScore ×100 scale. '
                 'Our numbers are filled from the run above.\n')
    lines.append('| Method | Backbone | PSNR↑ | LPIPS↓ | MSE↓ | SSIM↑ | CLIP Whole↑ | CLIP Edited↑ | Structure Dist.↓ |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for ref in REFERENCE_METHODS:
        lines.append('| {method} | {backbone} | {psnr} | {lpips} | {mse} | {ssim} | {cw} | {ce} | {sd} |'.format(
            method=ref['method'], backbone=ref['backbone'],
            psnr=fmt(ref['psnr'], nd=2), lpips=fmt(ref['lpips'], nd=4),
            mse=('–' if ref['mse'] is None else f'{ref["mse"]:.6f}'),
            ssim=fmt(ref['ssim'], nd=4),
            cw=fmt(ref['clip_w'], nd=2), ce=fmt(ref['clip_e'], nd=2),
            sd=fmt(ref['sd'], nd=4)))
    our_psnr = our.get('psnr_unedit_part', {}).get('mean')
    our_lpips = our.get('lpips_unedit_part', {}).get('mean')
    our_mse = our.get('mse_unedit_part', {}).get('mean')
    our_ssim = our.get('ssim_unedit_part', {}).get('mean')
    our_cw = our.get('clip_similarity_target_image', {}).get('mean')
    our_ce = our.get('clip_similarity_target_image_edit_part', {}).get('mean')
    our_sd = our.get('structure_distance', {}).get('mean')
    lines.append('| **SPACE-VAR (ours)** | Infinity-2B | {} | {} | {} | {} | {} | {} | {} |'.format(
        fmt(our_psnr, nd=2), fmt(our_lpips, nd=4),
        ('–' if our_mse is None else f'{our_mse:.6f}'),
        fmt(our_ssim, nd=4), fmt(our_cw, nd=2), fmt(our_ce, nd=2), fmt(our_sd, nd=4)))
    open(osp.join(result_dir, 'metrics.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    print(f'[eval] wrote {result_dir}/metrics.json, metrics.md, per_case_metrics.csv', flush=True)


if __name__ == '__main__':
    main()
