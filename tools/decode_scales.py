"""Decode an image after each Infinity scale, on CPU or GPU. Needs only the VAE, not Infinity.

  python tools/decode_scales.py --vae /mnt/data/hoang/weights/infinity/infinity_vae_d32reg.pth \
      --source dog.png --target chatgpt_dog.png --mask mask.png --prompt "A photo of a sitting dog." \
      --out outputs/scales/dog

Every image is encoded on its own; column k decodes scales 1..k added together. This shows how the
VAE splits a finished image into scales, not how Infinity would generate it.

Read the coarse scales with care. Bits are signs, and many values are close to zero: noise of half a
grey level already flips 3 % of bits at scale 1 and 17 % at scale 12, and later scales then
compensate. CPU and GPU runs therefore differ at scales 1-5 but agree in the final image. In
changed_bits.json compare 'inside' with 'outside', not with zero.
"""
import argparse
import json
import os
import os.path as osp
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path[:0] = [ROOT, osp.join(ROOT, 'tools')]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--vae', default='weights/infinity_vae_d32reg.pth')
    p.add_argument('--source', required=True)
    p.add_argument('--target', required=True, nargs='+', help='one or more edited images')
    p.add_argument('--mask', default='', help='white = edit area')
    p.add_argument('--prompt', default='')
    p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=10, help='CPU threads per decode')
    p.add_argument('--jobs', type=int, default=4, help='decodes at the same time (CPU, ~3 GB each)')
    return p.parse_args()


ARGS = parse_args()
os.nice(max(0, 19 - os.nice(0)))
os.environ['OMP_NUM_THREADS'] = str(ARGS.threads)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

torch.set_num_threads(ARGS.threads)
CUDA = torch.cuda.is_available()
if not CUDA:
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self

from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from run_infinity import load_visual_tokenizer, transform


@torch.inference_mode()
def main():
    a = ARGS
    os.makedirs(a.out, exist_ok=True)
    device = 'cuda' if CUDA else 'cpu'
    vae = load_visual_tokenizer(argparse.Namespace(
        vae_type=32, apply_spatial_patchify=0, vae_path=a.vae)).eval()
    src = Image.open(a.source).convert('RGB')
    ar = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - src.height / src.width))]
    res = dynamic_resolution_h_w[ar]['1M']
    th, tw = res['pixel']
    sched = [(1, h, w) for _, h, w in res['scales']]
    rows, bits_all = [], {}
    names = ['source'] + (['target'] if len(a.target) == 1 else
                          [f'target {i + 1}' for i in range(len(a.target))])
    for name, path in zip(names, [a.source] + a.target):
        im = Image.open(path).convert('RGB')
        if abs(im.height / im.width - src.height / src.width) > 0.02:
            print(f'[warn] {path}: shape {im.size} differs from the source {src.size}; '
                  'it is centre-cropped and will not line up', flush=True)
        bits = vae.encode(transform(im, th, tw)[None].to(device), scale_schedule=sched)[3]
        bits_all[name] = bits
        total, latents = 0, []
        for b in bits:
            code = vae.quantizer.lfq.indices_to_codes(b, label_type='bit_label')
            total = total + F.interpolate(code, size=sched[-1], mode=vae.quantizer.z_interplote_up)
            latents.append(total.squeeze(-3))
        rows.append((name, latents))

    @torch.inference_mode()
    def decode(job):
        name, k, z = job
        x = vae.decode(z)[0].float().add(1).mul(127.5).clamp(0, 255)
        tile = Image.fromarray(x.byte().permute(1, 2, 0).cpu().numpy())
        tile.save(osp.join(a.out, f"{name.replace(' ', '_')}_scale_{k + 1:02d}.png"))
        print(f'{name} scale {k + 1}', flush=True)
        return tile

    jobs = [(name, k, z) for name, zs in rows for k, z in enumerate(zs)]
    with ThreadPoolExecutor(1 if CUDA else a.jobs,
                            initializer=lambda: torch.set_num_threads(a.threads)) as pool:
        tiles = list(pool.map(decode, jobs))
    rows = [(name, tiles[i * len(sched):(i + 1) * len(sched)]) for i, (name, _) in enumerate(rows)]

    mask = None
    if a.mask:
        m = Image.open(a.mask).convert('L').resize(src.size, Image.NEAREST).convert('RGB')
        mask = (transform(m, th, tw)[:1] > 0).float()[None]
    report = {}
    for name in names[1:]:
        report[name] = []
        for k, (_, h, w) in enumerate(sched):
            d = (bits_all[name][k] != bits_all['source'][k]).float().mean(-1).reshape(h, w).cpu()
            row = dict(scale=k + 1, changed=round(float(d.mean()), 3))
            if mask is not None:
                g = F.adaptive_avg_pool2d(mask, (h, w))[0, 0]
                for key, v in (('inside', g), ('outside', 1 - g)):
                    row[key] = round(float((d * v).sum() / v.sum()), 3) if v.sum() > 0 else None
            report[name].append(row)
            print(name, row, flush=True)
    json.dump(report, open(osp.join(a.out, 'changed_bits.json'), 'w'), indent=1)

    H, W, left, top = 200, round(200 * tw / th), 90 + (210 if mask is not None else 0), 62
    font = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    f = ImageFont.truetype(font, 15) if osp.exists(font) else ImageFont.load_default()
    sheet = Image.new('RGB', (left + len(sched) * (W + 4), top + len(rows) * (H + 4)), 'white')
    g = ImageDraw.Draw(sheet)
    g.text((8, 8), a.prompt, fill='black', font=f)
    if mask is not None:
        mt = Image.fromarray((mask[0, 0].numpy() * 255).astype('uint8')).resize((W, H))
        mt.thumbnail((200, 200))
        sheet.paste(mt, (90, top))
        g.text((92, 40), 'given mask', fill='black', font=f)
    for r, (name, tiles) in enumerate(rows):
        y = top + r * (H + 4)
        g.text((8, y + H // 2), name, fill='black', font=f)
        for k, t in enumerate(tiles):
            sheet.paste(t.resize((W, H), Image.LANCZOS), (left + k * (W + 4), y))
            if r == 0:
                g.text((left + k * (W + 4) + 4, 40), f'scale {k + 1}', fill='black', font=f)
    sheet.save(osp.join(a.out, 'scales.png'))
    print('sheet:', osp.join(a.out, 'scales.png'))


if __name__ == '__main__':
    main()
