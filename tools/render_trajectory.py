"""
Render per-record scale trajectories like the reference figure:

    IMBA001 | <variant> result re-encoded with Infinity VAE
    Target prompt: ...

    rows: source / target (= edited result)
    cols: given mask, scale 1 .. scale 13

Each image (source.png and <variant>_edited.png) is re-encoded with the Infinity VAE,
then the cumulative residual sum is decoded after every scale. This is a post-hoc
visualisation of existing run folders, so it does NOT need the transformer or text encoder.

usage:
    python3 -I tools/render_trajectory.py \
        --out_dir outputs/edit1_42cases \
        --vae_path weights/infinity_vae_d32reg.pth \
        --vae_type 32

It writes `<record_dir>/<variant>_trajectory.png` for every record that has
`source.png` and `<variant>_edited.png` (e.g. `refine_trajectory.png`).
"""
import argparse
import json
import os
import os.path as osp
import re
import sys

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

from run_infinity import load_visual_tokenizer, transform
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates


# ---------------------------------------------------------------------------------------------------------------------
# VAE encoding / progressive decoding
# ---------------------------------------------------------------------------------------------------------------------
def encode_image(vae, image_path, tgt_h, tgt_w, vae_scale_schedule, device):
    pil = Image.open(image_path).convert('RGB')
    inp = transform(pil, tgt_h, tgt_w).unsqueeze(0).to(device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
        return vae.encode(inp, scale_schedule=vae_scale_schedule)[3]


def partial_images(vae, src_bits, vae_scale_schedule):
    """Decode the cumulative residual sum after each scale -> list of uint8 HxWx3 arrays."""
    device = src_bits[0].device
    up_mode = vae.quantizer.z_interplote_up
    summed = None
    out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
        for si, bits in enumerate(src_bits):
            bits = bits.to(device)
            codes = vae.quantizer.lfq.indices_to_codes(bits, label_type='bit_label')
            if si != len(src_bits) - 1:
                up = F.interpolate(codes, size=vae_scale_schedule[-1], mode=up_mode)
            else:
                up = codes
            summed = up if summed is None else summed + up
            img = vae.decode(summed.squeeze(-3))
            if isinstance(img, (list, tuple)):
                img = img[0]
            img = (img + 1) / 2
            arr = (img[0].float().permute(1, 2, 0).mul(255).clamp(0, 255)
                   .to(torch.uint8).cpu().numpy())
            out.append(arr)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Sheet composition (same layout idea as the reference figure)
# ---------------------------------------------------------------------------------------------------------------------
def _font(size, bold=False):
    names = ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',)
    for base in ('/usr/share/fonts/truetype/dejavu', '/usr/share/fonts/truetype'):
        for name in names:
            path = osp.join(base, name)
            if osp.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except OSError:
                    pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _tile_from_array(arr, size, is_mask=False):
    im = Image.fromarray(arr).convert('RGB')
    return ImageOps.fit(im, (size, size), method=Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS)


def compose_trajectory_sheet(source_scales, target_scales, mask_img, title, prompt,
                             tile=150, gap=4, margin=12):
    """source_scales/target_scales: list of uint8 HxWx3 arrays (one per scale)."""
    n = len(source_scales)
    label_w = 70
    mask_w = tile if mask_img is not None else 0
    header_h = 74
    col_h = 22
    row_h = tile + gap
    width = margin * 2 + label_w + (mask_w + gap if mask_img is not None else 0) + n * (tile + gap)
    height = margin + header_h + col_h + 2 * row_h + margin
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    f_title = _font(22, bold=True)
    f_text = _font(18)
    f_small = _font(14)
    f_row = _font(16, bold=True)

    # Title and target prompt
    draw.text((margin, margin), title, font=f_title, fill=(20, 20, 20))
    prompt_text = f'Target prompt: {prompt}' if prompt else 'Target prompt:'
    max_chars = max(20, int((width - 2 * margin) / 9.5))
    if len(prompt_text) > max_chars:
        prompt_text = prompt_text[:max_chars - 3] + '...'
    draw.text((margin, margin + 32), prompt_text, font=f_text, fill=(35, 35, 35))

    y_top = margin + header_h
    # Column headers
    x = margin + label_w
    if mask_img is not None:
        draw.text((x + 4, y_top + 2), 'Given mask', font=f_small, fill=(55, 55, 55))
        x += mask_w + gap
    for i in range(n):
        draw.text((x + i * (tile + gap) + 4, y_top + 2), f'scale {i + 1}', font=f_small, fill=(55, 55, 55))

    y_row0 = y_top + col_h
    y_row1 = y_row0 + row_h
    # Row labels
    draw.text((margin, y_row0 + tile // 2 - 10), 'source', font=f_row, fill=(25, 25, 25))
    draw.text((margin, y_row1 + tile // 2 - 10), 'target', font=f_row, fill=(25, 25, 25))

    # Given mask (centered between rows, like the reference)
    if mask_img is not None:
        m = _tile_from_array(mask_img, tile, is_mask=True)
        ym = y_row0 + (2 * row_h - gap - tile) // 2
        canvas.paste(m, (margin + label_w, ym))

    # Trajectory tiles
    x0 = margin + label_w + (mask_w + gap if mask_img is not None else 0)
    for i in range(n):
        x = x0 + i * (tile + gap)
        canvas.paste(_tile_from_array(source_scales[i], tile), (x, y_row0))
        canvas.paste(_tile_from_array(target_scales[i], tile), (x, y_row1))
    return canvas


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------
def load_results_meta(out_dir):
    """Map (idx, variant) / idx -> record metadata from results.jsonl if available."""
    path = osp.join(out_dir, 'results.jsonl')
    meta = {}
    if not osp.exists(path):
        return meta
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        idx = int(r.get('idx', -1))
        meta[(idx, r.get('variant', ''))] = r
        meta.setdefault(idx, r)
    return meta


def main():
    ap = argparse.ArgumentParser(description='Render source/target scale trajectories from existing edit outputs.')
    ap.add_argument('--out_dir', required=True, help='run output directory, e.g. outputs/edit1_42cases')
    ap.add_argument('--variants', default='refine', help='comma list of variants (e.g. refine)')
    ap.add_argument('--vae_type', type=int, default=32)
    ap.add_argument('--vae_path', default='weights/infinity_vae_d32reg.pth')
    ap.add_argument('--apply_spatial_patchify', type=int, default=0)
    ap.add_argument('--pn', default='1M')
    ap.add_argument('--tile', type=int, default=150)
    ap.add_argument('--overwrite', type=int, default=0)
    ap.add_argument('--limit', type=int, default=-1, help='max records to render (-1 = all)')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vae = load_visual_tokenizer(args)
    meta = load_results_meta(args.out_dir)
    variants = [v.strip() for v in args.variants.split(',') if v.strip()]

    folders = sorted(d for d in os.listdir(args.out_dir)
                     if osp.isdir(osp.join(args.out_dir, d)))
    done = 0
    for folder in folders:
        m = re.match(r'^(\d+)_(.+)$', folder)
        idx = int(m.group(1)) if m else -1
        rec_dir = osp.join(args.out_dir, folder)
        source_path = osp.join(rec_dir, 'source.png')
        if not osp.exists(source_path):
            continue
        for variant in variants:
            edited_path = osp.join(rec_dir, f'{variant}_edited.png')
            out_path = osp.join(rec_dir, f'{variant}_trajectory.png')
            if not osp.exists(edited_path):
                continue
            if osp.exists(out_path) and not args.overwrite:
                print(f'[trajectory] skip existing {out_path}')
                continue
            if args.limit >= 0 and done >= args.limit:
                break
            rec = meta.get((idx, variant)) or meta.get(idx) or {}
            prompt = rec.get('target_text', '')

            pil_src = Image.open(source_path).convert('RGB')
            w0, h0 = pil_src.size
            h_div_w_template = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w_template][args.pn]['pixel']
            scale_schedule = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[h_div_w_template][args.pn]['scales']]
            vae_scale_schedule = ([(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
                                  if args.apply_spatial_patchify else scale_schedule)

            src_bits = encode_image(vae, source_path, tgt_h, tgt_w, vae_scale_schedule, device)
            tgt_bits = encode_image(vae, edited_path, tgt_h, tgt_w, vae_scale_schedule, device)
            source_scales = partial_images(vae, src_bits, vae_scale_schedule)
            target_scales = partial_images(vae, tgt_bits, vae_scale_schedule)

            mask_arr = None
            mask_path = osp.join(rec_dir, 'mask_input.png')
            if osp.exists(mask_path):
                mask_arr = np.array(Image.open(mask_path).convert('L'))

            title = f'IMBA{idx:03d} | {variant} result re-encoded with Infinity VAE' if idx >= 0 \
                else f'{folder} | {variant} result re-encoded with Infinity VAE'
            sheet = compose_trajectory_sheet(source_scales, target_scales, mask_arr, title, prompt, tile=args.tile)
            sheet.save(out_path)
            print(f'[trajectory] saved {out_path} ({sheet.width}x{sheet.height})', flush=True)
            done += 1
        if args.limit >= 0 and done >= args.limit:
            break
    if done == 0:
        print('[trajectory] nothing rendered')


if __name__ == '__main__':
    main()
