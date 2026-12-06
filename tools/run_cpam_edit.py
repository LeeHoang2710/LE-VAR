"""
Run masked editing with Infinity over the CPAM dataset (data.json): coarse-to-fine editing by default,
the original CPAM port with --route 1 --retain_mode hard --retain_start_scale 2 --retain_src_min_scale 0
--keep_scales 0 --blend_bg 0 (scripts/edit_cpam.sh: METHOD=cpam).

Design: docs/CPAM_VAR_EDITING.md
Example: scripts/edit_cpam.sh
"""
import os
import os.path as osp
import sys
import json
import argparse
import traceback

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import numpy as np
import torch
from PIL import Image

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer,
                          encode_prompt, transform)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import (EditConfig, cpam_edit, load_cpam_mask, transform_mask, dilate_mask,
                                         find_object_token_ids)


def parse_args():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    # dataset
    parser.add_argument('--data_root', type=str, default='data/CPAM/datasets/final_dataset_IMBA')
    parser.add_argument('--data_file', type=str, default='data.json')
    parser.add_argument('--out_dir', type=str, default='outputs/cpam_edit')
    parser.add_argument('--start', type=int, default=0, help='first record index')
    parser.add_argument('--limit', type=int, default=-1, help='number of records (-1 = all)')
    parser.add_argument('--variants', type=str, default='fixed,expand', help='comma list of fixed / expand')
    parser.add_argument('--overwrite', type=int, default=0, choices=[0, 1])
    # sampling
    parser.add_argument('--top_k', type=int, default=900)
    parser.add_argument('--top_p', type=float, default=0.97)
    # editing (defaults: coarse-to-fine; see EditConfig in infinity/models/cpam_editor.py)
    parser.add_argument('--mask_dilate', type=float, default=0.1, help='CPAM mask_scale: kernel = mask_dilate * sqrt(area)')
    parser.add_argument('--route', type=int, default=0, choices=[0, 1],
                        help='0: target prompt on every token; 1 (CPAM): per-token prompt + background -> source attention')
    parser.add_argument('--retain_mode', type=str, default='soft', choices=['soft', 'hard'],
                        help='soft: own K/V + source object K/V; hard (CPAM): source object K/V only')
    parser.add_argument('--retain_start_scale', type=int, default=8)
    parser.add_argument('--retain_start_layer_frac', type=float, default=0.45, help='first retain block / depth')
    parser.add_argument('--retain_src_min_scale', type=int, default=8,
                        help='retain attends only to source object keys of scales >= this (0 = all)')
    parser.add_argument('--q_fg_thresh', type=float, default=0.0)
    parser.add_argument('--k_obj_thresh', type=float, default=0.5)
    parser.add_argument('--k_bg_thresh', type=float, default=0.0)
    parser.add_argument('--keep_scales', type=int, default=2, help='copy the source residual for the first n scales')
    parser.add_argument('--blend_bg', type=int, default=1, choices=[0, 1],
                        help='background from the source: blend each residual on the finest grid with the mask')
    parser.add_argument('--refine_start_scale', type=int, default=3)
    parser.add_argument('--refine_thresh', type=float, default=0.45)
    args = parser.parse_args()
    args.cfg = [float(x) for x in str(args.cfg).split(',')]
    return args


def to_pil(arr_uint8: np.ndarray) -> Image.Image:
    return Image.fromarray(arr_uint8)


def mask_overlay(src: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = np.array(Image.fromarray((mask > 0.5).astype(np.uint8) * 255).resize((src.shape[1], src.shape[0]), Image.NEAREST)) > 127
    out = src.astype(np.float32).copy()
    out[m] = 0.5 * out[m] + 0.5 * np.array([255, 0, 0], dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def save_grid(path, images):
    h = max(im.shape[0] for im in images)
    w = sum(im.shape[1] for im in images)
    grid = np.zeros((h, w, 3), dtype=np.uint8)
    x = 0
    for im in images:
        grid[:im.shape[0], x:x + im.shape[1]] = im
        x += im.shape[1]
    to_pil(grid).save(path)


def main():
    args = parse_args()
    device = 'cuda'
    os.makedirs(args.out_dir, exist_ok=True)

    with open(osp.join(args.data_root, args.data_file)) as f:
        records = json.load(f)
    end = len(records) if args.limit < 0 else min(len(records), args.start + args.limit)
    todo = list(enumerate(records))[args.start:end]
    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    assert all(v in ('fixed', 'expand') for v in variants), variants

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    depth = len(infinity.unregistered_blocks)
    retain_start_layer = int(round(args.retain_start_layer_frac * depth))
    print(f'[cpam-edit] depth={depth}, retain_start_layer={retain_start_layer}, variants={variants}, records={len(todo)}')

    log_path = osp.join(args.out_dir, 'results.jsonl')
    for idx, rec in todo:
        stem = osp.splitext(rec['img_name'])[0]
        mask_stem = rec.get('alter_mask') or stem
        kind = rec.get('object', 'foreground')
        retain = bool(rec.get('retain_object'))
        prompt = rec['target_text']
        print(f'[{idx + 1}/{len(records)}] {rec["img_name"]} | {kind} | retain={retain} | mask={mask_stem} | {prompt}')

        try:
            # ---- resolution: nearest Infinity aspect template
            pil_img = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
            w0, h0 = pil_img.size
            h_div_w_template = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w_template][args.pn]['pixel']
            scale_schedule = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[h_div_w_template][args.pn]['scales']]
            if args.apply_spatial_patchify:
                vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
            else:
                vae_scale_schedule = scale_schedule

            # ---- mask (same crop as the image; CPAM's inversion for background edits and dilation)
            mask_np = load_cpam_mask(osp.join(args.data_root, 'masks', f'{mask_stem}.png'))
            if kind == 'background':
                mask_np = ~mask_np
            mask_np = transform_mask(mask_np, tgt_h, tgt_w)
            mask_t = torch.from_numpy(mask_np).to(device)
            mask_t = dilate_mask(mask_t, 0.001 if kind == 'background' else args.mask_dilate)

            obj_ids = find_object_token_ids(text_tokenizer, prompt, rec.get('object_prompt'))

            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                # ---- source bits (teacher-forcing input of row S)
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                src_np = ((inp[0] + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()

                text_cond = encode_prompt(text_tokenizer, text_encoder, prompt)

                for variant in variants:
                    out_png = osp.join(args.out_dir, f'{idx:03d}_{stem}_{variant}.png')
                    if osp.exists(out_png) and not args.overwrite:
                        print(f'  skip {out_png}')
                        continue
                    cfg = EditConfig(
                        cfg=args.cfg, tau=args.tau, top_k=args.top_k, top_p=args.top_p, seed=args.seed,
                        route=bool(args.route),
                        retain_object=retain, retain_mode=args.retain_mode, retain_start_scale=args.retain_start_scale,
                        retain_start_layer=retain_start_layer, retain_src_min_scale=args.retain_src_min_scale,
                        q_fg_thresh=args.q_fg_thresh, k_obj_thresh=args.k_obj_thresh, k_bg_thresh=args.k_bg_thresh,
                        keep_scales=args.keep_scales, blend_bg=bool(args.blend_bg),
                        expand=(variant == 'expand'),
                        refine_start_scale=args.refine_start_scale, refine_thresh=args.refine_thresh,
                    )
                    out = cpam_edit(infinity, vae, scale_schedule, src_bits, text_cond, mask_t, cfg, obj_token_ids=obj_ids)

                    to_pil(out['edited']).save(out_png)
                    save_grid(out_png.replace('.png', '_grid.png'),
                              [src_np, out['recon'], mask_overlay(src_np, out['mask']), out['edited']])
                    with open(log_path, 'a') as f:
                        f.write(json.dumps(dict(
                            idx=idx, img_name=rec['img_name'], mask=mask_stem, kind=kind, retain_object=retain,
                            target_text=prompt, object_prompt=rec.get('object_prompt'), variant=variant,
                            obj_token_ids=obj_ids, h_div_w_template=float(h_div_w_template), pixel=[tgt_h, tgt_w],
                            cfg=args.cfg, tau=args.tau, seed=args.seed, route=args.route,
                            keep_scales=args.keep_scales, blend_bg=args.blend_bg, retain_mode=args.retain_mode,
                            retain_start_scale=args.retain_start_scale, retain_start_layer=retain_start_layer,
                            retain_src_min_scale=args.retain_src_min_scale, output=out_png,
                        )) + '\n')
                    print(f'  saved {out_png}')
        except Exception:
            traceback.print_exc()
            print(f'  FAILED record {idx} ({rec["img_name"]})')
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
