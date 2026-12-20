"""Cross-Attention-Driven Masking on Infinity for the original PIE-Bench dataset.

For each of the 700 PIE-Bench cases:
  - run one two-row teacher-forced pass (target prompt vs source prompt) on the
    same source image bits, capturing cross-attention difference maps at scale 13
    (plus coarse scales for multi-scale fusion) over layers 3..15 (inclusive);
  - restrict all normalization / quantile thresholding to the given PIE-Bench
    edit mask: the output mask is a subset of the labeled mask;
  - write exactly two files per case:
        <out_dir>/<case_id>/attention_diff.png   (difference heatmap inside mask)
        <out_dir>/<case_id>/src_with_mask.png    (source image + output mask)
"""
import argparse
import json
import os
import os.path as osp
import sys
import time
import traceback

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import numpy as np
import torch
from PIL import Image

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer,
                          load_transformer, transform)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.aredit_editor import cross_attention_diff_masks
from infinity.models.ca_roi_mask import (
    colorize_diff_inside_roi, decode_rle_mask, fuse_signal_and_scales,
    overlay_mask_on_source, resize_map_2d, resize_mask_to,
    strip_edit_brackets, threshold_inside_roi,
)


def build_parser():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--pie_root', type=str, default='data/PIE_Bench',
                        help='PIE-Bench root with mapping_file.json, annotation_images/, masks/')
    parser.add_argument('--out_dir', type=str, default='outputs/pie_ca_diff_mask')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=-1,
                        help='number of cases to process (-1 = all 700)')
    parser.add_argument('--ids', type=str, default='',
                        help='optional comma-separated PIE case ids to process')
    parser.add_argument('--overwrite', type=int, default=0)
    # CA-diff mask settings (MLN-style, same engine as aredit-repro)
    parser.add_argument('--scale', type=int, default=13,
                        help='1-based fine scale used for the mask (default 13 = 64x64)')
    parser.add_argument('--layer_start', type=int, default=3,
                        help='first block index (0-based, inclusive)')
    parser.add_argument('--layer_end', type=int, default=15,
                        help='last block index (0-based, inclusive; default layers 3..15)')
    parser.add_argument('--quantile', type=float, default=0.90,
                        help='threshold at this quantile of difference values INSIDE the given mask')
    parser.add_argument('--smooth', type=float, default=1.5,
                        help='Gaussian smoothing sigma on the token grid (0 = off)')
    parser.add_argument('--signal', type=str, default='ca', choices=['ca', 'drop', 'fused'],
                        help="'ca' = pure cross-attention difference (default), "
                             "'drop' = bit-drop signal, 'fused' = CA+drop")
    parser.add_argument('--fuse_weight', type=float, default=0.5,
                        help='CA weight in fused signal (drop weight = 1 - fuse_weight)')
    parser.add_argument('--multiscale', type=int, default=1, choices=[0, 1],
                        help='continuous multi-scale fusion using coarse scales (default 1)')
    parser.add_argument('--coarse_scales', type=str, default='4,5,6',
                        help='1-based coarse scales for multiscale fusion')
    parser.add_argument('--coarse_weight', type=float, default=0.6,
                        help='coarse map weight in multiscale fusion')
    parser.add_argument('--token_mode', type=str, default='all',
                        choices=['all', 'shared', 'unmatched'],
                        help='prompt-token comparison mode')
    return parser


def _token_ids(tokenizer, text):
    enc = tokenizer(text=text, add_special_tokens=True, truncation=True, max_length=512)
    ids = enc['input_ids']
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [int(x) for x in ids]


def _encode_prompt_quiet(tokenizer, encoder, prompt):
    """Same as run_infinity.encode_prompt but without printing every prompt."""
    tokens = tokenizer(text=[prompt], max_length=512, padding='max_length',
                       truncation=True, return_tensors='pt')
    input_ids = tokens.input_ids.cuda(non_blocking=True)
    mask = tokens.attention_mask.cuda(non_blocking=True)
    features = encoder(input_ids=input_ids, attention_mask=mask)['last_hidden_state'].float()
    lens = mask.sum(dim=-1).tolist()
    cu_seqlens_k = torch.nn.functional.pad(
        mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    ltext = max(lens)
    kv_compact = []
    for len_i, feat_i in zip(lens, features.unbind(0)):
        kv_compact.append(feat_i[:len_i])
    kv_compact = torch.cat(kv_compact, dim=0)
    return (kv_compact, lens, cu_seqlens_k, ltext)


def _parse_int_list(spec, default):
    try:
        vals = [int(x.strip()) for x in str(spec).split(',') if x.strip()]
        return vals or list(default)
    except Exception:
        return list(default)


def _load_given_mask(mask_path, mapping_mask, size_hw):
    h, w = int(size_hw[0]), int(size_hw[1])
    if osp.exists(mask_path):
        mask = np.asarray(Image.open(mask_path).convert('L')) > 127
    else:
        mask = decode_rle_mask(mapping_mask)
    if mask.shape != (h, w):
        mask = resize_mask_to(mask, (h, w))
    return mask


def main():
    args = build_parser().parse_args()
    device = 'cuda'
    pie_root = args.pie_root
    mapping_path = osp.join(pie_root, 'mapping_file.json')
    image_root = osp.join(pie_root, 'annotation_images')
    mask_root = osp.join(pie_root, 'masks')
    if not osp.exists(mapping_path):
        raise FileNotFoundError(f'missing {mapping_path}')
    os.makedirs(args.out_dir, exist_ok=True)

    mapping = json.loads(open(mapping_path).read())
    items = list(mapping.items())
    wanted = [x.strip() for x in str(args.ids).split(',') if x.strip()]
    if wanted:
        wanted_set = set(wanted)
        items = [(cid, r) for cid, r in items if str(cid) in wanted_set]
    if args.start and args.start > 0:
        items = items[int(args.start):]
    if args.limit is not None and int(args.limit) >= 0:
        items = items[:int(args.limit)]
    print(f'[pie_ca_diff_mask] cases={len(items)} scale={args.scale} '
          f'layers={args.layer_start}-{args.layer_end} (inclusive, 0-based) '
          f'q={args.quantile} smooth={args.smooth} signal={args.signal} '
          f'multiscale={args.multiscale} coarse={args.coarse_scales} '
          f'coarse_w={args.coarse_weight} roi=given_mask', flush=True)

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)

    coarse_labels = _parse_int_list(args.coarse_scales, (4, 5, 6))
    special_ids = sorted(set(int(x) for x in getattr(text_tokenizer, 'all_special_ids', [0, 1, 2])))
    n_total = len(items)
    n_ok, n_fail, n_skip = 0, 0, 0

    for pos, (case_id, row) in enumerate(items, 1):
        case_id = str(case_id)
        rec_dir = osp.join(args.out_dir, case_id)
        diff_path = osp.join(rec_dir, 'attention_diff.png')
        overlay_path = osp.join(rec_dir, 'src_with_mask.png')
        if (not args.overwrite) and osp.exists(diff_path) and osp.exists(overlay_path):
            n_skip += 1
            continue
        t0 = time.time()
        try:
            image_path = osp.join(image_root, row['image_path'])
            pil_img = Image.open(image_path).convert('RGB')
            src_np = np.asarray(pil_img)
            H, W = src_np.shape[:2]
            roi = _load_given_mask(osp.join(mask_root, f'{case_id}.png'),
                                   row.get('mask'), (H, W))
            if not roi.any():
                print(f'[{pos}/{n_total}] {case_id} skip: empty given mask', flush=True)
                n_skip += 1
                continue

            source_prompt = strip_edit_brackets(row.get('original_prompt', ''))
            target_prompt = strip_edit_brackets(row.get('editing_prompt', ''))
            if not source_prompt:
                source_prompt = target_prompt

            h_div_w = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - H / W))]
            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w][args.pn]['pixel']
            scale_schedule = [(1, h, w) for (_, h, w) in
                              dynamic_resolution_h_w[h_div_w][args.pn]['scales']]
            vae_scale_schedule = ([(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
                                  if args.apply_spatial_patchify else scale_schedule)
            n_scales = len(scale_schedule)
            fine_si = int(args.scale) - 1
            if fine_si < 0 or fine_si >= n_scales:
                fine_si = n_scales - 1
            selected_si = {fine_si}
            if args.multiscale:
                for s in coarse_labels:
                    si = int(s) - 1
                    if 0 <= si < n_scales and si != fine_si:
                        selected_si.add(si)
            selected_si = sorted(selected_si)

            src_ids = _token_ids(text_tokenizer, source_prompt)
            tgt_ids = _token_ids(text_tokenizer, target_prompt)
            src_token_texts = text_tokenizer.convert_ids_to_tokens(src_ids)
            tgt_token_texts = text_tokenizer.convert_ids_to_tokens(tgt_ids)
            layer_end_excl = (int(args.layer_end) + 1
                              if int(args.layer_end) >= int(args.layer_start) else 0)

            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                tgt_text_cond = _encode_prompt_quiet(text_tokenizer, text_encoder, target_prompt)
                src_text_cond = _encode_prompt_quiet(text_tokenizer, text_encoder, source_prompt)
                diff_out = cross_attention_diff_masks(
                    infinity, vae, scale_schedule, vae_scale_schedule, src_bits,
                    src_text_cond, tgt_text_cond,
                    src_token_ids=src_ids, tgt_token_ids=tgt_ids,
                    selected_si=selected_si,
                    layer_start=int(args.layer_start), layer_end=layer_end_excl,
                    quantile=float(args.quantile), token_mode=args.token_mode,
                    special_ids=special_ids,
                    src_token_texts=src_token_texts, tgt_token_texts=tgt_token_texts,
                    smooth_sigma=float(args.smooth),
                    signal=args.signal, fuse_weight=float(args.fuse_weight),
                )

            if fine_si not in diff_out['ca_diffs']:
                raise RuntimeError(f'missing scale {fine_si + 1} diff map')
            fine_components = {
                'ca': resize_map_2d(diff_out['ca_diffs'][fine_si], (H, W)),
                'drop': resize_map_2d(diff_out['drop_diffs'][fine_si], (H, W)),
            }
            coarse_components = []
            if args.multiscale:
                for s in coarse_labels:
                    si = int(s) - 1
                    if si == fine_si or si not in diff_out['ca_diffs']:
                        continue
                    coarse_components.append({
                        'ca': resize_map_2d(diff_out['ca_diffs'][si], (H, W)),
                        'drop': resize_map_2d(diff_out['drop_diffs'][si], (H, W)),
                    })
            score_norm, _, _ = fuse_signal_and_scales(
                fine_components, coarse_components, roi, signal=args.signal,
                fuse_weight=float(args.fuse_weight), coarse_weight=float(args.coarse_weight),
                multiscale=bool(args.multiscale))
            out_mask = threshold_inside_roi(score_norm, roi, quantile=float(args.quantile))

            diff_rgb = colorize_diff_inside_roi(score_norm, roi)
            overlay_rgb = overlay_mask_on_source(src_np, out_mask)
            os.makedirs(rec_dir, exist_ok=True)
            Image.fromarray(diff_rgb).save(diff_path)
            Image.fromarray(overlay_rgb).save(overlay_path)

            n_ok += 1
            print(f'[{pos}/{n_total}] {case_id} ok | mask_in={roi.mean():.4f} '
                  f'mask_out={out_mask.mean():.4f} '
                  f'({out_mask.sum() / max(int(roi.sum()), 1):.3f} of given) '
                  f'corr={int(roi.sum())} sel={int(out_mask.sum())} '
                  f'{time.time() - t0:.1f}s', flush=True)
        except Exception as exc:
            n_fail += 1
            print(f'[{pos}/{n_total}] {case_id} FAILED: {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc()
            continue

    print(f'[pie_ca_diff_mask] done: ok={n_ok} skip={n_skip} fail={n_fail}', flush=True)


if __name__ == '__main__':
    main()
