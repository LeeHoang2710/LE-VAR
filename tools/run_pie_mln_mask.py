"""MLN Cross-Attention-Driven Masking on Infinity for PIE-Bench (all 700 cases).

Two mask-extraction scale modes, aligned with the official MLN implementation
(AmirMaEl/MLN):

  --scale_mode last_scale   (default)
      Fix the source image prefix through the scale before the final scale, run
      the final scale with source prompt and target prompt on the same source
      prefix, and compare raw per-prompt-token cross-attention maps. This is the
      official MLN `edit_mask` / `word_attention` construction, adapted to
      Infinity-2B.

  --scale_mode from_scale7
      Fix source token maps for 1-based scales 1..6, regenerate scales 7..13
      autoregressively in two separate passes (source prompt and target prompt),
      and compare final-scale cross-attention maps from those two regenerated
      prefixes.

Shared settings:
  - layers 3..15 inclusive (0-based blocks, 13 blocks of 32)
  - raw block/head-averaged cross-attention maps
  - MLN word filtering (special tokens + stopwords) and zero-padded word order
  - D = abs(pad(A_src) - pad(A_tgt)); D=(D/max).mean(words); D=D/max
  - q=0.90 threshold computed INSIDE the given PIE-Bench edit mask
  - exactly two output files per case:
        attention_diff.png    heatmap inside the given mask (black outside)
        src_with_mask.png     source image + red/yellow output mask overlay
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
from infinity.models.mln_mask import MLNMaskConfig, extract_last_scale_attention
from infinity.models.pie_mask_utils import (
    build_mln_diff_map, colorize_diff_inside_roi, decode_rle_mask,
    minmax_normalize_inside, overlay_mask_on_source, resize_map_2d,
    resize_mask_to, strip_edit_brackets, threshold_inside_roi,
)


def build_parser():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--pie_root', default='data/PIE_Bench')
    parser.add_argument('--out_dir', default='outputs/pie_mln_mask')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=-1,
                        help='number of cases to process (-1 = all 700)')
    parser.add_argument('--ids', type=str, default='',
                        help='optional comma-separated PIE case ids')
    parser.add_argument('--overwrite', type=int, default=0)
    parser.add_argument('--scale_mode', choices=['last_scale', 'from_scale7'],
                        default='last_scale',
                        help='mask extraction mode: official MLN last scale, or regenerate from scale 7')
    parser.add_argument('--regen_start', type=int, default=7,
                        help='1-based first generated scale for from_scale7 mode')
    parser.add_argument('--layer_start', type=int, default=3,
                        help='first transformer block (0-based, inclusive)')
    parser.add_argument('--layer_end', type=int, default=15,
                        help='last transformer block (0-based, inclusive): layers 3..15')
    parser.add_argument('--quantile', type=float, default=0.90,
                        help='q for thresholding D inside the given PIE mask')
    parser.add_argument('--regen_tau', type=float, default=0.5)
    parser.add_argument('--regen_top_k', type=int, default=900)
    parser.add_argument('--regen_top_p', type=float, default=0.97)
    parser.add_argument('--regen_seed', type=int, default=0)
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
    tokens = tokenizer(text=[prompt], max_length=512, padding='max_length',
                       truncation=True, return_tensors='pt')
    input_ids = tokens.input_ids.cuda(non_blocking=True)
    mask = tokens.attention_mask.cuda(non_blocking=True)
    features = encoder(input_ids=input_ids, attention_mask=mask)['last_hidden_state'].float()
    lens = mask.sum(dim=-1).tolist()
    cu_seqlens_k = torch.nn.functional.pad(
        mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    ltext = max(lens)
    kv_compact = [feat_i[:len_i] for len_i, feat_i in zip(lens, features.unbind(0))]
    return (torch.cat(kv_compact, dim=0), lens, cu_seqlens_k, ltext)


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
        ws = set(wanted)
        items = [(cid, r) for cid, r in items if str(cid) in ws]
    if args.start and args.start > 0:
        items = items[int(args.start):]
    if args.limit is not None and int(args.limit) >= 0:
        items = items[:int(args.limit)]
    print(f'[pie_mln_mask] cases={len(items)} mode={args.scale_mode} '
          f'layers={args.layer_start}..{args.layer_end} (inclusive) '
          f'q={args.quantile} regen_start={args.regen_start} '
          f'roi=given_pie_mask', flush=True)

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    special_ids = sorted(set(int(x) for x in getattr(text_tokenizer, 'all_special_ids', [0, 1, 2])))
    mcfg = MLNMaskConfig(
        mode=args.scale_mode, regen_start=int(args.regen_start),
        layer_start=int(args.layer_start), layer_end=int(args.layer_end),
        regen_tau=float(args.regen_tau), regen_top_k=int(args.regen_top_k),
        regen_top_p=float(args.regen_top_p), regen_seed=int(args.regen_seed),
    )

    n_total = len(items)
    n_ok = n_skip = n_fail = 0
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
            pil_img = Image.open(osp.join(image_root, row['image_path'])).convert('RGB')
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

            src_ids = _token_ids(text_tokenizer, source_prompt)
            tgt_ids = _token_ids(text_tokenizer, target_prompt)
            src_texts = text_tokenizer.convert_ids_to_tokens(src_ids)
            tgt_texts = text_tokenizer.convert_ids_to_tokens(tgt_ids)

            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                src_cond = _encode_prompt_quiet(text_tokenizer, text_encoder, source_prompt)
                tgt_cond = _encode_prompt_quiet(text_tokenizer, text_encoder, target_prompt)
                attn = extract_last_scale_attention(
                    infinity, vae, scale_schedule, vae_scale_schedule, src_bits,
                    src_cond, tgt_cond, mcfg)

            diff_map, info = build_mln_diff_map(
                attn['attn_src'], attn['attn_tgt'],
                src_ids, src_texts, tgt_ids, tgt_texts,
                special_ids=special_ids,
                grid_hw=(attn['grid_h'], attn['grid_w']))
            diff_pix = resize_map_2d(diff_map, (H, W))
            score_norm, _, _ = minmax_normalize_inside(diff_pix, roi)
            out_mask = threshold_inside_roi(score_norm, roi, quantile=float(args.quantile))

            diff_rgb = colorize_diff_inside_roi(score_norm, roi)
            overlay_rgb = overlay_mask_on_source(src_np, out_mask)
            os.makedirs(rec_dir, exist_ok=True)
            Image.fromarray(diff_rgb).save(diff_path)
            Image.fromarray(overlay_rgb).save(overlay_path)

            n_ok += 1
            print(f'[{pos}/{n_total}] {case_id} ok | mode={attn["mode"]} '
                  f'read_scale={attn["read_scale"]} layers_captured={attn["layers_captured"]} '
                  f'words={info["n_words"]} mask_in={roi.mean():.4f} '
                  f'mask_out={out_mask.mean():.4f} '
                  f'({out_mask.sum() / max(int(roi.sum()), 1):.3f} of given) '
                  f'{time.time() - t0:.1f}s', flush=True)
        except Exception as exc:
            n_fail += 1
            print(f'[{pos}/{n_total}] {case_id} FAILED: {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc()
            continue

    print(f'[pie_mln_mask] done: ok={n_ok} skip={n_skip} fail={n_fail}', flush=True)


if __name__ == '__main__':
    main()
