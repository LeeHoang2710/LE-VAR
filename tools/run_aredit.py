"""AREdit reproduction runner adapted to CPAM inputs: source image + source mask + target prompt.

Implements the AREdit pipeline (Training-Free Text-Guided Image Editing with Visual Autoregressive
Model): source cache pass with source prompt, reuse first gamma scales from source bits, per-position
per-bit probability-drop mask M_k = (P_src[R_k] - P_tgt[R_k]) > tau, bit reassembly, and optional
prompt-aligned cross-attention control at early scales.

Usage:
    VARIANTS=... is not needed; see scripts/aredit_repro.sh
"""
import argparse
import csv
import html
import json
import os
import os.path as osp
import sys
import traceback

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer,
                          encode_prompt, transform)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import load_cpam_mask, transform_mask, dilate_mask, find_object_token_ids
from infinity.models.aredit_editor import (AREditConfig, CADiffConfig, aredit_edit, adaptive_aredit_edit,
                                           ca_diff_edit, cross_attention_diff_masks,
                                           multiscale_fuse_maps, derive_neutral_source_prompt)
from run_cpam_edit import (select_records, save_png, mask_png, mask_overlay, hstack, heat, save_trajectory)


def build_parser():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument('--data_root', type=str, default='data/CPAM/datasets/final_dataset_IMBA')
    parser.add_argument('--data_file', type=str, default='data.json')
    parser.add_argument('--out_dir', type=str, default='outputs/aredit_repro')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=-1)
    parser.add_argument('--per_image', type=int, default=0)
    parser.add_argument('--names', type=str, default='')
    parser.add_argument('--retain_filter', type=str, default='', choices=['', 'true', 'false'])
    parser.add_argument('--object_filter', type=str, default='', choices=['', 'foreground', 'background', 'object'])
    parser.add_argument('--sample_mix', type=str, default='')
    # AREdit
    parser.add_argument('--aredit_gamma', type=int, default=3,
                        help='number of initial scales reused exactly from source bits (paper default 3)')
    parser.add_argument('--aredit_tau_drop', type=float, default=0.2,
                        help='probability-drop threshold tau (paper default 0.2; attention-control mode 0.1)')
    parser.add_argument('--aredit_mask_mode', type=str, default='bound', choices=['bound', 'given', 'none'],
                        help="spatial gate multiplying AREdit mask: dilated source mask, raw input mask, or none")
    parser.add_argument('--aredit_mask_bound', type=float, default=0.3,
                        help="dilation scale for mask_mode='bound' (kernel = scale * sqrt(mask area))")
    parser.add_argument('--attention_control', type=int, default=0, choices=[0, 1],
                        help='AREdit attention control: reuse cached source cross-attn maps for aligned prompt tokens')
    parser.add_argument('--attention_control_max_res', type=int, default=16,
                        help='apply attention control only when max(grid h,w) <= this (paper: resolution <= 16)')
    parser.add_argument('--source_prompt', type=str, default='',
                        help='explicit source prompt (empty = derive neutral prompt or use mode)')
    parser.add_argument('--source_prompt_mode', type=str, default='null',
                        choices=['null', 'neutral', 'target'],
                        help="null (default): IMBA-only source cache under Infinity null prompt; "
                             "neutral: derive from object_prompt; target: reuse target prompt")
    parser.add_argument('--source_prompt_file', type=str, default='',
                        help='JSON file with per-image or per-record source prompts '
                             '(e.g. docs/source_prompts_imba42.json); overrides source_prompt_mode')
    parser.add_argument('--mask_dilate', type=float, default=0.0,
                        help='optional pre-dilation of input mask (CPAM runner uses 0.1; AREdit default 0)')
    parser.add_argument('--top_k', type=int, default=900)
    parser.add_argument('--top_p', type=float, default=0.97)
    parser.add_argument('--trajectory', type=int, default=1, choices=[0, 1])
    parser.add_argument('--overwrite', type=int, default=0, choices=[0, 1])
    # ---- adaptive retain=true pipeline (source image + mask + target prompt)
    parser.add_argument('--edit_pipeline', type=str, default='standard',
                        choices=['standard', 'adaptive', 'ca_diff', 'ca_diff_mask'],
                        help='standard: original AREdit reproduction; adaptive: retain=true scale3/4 + cell mask '
                             'pipeline; ca_diff: cross-attention-difference mask (MLN-style) + AREdit reassembly; '
                             'ca_diff_mask: mask-only cross-attention-difference visualization (no image edit)')
    parser.add_argument('--ref_conditioning', type=str, default='null', choices=['null', 'mask'],
                        help='reference pass conditioning: null prompt or masked source-image tokens')
    parser.add_argument('--ref_mask_scale', type=int, default=6,
                        help='1-based scale whose masked source tokens condition the mask reference pass')
    parser.add_argument('--ref_mask_alpha', type=float, default=0.5,
                        help='pooled image token blend weight in cond_src = alpha*img + (1-alpha)*null')
    parser.add_argument('--ref_mask_thresh', type=float, default=0.25,
                        help='select image reference token when its mask area fraction exceeds this')
    parser.add_argument('--ref_mask_max_tokens', type=int, default=128)
    parser.add_argument('--approach', type=int, default=2, choices=[1, 2],
                        help='1: decide scale3 keep/edit; 2: scale3 source-dominant + larger scale4 flips')
    parser.add_argument('--approach1_s3_thresh', type=float, default=0.20)
    parser.add_argument('--approach1_force', type=str, default='auto', choices=['auto', 'edit', 'keep'])
    parser.add_argument('--approach2_s3_budget', type=float, default=0.15)
    parser.add_argument('--approach2_s4_budget', type=float, default=0.70)
    parser.add_argument('--approach2_flip_tau', type=float, default=0.05,
                        help='relaxed AREdit drop threshold for approach-2 scale 4 only')
    parser.add_argument('--mask_schedule', type=str, default='1.0,0.6,0.3',
                        help='mask-change weights A,B,C (A>B>C); from scale3 A,B,C,C / from scale4 A,B,C')
    parser.add_argument('--mask_thresh_add', type=float, default=0.55)
    parser.add_argument('--mask_thresh_keep', type=float, default=0.42)
    parser.add_argument('--mask_thresh_remove', type=float, default=0.30)
    parser.add_argument('--mask_persist', type=int, default=2)
    parser.add_argument('--mask_freeze_scale', type=int, default=6)
    parser.add_argument('--mask_signal_mode', type=str, default='target_conf', choices=['target_conf', 'all3'],
                        help='target_conf: mask uses only p_tgt[source_bit]; all3: CA+conf+flip signals')
    parser.add_argument('--mask_signal_weights', type=str, default='0,1,0',
                        help='all3 mode weights for CA,target-confidence,confident-flip signals')
    parser.add_argument('--mask_ca_layer_start', type=int, default=8)
    parser.add_argument('--mask_ca_layer_end', type=int, default=24)
    parser.add_argument('--mask_ca_mode', type=str, default='token', choices=['token', 'sum'])
    parser.add_argument('--adaptive_ca_tokens', type=str, default='action',
                        choices=['action', 'content', 'object', 'all'],
                        help='target prompt tokens used for the CA mask signal')
    # ---- cross-attention-difference mask experiment (MLN-style, Infinity backbone)
    parser.add_argument('--ca_diff_scales', type=str, default='13',
                        help="1-based scales whose source-vs-target CA differences are recorded "
                             "(comma list, or 'all'; default 13 = last scale)")
    parser.add_argument('--ca_diff_layer_start', type=int, default=0,
                        help='first 0-based Infinity block used for CA difference (default 0)')
    parser.add_argument('--ca_diff_layer_end', type=int, default=0,
                        help='exclusive 0-based Infinity block end (default 0 = all 32 layers)')
    parser.add_argument('--ca_diff_quantile', type=float, default=0.90,
                        help='threshold quantile on normalized CA-diff map (default 0.90 -> top ~10%%)')
    parser.add_argument('--ca_diff_smooth', type=float, default=1.5,
                        help='Gaussian blur sigma (token cells) applied to D before thresholding; 0=off')
    parser.add_argument('--ca_diff_signal', type=str, default='fused',
                        choices=['ca', 'drop', 'fused'],
                        help='mask signal: ca=cross-attention diff, drop=bit-confidence drop, '
                             'fused=w*CA+(1-w)*drop (default fused)')
    parser.add_argument('--ca_diff_fuse_weight', type=float, default=0.5,
                        help='weight of normalized CA-diff in fused signal (default 0.5)')
    parser.add_argument('--ca_diff_multiscale', type=int, default=1, choices=[0, 1],
                        help='if 1 (default), fuse continuous coarse-scale maps into the scale-13 mask')
    parser.add_argument('--ca_diff_coarse_scales', type=str, default='4,5,6',
                        help='1-based coarse scales for continuous multi-scale fusion (default 4,5,6)')
    parser.add_argument('--ca_diff_coarse_weight', type=float, default=0.6,
                        help='weight of upsampled coarse map in multi-scale fusion (default 0.6)')
    parser.add_argument('--ca_diff_token_mode', type=str, default='all',
                        choices=['all', 'shared', 'unmatched'],
                        help='prompt tokens included in the CA difference (aligned shared/unmatched/all)')
    parser.add_argument('--ca_diff_edit_mask_scale', type=int, default=13,
                        help='1-based scale whose CA-diff mask is resized to all edit scales; 0=per-scale')
    parser.add_argument('--ca_diff_mask_combine', type=str, default='none',
                        choices=['none', 'given', 'bound'],
                        help='combine CA-diff mask with input mask: none (paper-like), given, or dilated bound')
    parser.add_argument('--ca_diff_drop_gate', type=int, default=1, choices=[0, 1],
                        help='if 1 (default), flip bits only when AREdit drop passes the drop gate inside CA-diff mask')
    parser.add_argument('--ca_diff_drop_mode', type=str, default='auto',
                        choices=['auto', 'abs', 'relative'],
                        help='auto: min(AREDIT_TAU, drop quantile inside mask); abs: AREdit tau; relative: drop quantile')
    parser.add_argument('--ca_diff_drop_quantile', type=float, default=0.8,
                        help='top-(1-q) highest-drop bits inside mask kept for auto/relative drop mode (default 0.8)')
    return parser


def _token_ids(tokenizer, text):
    enc = tokenizer(text=text, add_special_tokens=True, truncation=True, max_length=512)
    ids = enc['input_ids']
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    # some tokenizers return nested [ids]; flatten one level
    if ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [int(x) for x in ids]


def _parse_cfg(spec):
    vals = [float(x) for x in str(spec).split(',') if x.strip() != '']
    if not vals:
        return 4.0
    return vals[0] if len(vals) == 1 else vals


def _parse_floats(spec, default):
    vals = [float(x) for x in str(spec).split(',') if x.strip() != '']
    if len(vals) != len(default):
        return list(default)
    return vals


def _load_source_prompt_file(path):
    """Load source prompts from JSON or CSV.

    JSON: {'by_image': {...}, 'records': [{idx,img_name,source_prompt}]}, or plain dict
    img_name/str(idx) -> prompt. CSV: columns idx,img_name,source_prompt,target_prompt,...
    """
    if not path:
        return {}, {}
    if str(path).lower().endswith('.csv'):
        by_image, by_idx = {}, {}
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                p = (row.get('source_prompt') or row.get('src_prompt') or '').strip()
                if not p:
                    continue
                img = (row.get('img_name') or row.get('image') or '').strip()
                if img:
                    by_image[img] = p
                idx = (row.get('idx') or row.get('index') or '').strip()
                if idx:
                    by_idx[str(int(idx)) if idx.lstrip('-').isdigit() else idx] = p
        return by_image, by_idx
    with open(path) as f:
        obj = json.load(f)
    by_image, by_idx = {}, {}
    if isinstance(obj, list):
        for r in obj:
            p = r.get('source_prompt')
            if p:
                if r.get('img_name') is not None:
                    by_image[str(r['img_name'])] = p
                if r.get('idx') is not None:
                    by_idx[str(r['idx'])] = p
        return by_image, by_idx
    if isinstance(obj, dict):
        if isinstance(obj.get('by_image'), dict):
            by_image = {str(k): str(v) for k, v in obj['by_image'].items() if v}
        for r in obj.get('records') or []:
            p = r.get('source_prompt')
            if p:
                if r.get('img_name') is not None:
                    by_image[str(r['img_name'])] = p
                if r.get('idx') is not None:
                    by_idx[str(r['idx'])] = p
        for k, v in obj.items():
            if k in ('description', 'by_image', 'records') or not isinstance(v, str):
                continue
            if str(k).lstrip('-').isdigit():
                by_idx[str(k)] = v
            else:
                by_image[str(k)] = v
    return by_image, by_idx


# ---------------------------------------------------------------------------------------------------------------------
# CA-diff mask plotting helpers
# ---------------------------------------------------------------------------------------------------------------------
def _render_font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    for base in ('/usr/share/fonts/truetype/dejavu', '/usr/share/fonts/truetype'):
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


def _fit_text(draw, text, font, max_width):
    text = str(text)
    if draw.textlength(text, font=font) <= max_width:
        return text
    text = text.rstrip()
    while len(text) > 4 and draw.textlength(text + '...', font=font) > max_width:
        text = text[:-1]
    return text.rstrip() + '...'


def _gray_tile(a, size, label):
    a = np.asarray(a, dtype=np.float32)
    lo, hi = (float(a.min()), float(a.max())) if a.size else (0.0, 0.0)
    norm = (a - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(a)
    g = (np.clip(norm, 0, 1) * 255).astype(np.uint8)
    rgb = np.stack([g, g, g], -1)
    im = Image.fromarray(rgb).resize((size, size), Image.NEAREST)
    draw = ImageDraw.Draw(im)
    f = _render_font(12, bold=True)
    draw.rectangle([0, 0, size, 18], fill=(0, 0, 0))
    draw.text((4, 2), _fit_text(draw, label, f, size - 8), font=f, fill=(255, 255, 255))
    return np.array(im)


def _binary_mask_tile(mask, size, label):
    m = (np.asarray(mask) > 0.5).astype(np.uint8) * 255
    rgb = np.stack([m, m, m], -1)
    im = Image.fromarray(rgb).resize((size, size), Image.NEAREST)
    draw = ImageDraw.Draw(im)
    f = _render_font(12, bold=True)
    draw.rectangle([0, 0, size, 18], fill=(0, 0, 0))
    draw.text((4, 2), _fit_text(draw, label, f, size - 8), font=f, fill=(255, 255, 255))
    return np.array(im)


def _dilate_bool(mask, radius=1):
    m = np.asarray(mask, dtype=bool)
    for _ in range(max(0, int(radius))):
        p = np.pad(m, 1, mode='edge')
        m = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:])
    return m


def _mask_boundary(mask):
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.zeros_like(m)
    p = np.pad(m, 1, mode='edge')
    interior = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & (~interior)


def _overlay_mask_np(src, mask_pix, color=(255, 55, 55), alpha=0.42, outline=(255, 235, 0)):
    m = np.asarray(mask_pix) > 0.5
    out = src.astype(np.float32).copy()
    if m.any():
        out[m] = out[m] * (1.0 - alpha) + np.array(color, dtype=np.float32) * alpha
        edge = _dilate_bool(_mask_boundary(m), 1)
        out[edge] = np.array(outline, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _fit_square(img, size):
    im = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    w, h = im.size
    scale = min(float(size) / max(w, 1), float(size) / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new('RGB', (size, size), (255, 255, 255))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return np.array(canvas)


def _write_mask_on_source(path, src_np, mask_pix, idx, source_prompt, target_prompt,
                          scale_label, layer_label, q, mask_area):
    """Labeled source image with the CA-diff edited mask overlayed (red fill / yellow contour)."""
    size = 640
    overlay = _fit_square(_overlay_mask_np(src_np, mask_pix), size)
    width, header_h, footer_h = size + 40, 108, 34
    canvas = Image.new('RGB', (width, header_h + size + footer_h), 'white')
    draw = ImageDraw.Draw(canvas)
    f_title = _render_font(18, bold=True)
    f_body = _render_font(14)
    f_meta = _render_font(13)
    draw.text((20, 6), _fit_text(
        draw, f'IMBA{idx:03d} | Cross-Attention-Driven Masking | source image + edited mask M_k',
        f_title, width - 40), font=f_title, fill=(15, 15, 15))
    draw.text((20, 32), _fit_text(draw, f'Source prompt: {source_prompt}', f_body, width - 40),
              font=f_body, fill=(20, 80, 120))
    draw.text((20, 54), _fit_text(draw, f'Target prompt: {target_prompt}', f_body, width - 40),
              font=f_body, fill=(160, 55, 20))
    draw.text((20, 78), _fit_text(
        draw, f'scale {scale_label} | layers {layer_label} | threshold q={q:.2f} '
              f'| edited mask area={mask_area:.1%}', f_meta, width - 40),
        font=f_meta, fill=(55, 55, 55))
    canvas.paste(Image.fromarray(overlay), (20, header_h))
    # legend box inside the image
    lx, ly = 30, header_h + size - 30
    draw.rectangle([lx, ly, lx + 330, ly + 22], fill=(20, 20, 20))
    draw.text((lx + 5, ly + 3), 'red fill + yellow contour = edited mask M_k',
              font=_render_font(12), fill=(255, 255, 255))
    draw.text((20, header_h + size + 9),
              f'Threshold follows paper Eq. 8: M = 1[D > Quantile(D, q)], q={q:.2f} '
              f'(cells above the {q * 100:.0f}th percentile).',
              font=_render_font(12), fill=(70, 70, 70))
    canvas.save(path)


def _write_signal_comparison(path, src_np, masks_pix, idx, source_prompt, target_prompt,
                             scale_label, layer_label, q, smooth_sigma, signal_label):
    """Side-by-side source overlays for CA-diff, bit-drop, and fused masks."""
    items = [('ca', 'CA-diff only'), ('drop', 'Bit-drop only'),
             ('fused', f'Fused ({signal_label})')]
    items = [(k, name) for k, name in items if masks_pix.get(k) is not None]
    if not items:
        return
    panel, header_h, label_h, pad = 320, 92, 24, 14
    W = pad + len(items) * (panel + pad)
    H = header_h + label_h + panel + 24
    canvas = Image.new('RGB', (W, H), 'white')
    draw = ImageDraw.Draw(canvas)
    f_title = _render_font(17, bold=True)
    f_body = _render_font(13)
    f_meta = _render_font(12)
    f_label = _render_font(13, bold=True)
    draw.text((pad, 5), _fit_text(
        draw, f'IMBA{idx:03d} | Signal comparison: CA-diff vs bit-drop vs fused',
        f_title, W - 2 * pad), font=f_title, fill=(15, 15, 15))
    draw.text((pad, 30), _fit_text(draw, f'Source prompt: {source_prompt}', f_body, W - 2 * pad),
              font=f_body, fill=(20, 80, 120))
    draw.text((pad, 50), _fit_text(draw, f'Target prompt: {target_prompt}', f_body, W - 2 * pad),
              font=f_body, fill=(160, 55, 20))
    draw.text((pad, 70), _fit_text(
        draw, f'scale {scale_label} | layers {layer_label} | q={q:.2f} | '
              f'smooth sigma={smooth_sigma:g} | {signal_label}', f_meta, W - 2 * pad),
        font=f_meta, fill=(55, 55, 55))
    for i, (key, name) in enumerate(items):
        m = masks_pix[key]
        x = pad + i * (panel + pad)
        draw.text((x + 2, header_h + 2), f'{name} | area={float(m.mean()):.1%}',
                  font=f_label, fill=(25, 25, 25))
        ov = _fit_square(_overlay_mask_np(src_np, m), panel)
        canvas.paste(Image.fromarray(ov), (x, header_h + label_h))
    canvas.save(path)


def _write_ca_diff_figure(path, src_np, mask_pix, attn_src, attn_tgt, diff_norm, mask_grid,
                          idx, source_prompt, target_prompt, scale_label, layer_label, q, mask_area,
                          a_src_label='A^s_k  source prompt attention',
                          a_tgt_label='A^t_k  target prompt attention',
                          smooth_sigma=0.0, signal_label='CA diff'):
    """Paper-style figure: source + mask overlay, A_s, A_t, D_k, M_k."""
    W, H = 1380, 820
    canvas = Image.new('RGB', (W, H), 'white')
    draw = ImageDraw.Draw(canvas)
    f_title = _render_font(17, bold=True)
    f_body = _render_font(14)
    f_meta = _render_font(13)
    draw.text((20, 6), _fit_text(
        draw, f'IMBA{idx:03d} | Cross-Attention-Driven Masking on Infinity-2B', f_title, W - 40),
        font=f_title, fill=(15, 15, 15))
    draw.text((20, 32), _fit_text(draw, f'Source prompt t_s: {source_prompt}', f_body, W - 40),
              font=f_body, fill=(20, 80, 120))
    draw.text((20, 54), _fit_text(draw, f'Target prompt t_t: {target_prompt}', f_body, W - 40),
              font=f_body, fill=(160, 55, 20))
    draw.text((20, 78), _fit_text(
        draw, f'scale {scale_label} (last) | layers {layer_label} | threshold q={q:.2f} '
              f'| smooth sigma={smooth_sigma:g} | signal={signal_label} '
              f'| M = 1[D > Quantile(D, q)] | edited area={mask_area:.1%}',
        f_meta, W - 40),
        font=f_meta, fill=(55, 55, 55))

    img_size = 360
    y_img = 150
    draw.text((20, y_img - 24), 'Source image', font=f_meta, fill=(25, 25, 25))
    draw.text((410, y_img - 24), 'Source + edited mask M_k (red fill / yellow contour)',
              font=f_meta, fill=(25, 25, 25))
    canvas.paste(Image.fromarray(_fit_square(src_np, img_size)), (20, y_img))
    canvas.paste(Image.fromarray(_fit_square(_overlay_mask_np(src_np, mask_pix), img_size)),
                 (410, y_img))
    legend_y = y_img + img_size + 18
    draw.text((20, legend_y),
              f'A^s_k: per-token normalized source-prompt attention for [{a_src_label}] '
              '(mean over selected layers/heads)', font=_render_font(12), fill=(55, 55, 55))
    draw.text((20, legend_y + 18), f'A^t_k: per-token normalized target-prompt attention for '
              f'[{a_tgt_label}] ; D_k: {signal_label}',
              font=_render_font(12), fill=(55, 55, 55))
    draw.text((20, legend_y + 36), 'M_k: binary mask (white = edit region); stop-word prompt tokens '
              'excluded; cells on the scale token grid', font=_render_font(12), fill=(55, 55, 55))

    tile = 250
    x1, x2 = 820, 1090
    y1, y2 = 150, 450
    canvas.paste(Image.fromarray(_gray_tile(attn_src, tile, f'A^s_k  {a_src_label}')),
                 (x1, y1))
    canvas.paste(Image.fromarray(_gray_tile(attn_tgt, tile, f'A^t_k  {a_tgt_label}')),
                 (x2, y1))
    canvas.paste(Image.fromarray(_gray_tile(diff_norm, tile, 'D_k = |A^s_k - A^t_k| (normalized)')),
                 (x1, y2))
    canvas.paste(Image.fromarray(_binary_mask_tile(mask_grid, tile, f'M_k  q={int(round(q * 100))}%')),
                 (x2, y2))
    canvas.save(path)


def _write_mask_overviews(out_dir):
    """Build overview_masks.png and overview_masks.html from ca_diff_mask rows in results.jsonl."""
    rp = osp.join(out_dir, 'results.jsonl')
    if not osp.exists(rp):
        return
    by_key = {}
    with open(rp) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get('edit_pipeline') != 'ca_diff_mask':
                continue
            overlay = row.get('mask_overlay')
            if not overlay or not osp.exists(overlay):
                continue
            by_key[(int(row.get('idx', 0)), str(row.get('img_name', '')))] = row
    rows = [by_key[k] for k in sorted(by_key.keys())]
    if not rows:
        return
    # contact sheet: 7 columns, each tile 256 wide
    cols, tw = 7, 256
    tiles = []
    for row in rows:
        im = Image.open(row['mask_overlay']).convert('RGB')
        th = max(1, int(round(im.height * tw / im.width)))
        tiles.append(np.array(im.resize((tw, th), Image.LANCZOS)))
    nrows = int(np.ceil(len(tiles) / cols))
    row_h = [max(tiles[r * cols + c].shape[0] for c in range(cols) if r * cols + c < len(tiles))
             for r in range(nrows)]
    canvas = Image.new('RGB', (cols * tw + (cols + 1) * 8, sum(row_h) + (nrows + 1) * 8), 'white')
    y = 8
    for r in range(nrows):
        for c in range(cols):
            k = r * cols + c
            if k >= len(tiles):
                break
            canvas.paste(Image.fromarray(tiles[k]), (8 + c * (tw + 8), y))
        y += row_h[r] + 8
    canvas.save(osp.join(out_dir, 'overview_masks.png'))

    q0 = float(rows[0].get('ca_diff_quantile', 0.90))
    layer0 = str(rows[0].get('ca_diff_layer_label', '0-31'))
    lines = ['<!doctype html><html><head><meta charset="utf-8">',
             '<title>Cross-Attention-Driven Masking — 42 IMBA cases</title>',
             '<style>body{font-family:system-ui,Arial,sans-serif;margin:24px;background:#fafafa}'
             'h1{font-size:22px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));'
             'gap:18px}.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px}'
             '.card img{width:100%;height:auto;border:1px solid #eee}'
             '.meta{font-size:12px;color:#444;margin:6px 0}.src{color:#155e85}.tgt{color:#a33b16}'
             'a{font-size:12px}</style></head><body>',
             '<h1>Cross-Attention-Driven Masking — Infinity-2B, 42 IMBA cases</h1>',
             f'<p class="meta">Scale 13 | layers {layer0} | raw cross-attention difference D_k, '
             f'threshold q={q0:.2f} | source image with red mask overlay + yellow contour.</p>',
             '<div class="grid">']
    for row in rows:
        def rel(p):
            return html.escape(osp.relpath(p, out_dir).replace(os.sep, '/'))
        lines.append('<div class="card">')
        lines.append(f'<div class="meta"><b>IMBA{int(row.get("idx", 0)):03d}</b> — '
                     f'{html.escape(str(row.get("img_name", "")))} | mask area '
                     f'{float(row.get("target_mask_area", 0.0)):.1%}</div>')
        lines.append(f'<img src="{rel(row["mask_overlay"])}" alt="mask overlay">')
        lines.append(f'<div class="meta src">SRC: {html.escape(str(row.get("source_prompt", "")))}</div>')
        lines.append(f'<div class="meta tgt">TGT: {html.escape(str(row.get("target_text", "")))}</div>')
        if row.get('ca_diff_figure') and osp.exists(row['ca_diff_figure']):
            lines.append(f'<a href="{rel(row["ca_diff_figure"])}">open A_s / A_t / D_k / M_k figure</a>')
        lines.append('</div>')
    lines += ['</div></body></html>']
    with open(osp.join(out_dir, 'overview_masks.html'), 'w') as f:
        f.write('\n'.join(lines))


def main():
    args = build_parser().parse_args()
    device = 'cuda'
    os.makedirs(args.out_dir, exist_ok=True)

    sp_by_image, sp_by_idx = _load_source_prompt_file(args.source_prompt_file)
    with open(osp.join(args.data_root, args.data_file)) as f:
        records = json.load(f)
    todo = select_records(records, names=args.names, retain_filter=args.retain_filter,
                          object_filter=args.object_filter, sample_mix=args.sample_mix,
                          per_image=args.per_image, start=args.start, limit=args.limit)
    print(f'[aredit] pipeline={args.edit_pipeline} records={len(todo)} indices={[i for i, _ in todo]} '
          f'gamma={args.aredit_gamma} tau_drop={args.aredit_tau_drop} cfg={args.cfg} '
          f'mask_mode={args.aredit_mask_mode} bound={args.aredit_mask_bound} '
          f'attention_control={args.attention_control} ref_conditioning={args.ref_conditioning} '
          f'approach={args.approach}', flush=True)
    with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)

    sched = _parse_floats(args.mask_schedule, [1.0, 0.6, 0.3])
    sig_w = _parse_floats(args.mask_signal_weights, [0.0, 1.0, 0.0])
    ca_diff_scales_str = str(args.ca_diff_scales).strip()
    if ca_diff_scales_str.lower() == 'all':
        ca_diff_scale_labels = list(range(1, 14))
    else:
        try:
            ca_diff_scale_labels = tuple(int(x.strip()) for x in ca_diff_scales_str.split(',') if x.strip())
        except ValueError:
            ca_diff_scale_labels = (4, 5, 6, 13)
    def _parse_int_list(spec, default):
        try:
            vals = tuple(int(x.strip()) for x in str(spec).split(',') if x.strip())
            return vals or tuple(default)
        except Exception:
            return tuple(default)

    ca_diff_coarse_labels = _parse_int_list(args.ca_diff_coarse_scales, (4, 5, 6))
    dcfg = CADiffConfig(
        scales=tuple(ca_diff_scale_labels), layer_start=args.ca_diff_layer_start,
        layer_end=args.ca_diff_layer_end, quantile=args.ca_diff_quantile,
        smooth_sigma=args.ca_diff_smooth, signal=args.ca_diff_signal,
        fuse_weight=args.ca_diff_fuse_weight,
        multiscale=bool(args.ca_diff_multiscale),
        coarse_scales=tuple(ca_diff_coarse_labels),
        coarse_weight=args.ca_diff_coarse_weight,
        token_mode=args.ca_diff_token_mode, edit_mask_scale=args.ca_diff_edit_mask_scale,
        mask_combine=args.ca_diff_mask_combine, drop_gate=bool(args.ca_diff_drop_gate),
        drop_mode=args.ca_diff_drop_mode, drop_quantile=args.ca_diff_drop_quantile,
    )
    cfg = AREditConfig(
        gamma=args.aredit_gamma, tau_drop=args.aredit_tau_drop, cfg=_parse_cfg(args.cfg),
        tau_temp=args.tau, top_k=args.top_k, top_p=args.top_p, seed=args.seed,
        mask_mode=args.aredit_mask_mode, mask_bound=args.aredit_mask_bound,
        attention_control=bool(args.attention_control),
        attention_control_max_res=args.attention_control_max_res,
        source_prompt_mode=args.source_prompt_mode,
        ref_conditioning=args.ref_conditioning, ref_mask_scale=args.ref_mask_scale,
        ref_mask_alpha=args.ref_mask_alpha, ref_mask_thresh=args.ref_mask_thresh,
        ref_mask_max_tokens=args.ref_mask_max_tokens,
        approach=args.approach, approach1_s3_thresh=args.approach1_s3_thresh,
        approach1_force=args.approach1_force,
        approach2_s3_budget=args.approach2_s3_budget, approach2_s4_budget=args.approach2_s4_budget,
        approach2_flip_tau=args.approach2_flip_tau, mask_signal_mode=args.mask_signal_mode,
        mask_schedule_a=sched[0], mask_schedule_b=sched[1], mask_schedule_c=sched[2],
        mask_freeze_scale=args.mask_freeze_scale,
        mask_thresh_add=args.mask_thresh_add, mask_thresh_keep=args.mask_thresh_keep,
        mask_thresh_remove=args.mask_thresh_remove, mask_persist=args.mask_persist,
        mask_w_ca=sig_w[0], mask_w_conf=sig_w[1], mask_w_flip=sig_w[2],
        mask_ca_layer_start=args.mask_ca_layer_start, mask_ca_layer_end=args.mask_ca_layer_end,
        mask_ca_mode=args.mask_ca_mode,
    )

    if args.edit_pipeline in ('ca_diff', 'ca_diff_mask') and not (
            args.source_prompt or sp_by_idx or sp_by_image
            or args.source_prompt_mode in ('neutral', 'target')):
        raise ValueError(
            'PIPELINE=ca_diff/ca_diff_mask requires source prompts; pass '
            '--source_prompt_file docs/source_target_prompts_imba42.csv '
            '(or docs/source_prompts_imba42.json / --source_prompt / --source_prompt_mode neutral)')

    log_path = osp.join(args.out_dir, 'results.jsonl')
    for pos, (idx, rec) in enumerate(todo, 1):
        stem = osp.splitext(rec['img_name'])[0]
        mask_stem = rec.get('alter_mask') or stem
        kind = rec.get('object', 'foreground')
        prompt = rec['target_text']
        obj_prompt = rec.get('object_prompt')
        rec_dir = osp.join(args.out_dir, f'{idx:03d}_{stem}')
        os.makedirs(rec_dir, exist_ok=True)
        done_file = 'ca_diff_mask.png' if args.edit_pipeline == 'ca_diff_mask' else 'edited.png'
        if osp.exists(osp.join(rec_dir, done_file)) and not args.overwrite:
            print(f'  skip {rec_dir}/{done_file}')
            continue
        print(f'[{pos}/{len(todo)}] index={idx} {rec["img_name"]} | {kind} | {prompt}', flush=True)
        try:
            if args.edit_pipeline == 'adaptive':
                # adaptive pipeline uses only src image + mask + target prompt (no source prompt)
                source_prompt, source_prompt_source = None, f'ref_{args.ref_conditioning}'
            elif args.source_prompt:
                source_prompt, source_prompt_source = args.source_prompt, 'explicit'
            elif sp_by_idx.get(str(idx)) or sp_by_image.get(rec['img_name']):
                source_prompt = sp_by_idx.get(str(idx)) or sp_by_image.get(rec['img_name'])
                source_prompt_source = 'file'
            elif args.source_prompt_mode == 'target':
                source_prompt, source_prompt_source = prompt, 'target'
            elif args.source_prompt_mode == 'neutral':
                source_prompt = derive_neutral_source_prompt(prompt, obj_prompt)
                source_prompt_source = 'neutral'
            else:
                source_prompt, source_prompt_source = None, 'null'

            pil_img = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
            w0, h0 = pil_img.size
            h_div_w = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w][args.pn]['pixel']
            scale_schedule = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[h_div_w][args.pn]['scales']]
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule] \
                if args.apply_spatial_patchify else scale_schedule

            mask_np = load_cpam_mask(osp.join(args.data_root, 'masks', f'{mask_stem}.png'))
            if kind == 'background':
                mask_np = ~mask_np
            mask_np = transform_mask(mask_np, tgt_h, tgt_w)
            mask_t = torch.from_numpy(mask_np).to(device).float()
            if args.mask_dilate > 0 or kind == 'background':
                mask_t = dilate_mask(mask_t, 0.001 if kind == 'background' else args.mask_dilate)

            if args.edit_pipeline in ('ca_diff', 'ca_diff_mask') and not source_prompt:
                raise ValueError(f'{args.edit_pipeline} pipeline needs a source prompt for record {idx}')
            src_ids = _token_ids(text_tokenizer, source_prompt) if source_prompt else None
            tgt_ids = _token_ids(text_tokenizer, prompt)
            src_token_texts = text_tokenizer.convert_ids_to_tokens(src_ids) if src_ids else None
            tgt_token_texts = text_tokenizer.convert_ids_to_tokens(tgt_ids)
            cue_ids = None
            if args.edit_pipeline == 'adaptive':
                if args.adaptive_ca_tokens == 'all':
                    cue_ids = list(range(max(len(tgt_ids) - 1, 1)))
                else:
                    cue_ids = find_object_token_ids(text_tokenizer, prompt, obj_prompt,
                                                    mode=args.adaptive_ca_tokens)
                print(f'  adaptive ref={args.ref_conditioning} approach={args.approach} '
                      f'cue_tokens={len(cue_ids) if cue_ids is not None else 0}', flush=True)
            elif args.edit_pipeline in ('ca_diff', 'ca_diff_mask'):
                layer_desc = (f'[{args.ca_diff_layer_start},{args.ca_diff_layer_end})'
                              if args.ca_diff_layer_end > 0 else 'all')
                print(f'  {args.edit_pipeline} source_prompt={source_prompt!r} scales={ca_diff_scale_labels} '
                      f'layers={layer_desc} '
                      f'q={args.ca_diff_quantile} signal={args.ca_diff_signal} '
                      f'fuse_w={args.ca_diff_fuse_weight} '
                      f'multiscale={args.ca_diff_multiscale} coarse={ca_diff_coarse_labels} '
                      f'coarse_w={args.ca_diff_coarse_weight} '
                      f'mask_scale={args.ca_diff_edit_mask_scale} '
                      f'combine={args.ca_diff_mask_combine}', flush=True)
            else:
                print(f'  source_prompt={source_prompt if source_prompt else "(null prompt)"!r}', flush=True)
            diff_out = None
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                tgt_text_cond = encode_prompt(text_tokenizer, text_encoder, prompt)
                if args.edit_pipeline == 'adaptive':
                    out = adaptive_aredit_edit(infinity, vae, scale_schedule, vae_scale_schedule,
                                               src_bits, tgt_text_cond, mask_t, cfg,
                                               cue_token_ids=cue_ids, tgt_token_ids=tgt_ids)
                elif args.edit_pipeline == 'ca_diff':
                    src_text_cond = encode_prompt(text_tokenizer, text_encoder, source_prompt)
                    special_ids = sorted(set(int(x) for x in
                                             getattr(text_tokenizer, 'all_special_ids', [0, 1, 2])))
                    out = ca_diff_edit(infinity, vae, scale_schedule, vae_scale_schedule, src_bits,
                                       src_text_cond, tgt_text_cond, mask_t, cfg, dcfg,
                                       src_token_ids=src_ids, tgt_token_ids=tgt_ids,
                                       special_ids=special_ids,
                                       src_token_texts=src_token_texts, tgt_token_texts=tgt_token_texts)
                elif args.edit_pipeline == 'ca_diff_mask':
                    src_text_cond = encode_prompt(text_tokenizer, text_encoder, source_prompt)
                    special_ids = sorted(set(int(x) for x in
                                             getattr(text_tokenizer, 'all_special_ids', [0, 1, 2])))
                    selected_si = sorted({int(s) - 1 for s in ca_diff_scale_labels
                                          if 1 <= int(s) <= len(scale_schedule)})
                    if args.ca_diff_multiscale:
                        selected_si = sorted(set(selected_si) | {
                            int(s) - 1 for s in ca_diff_coarse_labels
                            if 1 <= int(s) <= len(scale_schedule)})
                    if not selected_si:
                        selected_si = [len(scale_schedule) - 1]
                    diff_out = cross_attention_diff_masks(
                        infinity, vae, scale_schedule, vae_scale_schedule, src_bits,
                        src_text_cond, tgt_text_cond, src_token_ids=src_ids, tgt_token_ids=tgt_ids,
                        selected_si=selected_si, layer_start=args.ca_diff_layer_start,
                        layer_end=args.ca_diff_layer_end, quantile=args.ca_diff_quantile,
                        token_mode=args.ca_diff_token_mode, special_ids=special_ids,
                        src_token_texts=src_token_texts, tgt_token_texts=tgt_token_texts,
                        smooth_sigma=args.ca_diff_smooth,
                        signal=args.ca_diff_signal, fuse_weight=args.ca_diff_fuse_weight)
                else:
                    src_text_cond = encode_prompt(text_tokenizer, text_encoder, source_prompt) if source_prompt else None
                    out = aredit_edit(infinity, vae, scale_schedule, vae_scale_schedule, src_bits,
                                      src_text_cond, tgt_text_cond, mask_t, cfg,
                                      src_token_ids=src_ids, tgt_token_ids=tgt_ids)

            src_np = ((inp[0] + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()

            if args.edit_pipeline == 'ca_diff_mask':
                if not diff_out or not diff_out.get('masks'):
                    raise RuntimeError('cross-attention difference produced no masks')
                mask_si = (args.ca_diff_edit_mask_scale - 1 if args.ca_diff_edit_mask_scale > 0
                           else max(diff_out['masks'].keys()))
                if mask_si not in diff_out['masks']:
                    mask_si = max(diff_out['masks'].keys())
                def _mask_grid_to_pix(mask_g):
                    mg = torch.from_numpy(np.asarray(mask_g, dtype=np.float32)).to(mask_t.device)
                    mp = F.interpolate(mg[None, None], size=(tgt_h, tgt_w), mode='bilinear',
                                       align_corners=False)[0, 0] > 0.5
                    if args.ca_diff_mask_combine == 'given':
                        mp = mp & (mask_t > 0.5)
                    elif args.ca_diff_mask_combine == 'bound':
                        mp = mp & (dilate_mask(mask_t, cfg.mask_bound).clamp(0, 1) > 0.5)
                    return mp.detach().cpu().numpy().astype(bool)

                ms_by_signal = {}
                ms_coarse_used = []
                if args.ca_diff_multiscale:
                    ms_coarse = [int(s) - 1 for s in ca_diff_coarse_labels
                                 if 1 <= int(s) <= len(scale_schedule)
                                 and (int(s) - 1) in diff_out.get('masks', {})
                                 and (int(s) - 1) != mask_si]
                    if ms_coarse:
                        for _sig in ('ca', 'drop', 'fused'):
                            try:
                                ms_by_signal[_sig] = multiscale_fuse_maps(
                                    diff_out, mask_si, ms_coarse, signal=_sig,
                                    coarse_weight=args.ca_diff_coarse_weight,
                                    quantile=args.ca_diff_quantile)
                            except Exception:
                                ms_by_signal[_sig] = None
                        ms_coarse_used = ms_coarse

                def _selected_grid(_sig):
                    _ms = ms_by_signal.get(_sig)
                    if _ms is not None and _ms.get('mask') is not None:
                        return _ms['mask']
                    return diff_out.get(f'{_sig}_masks', {}).get(mask_si)

                signal_mask_grids = {_sig: _selected_grid(_sig) for _sig in ('ca', 'drop', 'fused')}
                signal_masks_pix = {}
                for _key, _mg in signal_mask_grids.items():
                    if _mg is not None:
                        signal_masks_pix[_key] = _mask_grid_to_pix(_mg)
                if args.ca_diff_signal not in signal_masks_pix:
                    signal_masks_pix[args.ca_diff_signal] = _mask_grid_to_pix(
                        diff_out['masks'][mask_si])
                _sel_grid = signal_mask_grids.get(args.ca_diff_signal)
                mask_grid = (np.asarray(_sel_grid if _sel_grid is not None
                                        else diff_out['masks'][mask_si], dtype=bool))
                mask_pix = signal_masks_pix[args.ca_diff_signal]
                mask_area = float(mask_pix.mean())
                scale_label = str(mask_si + 1)
                signal_label = (f"fused w={args.ca_diff_fuse_weight:.2f}"
                                if args.ca_diff_signal == 'fused' else str(args.ca_diff_signal))
                if ms_by_signal:
                    signal_label += (f" multiscale coarse={','.join(str(s + 1) for s in ms_coarse_used)}"
                                     f" cw={args.ca_diff_coarse_weight:.2f}")
                meta_diff = diff_out.get('meta', {})
                l0_meta = int(meta_diff.get('layer_start', args.ca_diff_layer_start))
                l1_meta = int(meta_diff.get('layer_end', args.ca_diff_layer_end))
                layer_label = f'{l0_meta}-{max(l0_meta, l1_meta - 1)}'
                un_src_pos = [int(i) for i in meta_diff.get('unmatched_src_positions', [])]
                un_tgt_pos = [int(j) for j in meta_diff.get('unmatched_tgt_positions', [])]
                content_src_pos = [int(i) for i in meta_diff.get('content_src_positions', [])]
                content_tgt_pos = [int(j) for j in meta_diff.get('content_tgt_positions', [])]
                # for visualization prefer spatially-normalized per-token maps (token_maps),
                # falling back to raw per-token maps if needed
                vis_src_map = (diff_out.get('token_attn_src', {}).get(mask_si)
                               if diff_out.get('token_attn_src', {}).get(mask_si) is not None
                               else diff_out.get('raw_attn_src', {}).get(mask_si))
                vis_tgt_map = (diff_out.get('token_attn_tgt', {}).get(mask_si)
                               if diff_out.get('token_attn_tgt', {}).get(mask_si) is not None
                               else diff_out.get('raw_attn_tgt', {}).get(mask_si))
                raw_src_map = diff_out.get('raw_attn_src', {}).get(mask_si)
                raw_tgt_map = diff_out.get('raw_attn_tgt', {}).get(mask_si)

                def _pick_positions(preferred, fallback, n_tokens):
                    pos = [p for p in (preferred if preferred else fallback)
                           if 0 <= int(p) < int(n_tokens)]
                    if not pos:
                        pos = list(range(int(n_tokens)))
                    return pos

                def _pos_label(toks, pos, max_n=3):
                    if not toks:
                        return 'content tokens'
                    names = []
                    for p in pos:
                        if 0 <= int(p) < len(toks):
                            nm = str(toks[int(p)]).replace('\u2581', ' ').strip()
                            if nm and nm not in names:
                                names.append(nm)
                    if not names:
                        return 'content tokens'
                    return ' '.join(names[:max_n]) + (' ...' if len(names) > max_n else '')

                if vis_src_map is not None and vis_tgt_map is not None:
                    vis_src_arr = np.asarray(vis_src_map, dtype=np.float32)
                    vis_tgt_arr = np.asarray(vis_tgt_map, dtype=np.float32)
                    pos_s = _pick_positions(un_src_pos, content_src_pos, vis_src_arr.shape[0])
                    pos_t = _pick_positions(un_tgt_pos, content_tgt_pos, vis_tgt_arr.shape[0])
                    A_s = vis_src_arr[pos_s].mean(0)
                    A_t = vis_tgt_arr[pos_t].mean(0)
                    a_s_label = _pos_label(src_token_texts, pos_s)
                    a_t_label = _pos_label(tgt_token_texts, pos_t)
                else:
                    pos_s, pos_t = [], []
                    A_s = np.asarray(diff_out['attn_src'][mask_si], dtype=np.float32)
                    A_t = np.asarray(diff_out['attn_tgt'][mask_si], dtype=np.float32)
                    a_s_label, a_t_label = 'source prompt attention', 'target prompt attention'
                _ms_sel = ms_by_signal.get(args.ca_diff_signal)
                if _ms_sel is not None:
                    D_raw = np.asarray(_ms_sel['raw'], dtype=np.float32)
                    D_norm = np.asarray(_ms_sel['norm'], dtype=np.float32)
                else:
                    D_raw = np.asarray(diff_out['diffs'][mask_si], dtype=np.float32)
                    D_norm = np.asarray(diff_out['diff_norm'][mask_si], dtype=np.float32)
                save_png(osp.join(rec_dir, 'source.png'), src_np)
                save_png(osp.join(rec_dir, 'mask_input.png'), mask_png(mask_t.float().cpu().numpy()))
                save_png(osp.join(rec_dir, 'target_mask.png'), mask_png(mask_pix))
                save_png(osp.join(rec_dir, 'ca_diff_mask.png'), mask_png(mask_pix))
                save_png(osp.join(rec_dir, 'ca_diff_mask_grid.png'), mask_png(mask_grid))
                for _key, _mpix in signal_masks_pix.items():
                    save_png(osp.join(rec_dir, f'mask_{_key}.png'), mask_png(_mpix))
                comparison_path = osp.join(rec_dir, 'signal_comparison.png')
                _write_signal_comparison(
                    comparison_path, src_np, signal_masks_pix, idx, source_prompt, prompt,
                    scale_label, layer_label, float(args.ca_diff_quantile),
                    float(args.ca_diff_smooth), signal_label)

                def _map_or_empty(container, key, fallback=None):
                    val = container.get(key, fallback) if isinstance(container, dict) else fallback
                    return (np.asarray(val, dtype=np.float32) if val is not None
                            else np.zeros((0,), dtype=np.float32))

                npz_path = osp.join(rec_dir, 'ca_diff_maps.npz')
                npz_dict = {
                    f'A_src_s{scale_label}': A_s,
                    f'A_tgt_s{scale_label}': A_t,
                    f'token_attn_src_s{scale_label}': np.asarray(vis_src_map, dtype=np.float32)
                    if vis_src_map is not None else np.zeros((0,), dtype=np.float32),
                    f'token_attn_tgt_s{scale_label}': np.asarray(vis_tgt_map, dtype=np.float32)
                    if vis_tgt_map is not None else np.zeros((0,), dtype=np.float32),
                    f'raw_attn_src_s{scale_label}': np.asarray(raw_src_map, dtype=np.float32)
                    if raw_src_map is not None else np.zeros((0,), dtype=np.float32),
                    f'raw_attn_tgt_s{scale_label}': np.asarray(raw_tgt_map, dtype=np.float32)
                    if raw_tgt_map is not None else np.zeros((0,), dtype=np.float32),
                    f'ca_diff_s{scale_label}': _map_or_empty(diff_out.get('ca_diffs', {}), mask_si,
                                                             D_raw if args.ca_diff_signal == 'ca' else None),
                    f'ca_diff_norm_s{scale_label}': _map_or_empty(diff_out.get('ca_norms', {}), mask_si),
                    f'ca_diff_mask_s{scale_label}': _map_or_empty(
                        diff_out.get('ca_masks', {}), mask_si,
                        mask_grid.astype(np.float32) if args.ca_diff_signal == 'ca' else None),
                    f'drop_s{scale_label}': _map_or_empty(diff_out.get('drop_diffs', {}), mask_si),
                    f'drop_norm_s{scale_label}': _map_or_empty(diff_out.get('drop_norms', {}), mask_si),
                    f'drop_mask_s{scale_label}': _map_or_empty(diff_out.get('drop_masks', {}), mask_si),
                    f'conf_s{scale_label}': _map_or_empty(diff_out.get('conf_maps', {}), mask_si),
                    f'fused_s{scale_label}': _map_or_empty(diff_out.get('fused_diffs', {}), mask_si),
                    f'fused_norm_s{scale_label}': _map_or_empty(diff_out.get('fused_norms', {}), mask_si),
                    f'fused_mask_s{scale_label}': _map_or_empty(diff_out.get('fused_masks', {}), mask_si),
                    f'selected_diff_s{scale_label}': D_raw,
                    f'selected_diff_norm_s{scale_label}': D_norm,
                    f'selected_mask_s{scale_label}': mask_grid.astype(np.float32),
                    'mask_pixel': mask_pix.astype(np.float32),
                    'mask_input': (mask_np > 0).astype(np.float32),
                }
                for _key, _mpix in signal_masks_pix.items():
                    npz_dict[f'mask_pixel_{_key}'] = _mpix.astype(np.float32)
                for _sig, _ms in ms_by_signal.items():
                    if _ms is None:
                        continue
                    npz_dict[f'multiscale_{_sig}_s{scale_label}'] = np.asarray(
                        _ms['raw'], dtype=np.float32)
                    npz_dict[f'multiscale_{_sig}_norm_s{scale_label}'] = np.asarray(
                        _ms['norm'], dtype=np.float32)
                    npz_dict[f'multiscale_{_sig}_mask_s{scale_label}'] = np.asarray(
                        _ms['mask'], dtype=np.float32)
                    if _ms.get('coarse') is not None:
                        npz_dict[f'multiscale_{_sig}_coarse_s{scale_label}'] = np.asarray(
                            _ms['coarse'], dtype=np.float32)
                np.savez_compressed(npz_path, **npz_dict)
                overlay_path = osp.join(rec_dir, 'mask_on_source.png')
                _write_mask_on_source(
                    overlay_path, src_np, mask_pix, idx, source_prompt, prompt,
                    scale_label, layer_label, float(args.ca_diff_quantile), mask_area)
                fig_path = osp.join(rec_dir, 'ca_diff_figure.png')
                _write_ca_diff_figure(
                    fig_path, src_np, mask_pix, A_s, A_t, D_norm, mask_grid,
                    idx, source_prompt, prompt, scale_label, layer_label,
                    float(args.ca_diff_quantile), mask_area,
                    a_src_label=a_s_label, a_tgt_label=a_t_label,
                    smooth_sigma=float(args.ca_diff_smooth), signal_label=signal_label)
                mask_areas = {str(k): float(np.asarray(v).mean())
                              for k, v in signal_masks_pix.items()}
                meta = dict(
                    diff_out['meta'],
                    scale=int(mask_si + 1), grid=[int(mask_grid.shape[0]), int(mask_grid.shape[1])],
                    threshold=float(diff_out['scales'][mask_si]['threshold']),
                    mask_area=float(mask_grid.mean()),
                    mask_pixel_area=mask_area,
                    mask_pixel_areas=mask_areas,
                    signal=args.ca_diff_signal, fuse_weight=float(args.ca_diff_fuse_weight),
                    multiscale=bool(args.ca_diff_multiscale),
                    coarse_scales=[int(s + 1) for s in ms_coarse_used],
                    coarse_weight=float(args.ca_diff_coarse_weight),
                    plotted_a_src_tokens=a_s_label, plotted_a_tgt_tokens=a_t_label,
                )
                with open(log_path, 'a') as f:
                    f.write(json.dumps(dict(
                        idx=idx, img_name=rec['img_name'], mask=mask_stem, kind=kind,
                        target_text=prompt, object_prompt=obj_prompt,
                        edit_pipeline='ca_diff_mask',
                        source_prompt=source_prompt,
                        source_prompt_source=source_prompt_source,
                        source_prompt_mode=args.source_prompt_mode,
                        ca_diff_scales=list(ca_diff_scale_labels),
                        ca_diff_scale=int(mask_si + 1),
                        ca_diff_grid=[int(mask_grid.shape[0]), int(mask_grid.shape[1])],
                        ca_diff_layer_start=args.ca_diff_layer_start,
                        ca_diff_layer_end=args.ca_diff_layer_end,
                        ca_diff_layer_label=layer_label,
                        ca_diff_quantile=args.ca_diff_quantile,
                        ca_diff_smooth=args.ca_diff_smooth,
                        ca_diff_signal=args.ca_diff_signal,
                        ca_diff_fuse_weight=float(args.ca_diff_fuse_weight),
                        ca_diff_multiscale=int(args.ca_diff_multiscale),
                        ca_diff_coarse_scales=[int(s + 1) for s in ms_coarse_used],
                        ca_diff_coarse_weight=float(args.ca_diff_coarse_weight),
                        ca_diff_token_mode=args.ca_diff_token_mode,
                        ca_diff_mask_combine=args.ca_diff_mask_combine,
                        ca_diff_threshold=float(diff_out['scales'][mask_si]['threshold']),
                        target_mask_area=mask_area,
                        mask_grid_area=float(mask_grid.mean()),
                        mask_pixel_areas=mask_areas,
                        meta=meta,
                        source=osp.join(rec_dir, 'source.png'),
                        target_mask=osp.join(rec_dir, 'target_mask.png'),
                        ca_diff_mask=osp.join(rec_dir, 'ca_diff_mask.png'),
                        ca_diff_mask_grid=osp.join(rec_dir, 'ca_diff_mask_grid.png'),
                        ca_diff_maps=npz_path,
                        mask_overlay=overlay_path,
                        ca_diff_figure=fig_path,
                        signal_comparison=comparison_path,
                        mask_ca=(osp.join(rec_dir, 'mask_ca.png')
                                 if 'ca' in signal_masks_pix else None),
                        mask_drop=(osp.join(rec_dir, 'mask_drop.png')
                                   if 'drop' in signal_masks_pix else None),
                        mask_fused=(osp.join(rec_dir, 'mask_fused.png')
                                    if 'fused' in signal_masks_pix else None),
                    )) + '\n')
                print(f'  saved mask-only figure {fig_path} | scale {scale_label} '
                      f'layers {layer_label} | q={args.ca_diff_quantile} | '
                      f'mask area {mask_area:.3f} (grid {float(mask_grid.mean()):.3f})', flush=True)
                torch.cuda.empty_cache()
                continue

            mask_bound = out.get('mask_bound', out['mask'])
            target_mask = out.get('target_mask', out['mask'])
            save_png(osp.join(rec_dir, 'source.png'), src_np)
            save_png(osp.join(rec_dir, 'mask_input.png'), mask_png(mask_t.float().cpu().numpy()))
            save_png(osp.join(rec_dir, 'recon.png'), out['recon'])
            save_png(osp.join(rec_dir, 'edited.png'), out['edited'])
            save_png(osp.join(rec_dir, 'mask_allowed.png'), mask_png(mask_bound))
            save_png(osp.join(rec_dir, 'target_mask.png'), mask_png(target_mask))
            if args.edit_pipeline == 'ca_diff':
                save_png(osp.join(rec_dir, 'ca_diff_mask.png'), mask_png(target_mask))
            if args.edit_pipeline == 'ca_diff':
                grid_tiles = [src_np, out['recon'], mask_overlay(src_np, out['mask0']),
                              mask_overlay(src_np, target_mask, color=(0, 200, 0)),
                              out['edited']]
            else:
                grid_tiles = [src_np, out['recon'], mask_overlay(src_np, out['mask0']),
                              mask_overlay(src_np, mask_bound, color=(0, 160, 255))]
                if args.edit_pipeline == 'adaptive':
                    grid_tiles.append(mask_overlay(src_np, target_mask, color=(0, 200, 0)))
                grid_tiles.append(out['edited'])
            save_png(osp.join(rec_dir, 'grid.png'), hstack(grid_tiles))

            # per-scale AREdit editable-token maps + target mask arrays
            tiles = []
            arrays = {f'edit_s{si}': m for si, m in enumerate(out['mask_maps'])}
            arrays['mask_allowed'] = mask_bound.astype(np.float32)
            arrays['mask0'] = out['mask0'].astype(np.float32)
            arrays['target_mask'] = target_mask.astype(np.float32)
            if 'target_cell_maps' in out:
                for si, tm in enumerate(out['target_cell_maps']):
                    arrays[f'target_s{si}'] = np.asarray(tm, dtype=np.float32)
            if 'ca_diff' in out:
                for si, dm in out['ca_diff'].get('diffs', {}).items():
                    arrays[f'ca_diff_s{int(si) + 1}'] = np.asarray(dm, dtype=np.float32)
                for si, dm in out['ca_diff'].get('diff_norm', {}).items():
                    arrays[f'ca_diff_norm_s{int(si) + 1}'] = np.asarray(dm, dtype=np.float32)
                for si, bm in out['ca_diff'].get('masks', {}).items():
                    arrays[f'ca_diff_mask_s{int(si) + 1}'] = np.asarray(bm, dtype=np.float32)
            np.savez_compressed(osp.join(rec_dir, 'aredit_maps.npz'), **arrays)
            for si, info in enumerate(out['scales']):
                m = np.asarray(info['edit_map'], dtype=np.float32)
                tag = f"s{si + 1} {info['grid'][0]}x{info['grid'][1]}" + (' reuse' if info['reused'] else '')
                tiles.append(heat(m, 128, tag))
            if tiles:
                rows = []
                for i in range(0, len(tiles), 7):
                    rows.append(hstack(tiles[i:i + 7]))
                from run_cpam_edit import vstack
                save_png(osp.join(rec_dir, 'aredit_maps.png'), vstack(rows))
            if 'target_cell_maps' in out:
                t_tiles = []
                for si, tm in enumerate(out['target_cell_maps']):
                    info = out['scales'][si]
                    tag = f"T s{si + 1} {info['grid'][0]}x{info['grid'][1]}"
                    t_tiles.append(heat(np.asarray(tm, dtype=np.float32), 128, tag))
                rows = []
                for i in range(0, len(t_tiles), 7):
                    rows.append(hstack(t_tiles[i:i + 7]))
                if rows:
                    from run_cpam_edit import vstack
                    save_png(osp.join(rec_dir, 'target_masks.png'), vstack(rows))
            if args.edit_pipeline == 'ca_diff' and 'ca_diff' in out:
                cd_tiles = []
                for si in sorted(out['ca_diff'].get('diffs', {})):
                    dm = np.asarray(out['ca_diff']['diffs'][si], dtype=np.float32)
                    bm = np.asarray(out['ca_diff']['masks'][si], dtype=np.float32)
                    h, w = dm.shape
                    cd_tiles.append(heat(dm, 160, f'CA diff s{si + 1} {h}x{w}'))
                    cd_tiles.append(mask_overlay(src_np, bm, color=(0, 200, 0)))
                if cd_tiles:
                    from run_cpam_edit import vstack
                    rows = [hstack(cd_tiles[i:i + 4]) for i in range(0, len(cd_tiles), 4)]
                    save_png(osp.join(rec_dir, 'ca_diff_maps.png'), vstack(rows))

            if args.trajectory:
                save_trajectory(osp.join(rec_dir, 'aredit'), osp.join(rec_dir, 'source.png'),
                                osp.join(rec_dir, 'edited.png'),
                                mask_png(mask_t.float().cpu().numpy()), idx, 'aredit', prompt,
                                vae, tgt_h, tgt_w, vae_scale_schedule, device)

            m_px = np.array(Image.fromarray(mask_png(target_mask)).resize(
                (src_np.shape[1], src_np.shape[0]), Image.NEAREST)) > 127
            diff = np.abs(out['edited'].astype(np.float32) - src_np.astype(np.float32)).mean(-1)
            change_in = float(diff[m_px].mean()) if m_px.any() else 0.0
            change_out = float(diff[~m_px].mean()) if (~m_px).any() else 0.0
            meta = out.get('meta', {})
            with open(log_path, 'a') as f:
                f.write(json.dumps(dict(
                    idx=idx, img_name=rec['img_name'], mask=mask_stem, kind=kind,
                    target_text=prompt, object_prompt=obj_prompt,
                    edit_pipeline=args.edit_pipeline,
                    ref_conditioning=args.ref_conditioning,
                    approach=args.approach,
                    source_prompt=source_prompt if source_prompt else '(null)',
                    source_prompt_source=source_prompt_source,
                    source_prompt_mode=args.source_prompt_mode,
                    gamma=args.aredit_gamma, tau_drop=args.aredit_tau_drop,
                    cfg=args.cfg, tau=args.tau, mask_mode=args.aredit_mask_mode,
                    mask_bound=args.aredit_mask_bound, attention_control=args.attention_control,
                    mask_area_input=float((mask_np > 0).mean()),
                    mask_area_allowed=float((mask_bound > 0.5).mean()),
                    target_mask_area=float((target_mask > 0.5).mean()),
                    ca_diff_scales=list(ca_diff_scale_labels) if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_layer_start=args.ca_diff_layer_start if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_layer_end=args.ca_diff_layer_end if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_quantile=args.ca_diff_quantile if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_smooth=args.ca_diff_smooth if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_token_mode=args.ca_diff_token_mode if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_edit_mask_scale=args.ca_diff_edit_mask_scale if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_mask_combine=args.ca_diff_mask_combine if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_signal=args.ca_diff_signal if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_fuse_weight=args.ca_diff_fuse_weight if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_multiscale=args.ca_diff_multiscale if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_coarse_scales=list(ca_diff_coarse_labels) if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_coarse_weight=args.ca_diff_coarse_weight if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_drop_gate=args.ca_diff_drop_gate if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_drop_mode=args.ca_diff_drop_mode if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_drop_quantile=args.ca_diff_drop_quantile if args.edit_pipeline == 'ca_diff' else None,
                    scale_edit_frac=[x['edit_frac'] for x in out['scales']],
                    scale_drop_mean=[x['drop_mean'] for x in out['scales']],
                    scale_drop_threshold=[x.get('drop_threshold', 0.0) for x in out['scales']],
                    scale_drop_selected_frac=[x.get('drop_selected_frac', 0.0) for x in out['scales']],
                    scale_target_flip_frac=[x.get('target_flip_frac', 0.0) for x in out['scales']],
                    align_pairs=len(out['align_map']),
                    meta=meta,
                    change_in=change_in, change_out=change_out,
                    edited=osp.join(rec_dir, 'edited.png'),
                    target_mask=osp.join(rec_dir, 'target_mask.png'),
                    ca_diff_mask=(osp.join(rec_dir, 'ca_diff_mask.png')
                                  if args.edit_pipeline == 'ca_diff' else None),
                    ca_diff_maps=(osp.join(rec_dir, 'ca_diff_maps.png')
                                  if args.edit_pipeline == 'ca_diff' else None),
                )) + '\n')
            print(f'  saved {rec_dir}/edited.png | target mask {float((target_mask > 0.5).mean()):.3f} | '
                  f'change in/out {change_in:.1f}/{change_out:.1f} | edit frac '
                  f'{[round(x["edit_frac"], 3) for x in out["scales"]]}', flush=True)
        except Exception:
            traceback.print_exc()
            print(f'  FAILED record {idx} ({rec["img_name"]})', flush=True)
        torch.cuda.empty_cache()

    if args.edit_pipeline == 'ca_diff_mask':
        try:
            _write_mask_overviews(args.out_dir)
            print(f'[ca_diff_mask] wrote overview_masks.png / overview_masks.html in {args.out_dir}',
                  flush=True)
        except Exception:
            traceback.print_exc()


if __name__ == '__main__':
    main()
