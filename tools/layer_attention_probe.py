"""
Per-layer target-probe attention maps for edit1 (Experiment 2).

This follows the original target-probe definition: teacher-force the **source image bit tokens**
through the Infinity blocks conditioned on the **target prompt** (same source bits, target text),
and record cross-attention from the visual tokens to the target prompt object tokens at every
transformer layer for selected scales. It does NOT use the edit stream or generated image.

Scales are passed 1-based to match the trajectory figures: e.g. --probe_scales 4,5,6,13
(mask refinement uses scales 4-6; scale 13 is the final-detail reference).

For each record x scale it saves:
    <out_dir>/<idx>_<stem>/layer_probe_s<scale>.png   grid (default 4x8) of layers 00..31
    <out_dir>/<idx>_<stem>/layer_probe_s<scale>.npz   maps [layers, h, w] raw attention
    <out_dir>/<idx>_<stem>/edited.png                 plain edit output (reference only; not probed)
    <out_dir>/records.jsonl                           one line per record

Map options:
    --probe_map token      min-max per (head, token) over positions, mean over heads (edit1 cue C)
    --probe_map sum        softmax mass on target object tokens, mean over heads
    --probe_tokens content tokens of object_prompt inside target_text excluding stop words (default)
                   object  all object_prompt tokens; head  head noun only

Example (5 different objects, scales 4-6 and 13):
    bash scripts/exp2_layer_probe.sh
"""
import json
import os
import os.path as osp
import sys
import traceback
from typing import Tuple

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------------------------------------------------
# probe hook
# ---------------------------------------------------------------------------------------------------------------------
class LayerMapsProbe:
    """Collects per-layer target-prompt cross-attention maps at selected zero-based scales."""

    def __init__(self, scales, n_blocks, obj_ids, map_mode='token'):
        self.scales = set(int(s) for s in scales)
        self.max_scale = max(self.scales) if self.scales else -1
        self.n_blocks = int(n_blocks)
        self.obj_ids = list(obj_ids)
        self.map_mode = map_mode
        self.maps = {}          # si -> tensor [n_blocks, L]

    @torch.no_grad()
    def __call__(self, si, layer_idx, attn):
        # attn: [H, L, N] cross-attention probabilities from visual tokens to target text tokens
        if si not in self.scales:
            return
        if self.map_mode == 'sum':
            per_head = attn[..., self.obj_ids].sum(-1)                        # [H, L]
        else:
            a = attn[..., self.obj_ids]                                       # [H, L, T]
            lo = a.amin(1, keepdim=True)
            hi = a.amax(1, keepdim=True)
            per_head = ((a - lo) / (hi - lo).clamp_min(1e-8)).mean(-1)        # [H, L]
        v = per_head.mean(0).float().cpu()                                    # [L]
        if si not in self.maps:
            self.maps[si] = torch.zeros(self.n_blocks, v.numel(), dtype=torch.float32)
        self.maps[si][layer_idx] = v


# ---------------------------------------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------------------------------------
def _font(size, bold=False):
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


def normalize_layer_map(m: np.ndarray, percentile: float = 99.5) -> Tuple[np.ndarray, float]:
    """Normalize one attention map so its 99.5th percentile is white; returns (float 0..1, scale)."""
    m = np.asarray(m, dtype=np.float32)
    q = float(np.percentile(m, percentile)) if m.size else 0.0
    if q <= 1e-12:
        return np.zeros_like(m, dtype=np.float32), q
    return np.clip(m / q, 0.0, 1.0), q


def _fit_text(draw, text: str, font, max_width: int) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    text = text.rstrip()
    while len(text) > 4 and draw.textlength(text + '...', font=font) > max_width:
        text = text[:-1]
    return text.rstrip() + '...'


def render_layer_grid(maps: np.ndarray, title: str, subtitle: str, prompt: str = '',
                      ncols: int = 8, tile: int = 128, percentile: float = 99.5) -> Image.Image:
    """maps [N, H, W] -> montage with labels above each tile row (Layer 00..N-1)."""
    maps = np.asarray(maps, dtype=np.float32)
    n = maps.shape[0]
    nrows = int(np.ceil(n / max(ncols, 1)))
    header_h = 82
    label_h = 22
    width = ncols * tile
    height = header_h + nrows * (label_h + tile)
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    f_title = _font(18, bold=True)
    f_prompt = _font(15, bold=True)
    f_sub = _font(13)
    f_label = _font(13)
    draw.text((8, 4), _fit_text(draw, title, f_title, width - 16), font=f_title, fill=(20, 20, 20))
    if prompt:
        draw.text((8, 29), _fit_text(draw, f'Target prompt: {prompt}', f_prompt, width - 16),
                  font=f_prompt, fill=(15, 70, 70))
    draw.text((8, 52), _fit_text(draw, subtitle, f_sub, width - 16), font=f_sub, fill=(35, 35, 35))
    for i in range(n):
        r, c = divmod(i, ncols)
        y_label = header_h + r * (label_h + tile)
        x = c * tile
        draw.text((x + 4, y_label + 2), f'Layer {i:02d}', font=f_label, fill=(25, 25, 25))
        norm, _ = normalize_layer_map(maps[i], percentile)
        g = (norm * 255.0).astype(np.uint8)
        rgb = np.stack([g, g, g], -1)
        im = Image.fromarray(rgb).resize((tile, tile), Image.NEAREST)
        canvas.paste(im, (x, y_label + label_h))
    return canvas


# ---------------------------------------------------------------------------------------------------------------------
# source-conditioned forward (teacher-forced source bits + target prompt)
# ---------------------------------------------------------------------------------------------------------------------
def _block_forward_source(blk, x, ada, ca_kv, kv_tgt_proj, si, scale_schedule, rope_grid, probe, layer_idx):
    """One CrossAttnBlock forward with correct scale_ind for self-attn; records cross-attention if selected."""
    from infinity.models.cpam_editor import ca_probs
    gamma1, gamma2, scale1, scale2, shift1, shift2 = (blk.ada_gss + ada).unbind(2)   # [1,1,C] each
    x_sa = blk.ln_wo_grad(x.float()) * scale1.add(1) + shift1
    # call SelfAttention with the current scale index so 2D RoPE uses this scale's positions
    x_sa = blk.sa(x_sa, None, None, scale_schedule, rope_grid, si)
    x = x + blk.drop_path(x_sa.mul(gamma1))
    xn = blk.ca_norm(x)
    if probe is not None and si in probe.scales:
        attn = ca_probs(blk, xn, kv_tgt_proj)                     # [H, L, N] to target text tokens
        probe(si, layer_idx, attn)
    ca_out = blk.ca(xn, ca_kv).float()
    x = x + ca_out.mul_(blk.ca_gamma) if torch.is_tensor(blk.ca_gamma) else x + ca_out * blk.ca_gamma
    x_ffn = blk.ln_wo_grad(x.float()) * scale2.add(1) + shift2
    x = x + blk.drop_path(blk.ffn(x_ffn).mul(gamma2))
    return x


@torch.no_grad()
def source_conditioned_layer_maps(model, vae, src_bits, tgt_kv_raw, scale_schedule, vae_scale_schedule,
                                  selected_si, probe):
    """Teacher-force source bits through all scales, conditioning on target prompt text; probe layer maps.

    Returns the last hidden state per probe; maps are stored into `probe.maps`.
    """
    from infinity.models.cpam_editor import _encode_text, _pack, _bits_to_tokens
    device = src_bits[0].device
    cond_tgt, kvp_tgt = _encode_text(model, tgt_kv_raw)
    ca_kv = _pack([kvp_tgt])
    with torch.autocast('cuda', enabled=False):
        ada = model.shared_ada_lin(cond_tgt.float()).float().contiguous()    # [1,1,6,C]
    if model.num_block_chunks > 1:
        chunks = [list(c.module) for c in model.block_chunks]
    else:
        chunks = [list(model.blocks)]
    blocks = [b for ch in chunks for b in ch]
    for b in blocks:
        b.sa.kv_caching(True)
    max_si = max(selected_si) if selected_si else len(scale_schedule) - 1
    up_mode = vae.quantizer.z_interplote_up
    stage = cond_tgt.unsqueeze(1) + model.pos_start.expand(1, 1, -1)         # [1,1,C] SOS
    summed = None
    last_hidden = None
    try:
        for si in range(min(len(scale_schedule), max_si + 1)):
            hidden = model.add_lvl_embeding(stage.clone(), si, scale_schedule)
            layer_idx = 0
            for ch in chunks:
                for blk in ch:
                    hidden = _block_forward_source(blk, hidden, ada, ca_kv, kvp_tgt, si,
                                                   scale_schedule, model.rope2d_freqs_grid, probe, layer_idx)
                    layer_idx += 1
            last_hidden = hidden
            if si < max_si:
                bits_src = src_bits[si].to(device).reshape(1, 1,
                                                           vae_scale_schedule[si][1],
                                                           vae_scale_schedule[si][2], -1)
                codes = vae.quantizer.lfq.indices_to_codes(bits_src, label_type='bit_label')
                up = F.interpolate(codes, size=vae_scale_schedule[-1], mode=up_mode)
                summed = up if summed is None else summed + up
                stage = _bits_to_tokens(model, summed, vae_scale_schedule[si + 1], up_mode)
    finally:
        for b in blocks:
            b.sa.kv_caching(False)
    return last_hidden


# ---------------------------------------------------------------------------------------------------------------------
# reusable helper: probe one record using already-computed source bits / text conditioning
# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def save_source_probe_maps(rec_dir, img_name, prompt, obj_prompt, text_tokenizer, vae, infinity,
                           src_bits, tgt_kv_raw, scale_schedule, vae_scale_schedule,
                           scale_labels, probe_map='token', probe_tokens='content',
                           percentile=99.5, tile=128, ncols=8, words=None):
    """Save per-layer source-image + target-prompt CA grids (all layers) for the given 1-based scales."""
    from infinity.models.cpam_editor import find_object_token_ids
    depth = len(infinity.unregistered_blocks)
    selected_si = [int(s) - 1 for s in scale_labels]
    obj_ids = find_object_token_ids(text_tokenizer, prompt, obj_prompt, mode=probe_tokens, words=words)
    probe = LayerMapsProbe(selected_si, depth, obj_ids, map_mode=probe_map)
    source_conditioned_layer_maps(infinity, vae, src_bits, tgt_kv_raw, scale_schedule,
                                  vae_scale_schedule, selected_si, probe)
    obj_tokens = [t.replace('\u2581', ' ').strip() or t
                  for t in text_tokenizer.convert_ids_to_tokens(obj_ids)]
    meta = dict(img_name=img_name, object_prompt=obj_prompt, target_text=prompt,
                probe_source='source_image_bits_conditioned_on_target_prompt',
                probe_map=probe_map, probe_tokens=probe_tokens,
                obj_token_ids=obj_ids, obj_tokens=obj_tokens, scales={}, depth=depth)
    for si, label in zip(selected_si, scale_labels):
        if si not in probe.maps:
            print(f'  [ca-probe] missing scale {label} (si={si}) for {img_name}')
            continue
        _, h, w = scale_schedule[si]
        maps = probe.maps[si].view(depth, h, w).numpy()
        npz_path = osp.join(rec_dir, f'layer_probe_s{label}.npz')
        np.savez_compressed(npz_path, maps=maps.astype(np.float32),
                            obj_token_ids=np.asarray(obj_ids, dtype=np.int64))
        title = f'LE-VAR target-prompt x source-image attention | scale {label}'
        subtitle = (f'All {depth} layers | source bits + target prompt | map={probe_map} '
                    f'tokens={probe_tokens} [{", ".join(obj_tokens)}] | '
                    f'per-layer {percentile:g}th-pct white | {img_name}')
        sheet = render_layer_grid(maps, title, subtitle, prompt=prompt, ncols=ncols,
                                  tile=tile, percentile=percentile)
        png_path = osp.join(rec_dir, f'layer_probe_s{label}.png')
        sheet.save(png_path)
        meta['scales'][str(label)] = dict(grid=[int(h), int(w)], png=png_path, npz=npz_path)
        print(f'  [ca-probe] saved {png_path} ({depth} layers, {h}x{w})', flush=True)
    meta_path = osp.join(rec_dir, 'layer_probe_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    return meta


# ---------------------------------------------------------------------------------------------------------------------
# one record
# ---------------------------------------------------------------------------------------------------------------------
def probe_record(args, rec, idx, models, out_dir, selected_si, scale_labels):
    from run_infinity import encode_prompt, transform
    from run_cpam_edit import edit_config, save_png
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
    from infinity.models.cpam_editor import (cpam_edit, load_cpam_mask, transform_mask, dilate_mask,
                                             find_object_token_ids)

    text_tokenizer, text_encoder, vae, infinity = models
    depth = len(infinity.unregistered_blocks)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    stem = osp.splitext(rec['img_name'])[0]
    kind = rec.get('object', 'foreground')
    prompt = rec['target_text']
    obj_prompt = rec.get('object_prompt') or prompt
    rec_dir = osp.join(out_dir, f'{idx:03d}_{stem}')
    os.makedirs(rec_dir, exist_ok=True)

    pil_img = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
    w0, h0 = pil_img.size
    h_div_w = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
    tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w][args.pn]['pixel']
    scale_schedule = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[h_div_w][args.pn]['scales']]
    vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule] if args.apply_spatial_patchify \
        else scale_schedule

    obj_ids = find_object_token_ids(text_tokenizer, prompt, obj_prompt, mode=args.probe_tokens,
                                    words=getattr(args, 'probe_words', None))
    probe = LayerMapsProbe(selected_si, depth, obj_ids, map_mode=args.probe_map)

    # source bits + target prompt cross-attention (teacher-forced source, target text condition)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
        inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
        src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
        text_cond = encode_prompt(text_tokenizer, text_encoder, prompt)
        tgt_kv_raw = text_cond[0]
        source_conditioned_layer_maps(infinity, vae, src_bits, tgt_kv_raw, scale_schedule,
                                      vae_scale_schedule, selected_si, probe)
        # save an edited reference separately (does not affect probe maps)
        mask_np = load_cpam_mask(osp.join(args.data_root, 'masks', f'{rec.get("alter_mask") or stem}.png'))
        if kind == 'background':
            mask_np = ~mask_np
        mask_np = transform_mask(mask_np, tgt_h, tgt_w)
        mask_t = dilate_mask(torch.from_numpy(mask_np).to(device),
                             0.001 if kind == 'background' else args.mask_dilate)
        retain = bool(rec.get('retain_object'))
        src_bias = args.src_bias if (retain or not args.src_bias_retain_only) else [0.0]
        cfg = edit_config(args, depth, refine=True, retain=retain, src_bias=src_bias)
        out = cpam_edit(infinity, vae, scale_schedule, src_bits, text_cond, mask_t, cfg,
                        obj_token_ids=obj_ids)
    save_png(osp.join(rec_dir, 'edited.png'), out['edited'])

    meta = dict(idx=idx, img_name=rec['img_name'], object_prompt=obj_prompt, target_text=prompt,
                probe_source='source_image_bits_conditioned_on_target_prompt',
                probe_map=args.probe_map, probe_tokens=args.probe_tokens,
                obj_token_ids=obj_ids,
                obj_tokens=[t.replace('\u2581', ' ').strip() or t
                            for t in text_tokenizer.convert_ids_to_tokens(obj_ids)],
                scales={}, depth=depth)
    for si, label in zip(selected_si, scale_labels):
        if si not in probe.maps:
            print(f'  [layer-probe] missing scale {label} (si={si}) for {rec["img_name"]}')
            continue
        _, h, w = scale_schedule[si]
        maps = probe.maps[si].view(depth, h, w).numpy()
        npz_path = osp.join(rec_dir, f'layer_probe_s{label}.npz')
        np.savez_compressed(npz_path, maps=maps.astype(np.float32),
                            obj_token_ids=np.asarray(obj_ids, dtype=np.int64))
        obj_tokens = [t.replace('\u2581', ' ').strip() or t
                      for t in text_tokenizer.convert_ids_to_tokens(obj_ids)]
        title = f'LE-VAR target-probe attention | scale {label}'
        subtitle = (f'All {depth} layers | source bits + target prompt | map={args.probe_map} '
                    f'tokens={args.probe_tokens} [{", ".join(obj_tokens)}] | '
                    f'per-layer {args.probe_percentile:g}th-pct white | {rec["img_name"]}')
        sheet = render_layer_grid(maps, title, subtitle, prompt=prompt, ncols=args.probe_cols,
                                  tile=args.probe_tile, percentile=args.probe_percentile)
        png_path = osp.join(rec_dir, f'layer_probe_s{label}.png')
        sheet.save(png_path)
        meta['scales'][str(label)] = dict(grid=[int(h), int(w)], png=png_path, npz=npz_path)
        print(f'  [layer-probe] saved {png_path} ({depth} layers, {h}x{w})')
    with open(osp.join(rec_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return meta


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def main():
    from run_cpam_edit import build_parser, finish_args, select_records
    parser = build_parser()
    parser.add_argument('--probe_scales', type=str, default='4,5,6,13',
                        help='comma list of 1-based scales to probe (default 4,5,6,13)')
    parser.add_argument('--probe_map', type=str, default='token', choices=['token', 'sum'])
    parser.add_argument('--probe_tokens', type=str, default='content',
                        choices=['content', 'object', 'head', 'action'],
                        help="cue tokens: object_prompt content/object/head, or 'action' words from target prompt")
    parser.add_argument('--probe_words', type=str, default='',
                        help='comma list of explicit target-prompt words to attend (overrides --probe_tokens)')
    parser.add_argument('--probe_percentile', type=float, default=99.5)
    parser.add_argument('--probe_tile', type=int, default=128)
    parser.add_argument('--probe_cols', type=int, default=8)
    args = finish_args(parser.parse_args())
    os.makedirs(args.out_dir, exist_ok=True)

    scale_labels = [int(x.strip()) for x in str(args.probe_scales).split(',') if x.strip()]
    selected_si = [s - 1 for s in scale_labels]
    if any(s < 0 for s in selected_si):
        raise ValueError(f'probe scales are 1-based positive integers: {args.probe_scales}')

    with open(osp.join(args.data_root, args.data_file)) as f:
        records = json.load(f)
    todo = select_records(records, names=args.names, retain_filter=args.retain_filter,
                          object_filter=args.object_filter, sample_mix=args.sample_mix,
                          per_image=args.per_image, start=args.start, limit=args.limit)
    print(f'[layer-probe] source bits + target prompt; scales(1-based)={scale_labels} '
          f'records={len(todo)} indices={[i for i, _ in todo]}', flush=True)
    with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    from run_infinity import load_tokenizer, load_visual_tokenizer, load_transformer
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    models = (text_tokenizer, text_encoder, vae, infinity)
    log_path = osp.join(args.out_dir, 'records.jsonl')
    for k, (idx, rec) in enumerate(todo, 1):
        print(f'[{k}/{len(todo)}] {rec["img_name"]} | {rec["target_text"]}')
        try:
            meta = probe_record(args, rec, idx, models, args.out_dir, selected_si, scale_labels)
            with open(log_path, 'a') as f:
                f.write(json.dumps(meta) + '\n')
        except Exception:
            traceback.print_exc()
            print(f'  FAILED record {idx} ({rec["img_name"]})')
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
