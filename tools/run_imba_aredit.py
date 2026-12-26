"""Run AREdit on IMBA with the newly manually labeled source prompts (Infinity-2B/8B).

Input per IMBA record:
  source image + given mask + new source prompt + target prompt.
AREdit uses the source prompt in the source-cache pass and applies the adaptive
fine-grained probability-drop mask at every scale from scale 1 with bit
re-assembly. The given edit mask is used as the user spatial mask by default.
"""
import argparse
import json
import os
import os.path as osp
import sys
import time
import traceback
from dataclasses import replace

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer,
                          load_transformer, transform)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.aredit_editor import AREditConfig, aredit_edit
from infinity.models.pie_mask_utils import overlay_mask_on_source
from run_pie_space_var import make_compare_sheet


def build_parser():
    p = argparse.ArgumentParser()
    add_common_arguments(p)
    p.add_argument('--data_root', default='data/IMBA/final_dataset_IMBA')
    p.add_argument('--source_prompt_file', default='data/IMBA/source_prompts.json')
    p.add_argument('--out_dir', default='outputs/imba_aredit')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--limit', type=int, default=-1)
    p.add_argument('--ids', type=str, default='',
                   help='comma list of IMBA indices, or image stems')
    p.add_argument('--retain_filter', type=str, default='all',
                   choices=['all', 'true', 'false'])
    p.add_argument('--object_filter', type=str, default='all',
                   choices=['all', 'foreground', 'background', 'object'])
    p.add_argument('--overwrite', type=int, default=0)
    p.add_argument('--save_adaptive_masks', type=int, default=1,
                   help='1: save per-scale adaptive/final bit masks and mask montage')
    # AREdit settings
    p.add_argument('--tau_drop', type=float, default=0.2,
                   help='probability-drop threshold for adaptive mask')
    p.add_argument('--retain_gamma', type=int, default=3,
                   help='source scales copied for retain_object=true (default 3: keep scales 1-3)')
    p.add_argument('--free_gamma', type=int, default=0,
                   help='source scales copied for retain_object=false (default 0: edit from scale 1)')
    p.add_argument('--mask_mode', type=str, default='given',
                   choices=['given', 'bound', 'none'],
                   help='given: given mask as user mask; bound: dilated given mask; none: no spatial mask')
    p.add_argument('--mask_bound', type=float, default=0.3,
                   help="dilation scale for mask_mode='bound'")
    p.add_argument('--attention_control', type=int, default=0,
                   help='1: reuse cached source attention for aligned prompt tokens')
    p.add_argument('--attention_control_max_res', type=int, default=16)
    p.add_argument('--top_k', type=int, default=900)
    p.add_argument('--top_p', type=float, default=0.97)
    # contact sheet
    p.add_argument('--sheet_cols', type=int, default=2)
    p.add_argument('--sheet_cell_width', type=int, default=900)
    p.add_argument('--sheet_max_cases', type=int, default=40)
    return p


def _resolve_data_root(arg):
    cands = [arg, os.environ.get('IMBA_DATA_ROOT', ''),
             'data/IMBA/final_dataset_IMBA', 'datasets/final_dataset_IMBA',
             '/workspace/LE-VAR/datasets/final_dataset_IMBA',
             '/workspace/LE-VAR/data/CPAM/datasets/final_dataset_IMBA',
             '/home/ubuntu/Hoang/Research/LE-VAR/datasets/final_dataset_IMBA',
             '/home/ubuntu/LE-VAR-camp/datasets/final_dataset_IMBA']
    for c in cands:
        if c and osp.isfile(osp.join(c, 'data.json')):
            return c
    raise FileNotFoundError('IMBA data_root not found; pass --data_root or set IMBA_DATA_ROOT')


def _resolve_source_prompt_file(arg):
    cands = [arg, 'data/IMBA/source_prompts.json',
             '/home/ubuntu/Hoang/imba_bench_viewer/source_prompts.json']
    for c in cands:
        if c and osp.isfile(c):
            return c
    raise FileNotFoundError('new source_prompts.json not found; pass --source_prompt_file')


def _load_source_prompts(path):
    data = json.loads(open(path).read())
    out = {}
    if isinstance(data, list):
        for r in data:
            if 'idx' in r:
                out[int(r['idx'])] = str(r.get('source_prompt', '')).strip()
    elif isinstance(data, dict):
        recs = data.get('records')
        if isinstance(recs, list):
            for r in recs:
                out[int(r['idx'])] = str(r.get('source_prompt', '')).strip()
        else:
            for k, v in data.items():
                if str(k).isdigit():
                    out[int(k)] = str(v).strip()
    return out


def _load_imba_mask(path):
    arr = np.array(Image.open(path))
    if arr.ndim == 2:
        ch = arr
    elif arr.shape[2] > 3:
        ch = arr[..., 1]
    else:
        ch = arr[..., 0]
    return ch > 0


def _resize_mask(mask, h, w):
    if tuple(mask.shape) == (int(h), int(w)):
        return mask
    pil = Image.fromarray((mask.astype(np.uint8) * 255)).resize(
        (int(w), int(h)), resample=Image.NEAREST)
    return np.asarray(pil) > 127


def _transform_mask(mask, tgt_h, tgt_w):
    h, w = mask.shape
    if w / h <= tgt_w / tgt_h:
        rw, rh = tgt_w, int(tgt_w / (w / h))
    else:
        rh, rw = tgt_h, int((w / h) * tgt_h)
    pil = Image.fromarray(mask.astype(np.uint8) * 255).resize((rw, rh), resample=Image.NEAREST)
    arr = np.asarray(pil)
    cy = (arr.shape[0] - tgt_h) // 2
    cx = (arr.shape[1] - tgt_w) // 2
    return arr[cy:cy + tgt_h, cx:cx + tgt_w] > 127


def _encode_prompt(tokenizer, encoder, prompt):
    tokens = tokenizer(text=[prompt], max_length=512, padding='max_length',
                       truncation=True, return_tensors='pt')
    input_ids = tokens.input_ids.cuda(non_blocking=True)
    mask = tokens.attention_mask.cuda(non_blocking=True)
    features = encoder(input_ids=input_ids, attention_mask=mask)['last_hidden_state'].float()
    lens = mask.sum(dim=-1).tolist()
    cu = torch.nn.functional.pad(mask.sum(dim=-1).to(torch.int32).cumsum_(0), (1, 0))
    ltext = max(lens)
    kv_compact = [feat_i[:len_i] for len_i, feat_i in zip(lens, features.unbind(0))]
    cond = (torch.cat(kv_compact, dim=0), lens, cu, ltext)
    token_ids = input_ids[0, :int(lens[0])].detach().cpu().tolist()
    return cond, token_ids


def _heat_rgb(arr, vmax=1.0):
    x = np.clip(np.asarray(arr, dtype=np.float32) / float(vmax), 0.0, 1.0)
    rgb = np.stack([np.clip(3 * x, 0, 1),
                    np.clip(3 * x - 1, 0, 1),
                    np.clip(3 * x - 2, 0, 1)], axis=-1)
    return (rgb * 255).astype(np.uint8)


def _save_adaptive_mask_views(rec_dir, out, source_rgb):
    """Save raw probability-drop mask and final (after user mask) mask views."""
    maps_raw = out.get('adaptive_maps') or []
    maps_final = out.get('final_maps') or []
    maps_drop = out.get('drop_maps') or []
    maps_user = out.get('user_maps') or []
    scales = out.get('scales') or []
    if not maps_raw:
        return
    arrays = {}
    for si, info in enumerate(scales):
        key = f'scale_{int(info.get("scale", si + 1)):02d}'
        if si < len(out.get('adaptive_bit_masks', [])):
            arrays[key + '_adaptive_bits'] = out['adaptive_bit_masks'][si]
            arrays[key + '_final_bits'] = out['final_bit_masks'][si]
        if si < len(maps_raw):
            arrays[key + '_adaptive_map'] = maps_raw[si]
            arrays[key + '_final_map'] = maps_final[si]
            arrays[key + '_drop_map'] = maps_drop[si]
        if si < len(maps_user):
            arrays[key + '_user_mask_map'] = maps_user[si]
    np.savez_compressed(osp.join(rec_dir, 'adaptive_masks.npz'), **arrays)

    tile, label_h, header_h = 160, 24, 20
    n_rows = len(maps_raw)
    n_cols = 4
    canvas = Image.new('RGB', (n_cols * tile, header_h + n_rows * (tile + label_h)),
                       (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((4, 4), 'raw adaptive | user mask (given) | final = adaptive & user | mean drop',
              fill=(20, 20, 20), font=font)
    for si, info in enumerate(scales):
        if si >= len(maps_raw):
            break
        y = header_h + si * (tile + label_h)
        scale = int(info.get('scale', si + 1))
        grid = info.get('grid', ['?', '?'])
        reused = bool(info.get('reused', False))
        text = (f'scale {scale:02d} ({grid[0]}x{grid[1]}) reused={reused} '
                f'adaptive={info.get("adaptive_frac", 0):.4f} '
                f'final={info.get("edit_frac", 0):.4f} drop={info.get("drop_mean", 0):.3f}')
        draw.text((4, y + 5), text, fill=(20, 20, 20), font=font)
        user_i = maps_user[si] if si < len(maps_user) else maps_final[si]
        for ci, arr in enumerate((maps_raw[si], user_i, maps_final[si], maps_drop[si])):
            heat = Image.fromarray(_heat_rgb(arr, vmax=1.0)).resize(
                (tile, tile), resample=Image.NEAREST)
            canvas.paste(heat, (ci * tile, y + label_h))
    canvas.save(osp.join(rec_dir, 'adaptive_mask_scales.png'))

    # Final-scale overlay on the source image: source | user mask | raw adaptive | final.
    if source_rgb is not None:
        raw = maps_raw[-1]
        fin = maps_final[-1]
        user = maps_user[-1] if maps_user else maps_final[-1]
        H, W = source_rgb.shape[:2]
        raw_img = Image.fromarray(_heat_rgb(raw)).resize((W, H), resample=Image.BILINEAR)
        fin_img = Image.fromarray(_heat_rgb(fin)).resize((W, H), resample=Image.BILINEAR)
        user_img = Image.fromarray(_heat_rgb(user)).resize((W, H), resample=Image.BILINEAR)
        src_img = Image.fromarray(source_rgb)
        panels = [src_img,
                  Image.blend(src_img, user_img, 0.55),
                  Image.blend(src_img, raw_img, 0.55),
                  Image.blend(src_img, fin_img, 0.55)]
        out_img = Image.new('RGB', (W * 4, H))
        for k, p in enumerate(panels):
            out_img.paste(p, (k * W, 0))
        out_img.save(osp.join(rec_dir, 'adaptive_mask_final.png'))


def main():
    args = build_parser().parse_args()
    device = 'cuda'
    data_root = _resolve_data_root(args.data_root)
    prompt_file = _resolve_source_prompt_file(args.source_prompt_file)
    records = json.loads(open(osp.join(data_root, 'data.json')).read())
    prompt_map = _load_source_prompts(prompt_file)
    os.makedirs(args.out_dir, exist_ok=True)

    selected = list(enumerate(records))
    if args.ids:
        wanted = {x.strip() for x in str(args.ids).split(',') if x.strip()}
        selected = [(i, r) for i, r in selected
                    if str(i) in wanted or osp.splitext(r['img_name'])[0] in wanted]
    if args.retain_filter != 'all':
        want = args.retain_filter == 'true'
        selected = [(i, r) for i, r in selected
                    if bool(r.get('retain_object', False)) == want]
    if args.object_filter != 'all':
        selected = [(i, r) for i, r in selected
                    if str(r.get('object', 'foreground')) == args.object_filter]
    if args.start and args.start > 0:
        selected = selected[int(args.start):]
    if args.limit is not None and int(args.limit) >= 0:
        selected = selected[:int(args.limit)]

    cfg = AREditConfig(
        tau_drop=float(args.tau_drop),
        cfg=float(args.cfg), tau_temp=float(args.tau),
        top_k=int(args.top_k), top_p=float(args.top_p), seed=int(args.seed),
        gamma=0,
        mask_mode=str(args.mask_mode), mask_bound=float(args.mask_bound),
        attention_control=bool(args.attention_control),
        attention_control_max_res=int(args.attention_control_max_res))

    print(f'[imba_aredit] data={data_root} prompts={prompt_file} cases={len(selected)} '
          f'retain_gamma={int(args.retain_gamma)} free_gamma={int(args.free_gamma)} '
          f'tau_drop={cfg.tau_drop} mask_mode={cfg.mask_mode} '
          f'attention_control={cfg.attention_control}', flush=True)

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    vae.eval()
    infinity.eval()

    image_root = osp.join(data_root, 'images')
    mask_root = osp.join(data_root, 'masks')
    items_for_sheet = []
    retain_labels = {}
    n_ok = n_skip = n_fail = 0

    for pos, (idx, row) in enumerate(selected, 1):
        case_id = f'{idx:03d}_{osp.splitext(row["img_name"])[0]}'
        rec_dir = osp.join(args.out_dir, case_id)
        edit_path = osp.join(rec_dir, 'edited.png')
        cmp_path = osp.join(rec_dir, 'compare.png')
        if (not args.overwrite) and osp.exists(edit_path) and osp.exists(cmp_path):
            n_skip += 1
            continue
        t0 = time.time()
        try:
            source_prompt = prompt_map.get(int(idx), '').strip()
            if not source_prompt:
                raise ValueError(f'missing new source_prompt for IMBA index {idx}')
            target_prompt = str(row.get('target_text', '')).strip()
            if not target_prompt:
                raise ValueError('empty target prompt')
            pil_img = Image.open(osp.join(image_root, row['img_name'])).convert('RGB')
            src_np = np.asarray(pil_img)
            H, W = src_np.shape[:2]
            stem = row.get('alter_mask') or osp.splitext(row['img_name'])[0]
            mask_path = osp.join(mask_root, f'{stem}.png')
            if osp.exists(mask_path):
                roi = _load_imba_mask(mask_path)
                roi = _resize_mask(roi, H, W)
            else:
                raise FileNotFoundError(mask_path)
            if str(row.get('object', '')) == 'background':
                roi = ~roi
            if not roi.any():
                print(f'[{pos}/{len(selected)}] {case_id} skip: empty edit mask', flush=True)
                n_skip += 1
                continue
            h_div_w = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - H / W))]
            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w][args.pn]['pixel']
            scale_schedule = [(1, h, w) for (_, h, w) in
                              dynamic_resolution_h_w[h_div_w][args.pn]['scales']]
            vae_scale_schedule = ([(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
                                  if args.apply_spatial_patchify else scale_schedule)
            mask_np = _transform_mask(roi, tgt_h, tgt_w)
            if not mask_np.any():
                print(f'[{pos}/{len(selected)}] {case_id} skip: transformed mask empty', flush=True)
                n_skip += 1
                continue
            retain = bool(row.get('retain_object', False))
            case_gamma = int(args.retain_gamma) if retain else int(args.free_gamma)
            case_cfg = replace(cfg, gamma=case_gamma)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                src_cond, src_ids = _encode_prompt(text_tokenizer, text_encoder, source_prompt)
                tgt_cond, tgt_ids = _encode_prompt(text_tokenizer, text_encoder, target_prompt)
                mask_t = torch.from_numpy(mask_np.astype(np.float32)).to(device)
                out = aredit_edit(infinity, vae, scale_schedule, vae_scale_schedule,
                                  src_bits, src_cond, tgt_cond, mask_t, case_cfg,
                                  src_token_ids=src_ids, tgt_token_ids=tgt_ids)
            edited = out['edited']
            src_rgb = ((inp[0].float() + 1.0) * 0.5).permute(1, 2, 0).mul(255).clamp(0, 255).cpu().numpy().astype(np.uint8)
            overlay = overlay_mask_on_source(src_rgb, mask_np)
            compare = np.concatenate([src_rgb, overlay, edited], axis=1)
            os.makedirs(rec_dir, exist_ok=True)
            Image.fromarray(src_rgb).save(osp.join(rec_dir, 'source.png'))
            Image.fromarray(edited).save(edit_path)
            Image.fromarray(compare).save(cmp_path)
            if 'recon' in out and out['recon'] is not None:
                Image.fromarray(out['recon']).save(osp.join(rec_dir, 'recon.png'))
            Image.fromarray((mask_np.astype(np.uint8) * 255)).save(
                osp.join(rec_dir, 'mask.png'))
            if int(args.save_adaptive_masks):
                _save_adaptive_mask_views(rec_dir, out, src_rgb)
            meta = dict(case_id=case_id, imba_index=int(idx),
                        img_name=row['img_name'], object=row.get('object'),
                        retain_object=retain, alter_mask=row.get('alter_mask'),
                        source_prompt=source_prompt, target_prompt=target_prompt,
                        mask_mode=case_cfg.mask_mode,
                        mask_bound=case_cfg.mask_bound,
                        gamma=case_gamma,
                        mask_edit_area=float(mask_np.mean()),
                        config=dict(gamma=case_gamma, tau_drop=case_cfg.tau_drop,
                                    cfg=case_cfg.cfg, tau_temp=case_cfg.tau_temp,
                                    top_k=case_cfg.top_k, top_p=case_cfg.top_p, seed=case_cfg.seed,
                                    mask_mode=case_cfg.mask_mode, mask_bound=case_cfg.mask_bound,
                                    attention_control=case_cfg.attention_control,
                                    attention_control_max_res=case_cfg.attention_control_max_res),
                        scales=[{k: v for k, v in s.items() if k != 'edit_map'}
                                for s in out.get('scales', [])])
            json.dump(meta, open(osp.join(rec_dir, 'meta.json'), 'w'), indent=2)
            item_row = dict(row)
            item_row['editing_type_id'] = f"{row.get('object', '')}/retain={retain}"
            item_row['editing_instruction'] = target_prompt
            items_for_sheet.append((case_id, item_row))
            retain_labels[case_id] = retain
            n_ok += 1
            print(f'[{pos}/{len(selected)}] {case_id} ok | retain={retain} '
                  f'object={row.get("object")} mask={mask_np.mean():.4f} '
                  f'edited={edited.shape} {time.time() - t0:.1f}s', flush=True)
        except Exception as exc:
            n_fail += 1
            print(f'[{pos}/{len(selected)}] {case_id} FAILED: {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc()
            continue

    print(f'[imba_aredit] done: ok={n_ok} skip={n_skip} fail={n_fail}', flush=True)
    # include skipped existing cases in contact sheet if present
    try:
        all_items = []
        for idx, row in selected:
            case_id = f'{idx:03d}_{osp.splitext(row["img_name"])[0]}'
            item_row = dict(row)
            retain = bool(row.get('retain_object', False))
            item_row['editing_type_id'] = f"{row.get('object', '')}/retain={retain}"
            item_row['editing_instruction'] = str(row.get('target_text', ''))
            all_items.append((case_id, item_row))
            retain_labels.setdefault(case_id, retain)
        make_compare_sheet(all_items, args.out_dir, retain_labels,
                           cols=int(args.sheet_cols),
                           cell_width=int(args.sheet_cell_width),
                           max_cases=int(args.sheet_max_cases))
    except Exception as exc:
        print(f'[imba_aredit] contact sheet FAILED: {type(exc).__name__}: {exc}', flush=True)


if __name__ == '__main__':
    main()
