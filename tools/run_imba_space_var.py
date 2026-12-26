"""Run SPACE-VAR (contrast-gate methodology) on IMBA with new source prompts.

Method (PIE-Bench best-result SPACE-VAR):
  scales 1-7 edit, scales 8-13 refine
  rows E(target), U(null), C(source prompt on edit prefix), S(source prompt prefix)
  contrast gate e=|Q_t-Q_s|; A=0.8/0.2 source anchor; mask gate M_eff
  w = clip(M_eff * EDIT_STRENGTH * min(1, e/CONTRAST_GATE), 0, 1)
  Q_edit = A + w*(Q_cfg - A)
  simple CGMA source attention outside mask, lambda=0.25
  exact source residual outside edit mask

IMBA specifics:
  - source prompt = manually labeled prompt in data/IMBA/source_prompts.json
  - object=background masks are inverted (edit complement)
  - retain_object is only for filtering/reporting; rule is unified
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
from infinity.models.space_var_editor import SpaceVarConfig, space_var_edit
from infinity.models.pie_mask_utils import overlay_mask_on_source
from run_pie_space_var import make_compare_sheet


def build_parser():
    p = argparse.ArgumentParser()
    add_common_arguments(p)
    p.add_argument('--data_root', default='data/IMBA/final_dataset_IMBA')
    p.add_argument('--source_prompt_file', default='data/IMBA/source_prompts.json')
    p.add_argument('--out_dir', default='outputs/imba_space_var')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--limit', type=int, default=-1)
    p.add_argument('--ids', type=str, default='',
                   help='comma list of IMBA indices or image stems')
    p.add_argument('--retain_filter', type=str, default='all',
                   choices=['all', 'true', 'false'])
    p.add_argument('--object_filter', type=str, default='all',
                   choices=['all', 'foreground', 'background', 'object'])
    p.add_argument('--overwrite', type=int, default=0)
    # SPACE-VAR / contrast-gate settings
    p.add_argument('--gate_mode', type=str, default='contrast',
                   choices=['contrast', 'shift'])
    p.add_argument('--source_rho', type=float, default=0.80)
    p.add_argument('--edit_strength', type=float, default=1.0,
                   help='SPACE-VAR contrast-gate blend strength')
    p.add_argument('--contrast_gate', type=float, default=0.05)
    p.add_argument('--use_soft_edit', type=int, default=1)
    p.add_argument('--use_residual_gate', type=int, default=1)
    p.add_argument('--use_cgma', type=int, default=1)
    p.add_argument('--cgma_lambda', type=float, default=0.25)
    p.add_argument('--use_dynamic_mask', type=int, default=0,
                   help='0 = original PIE best-result fixed mask; 1 = later dynamic support')
    p.add_argument('--top_k', type=int, default=900)
    p.add_argument('--top_p', type=float, default=0.97)
    # contact sheets
    p.add_argument('--sheet_cols', type=int, default=3)
    p.add_argument('--sheet_cell_width', type=int, default=900)
    p.add_argument('--sheet_max_cases', type=int, default=9)
    return p


def _resolve_paths(data_root, source_prompt_file):
    data_cands = [data_root, os.environ.get('IMBA_DATA_ROOT', ''),
                  'data/IMBA/final_dataset_IMBA', 'datasets/final_dataset_IMBA',
                  '/workspace/LE-VAR/data/IMBA/final_dataset_IMBA',
                  '/workspace/LE-VAR/datasets/final_dataset_IMBA',
                  '/home/ubuntu/Hoang/Research/LE-VAR/datasets/final_dataset_IMBA']
    data_root = None
    for c in data_cands:
        if c and osp.isfile(osp.join(c, 'data.json')):
            data_root = c
            break
    if data_root is None:
        raise FileNotFoundError('IMBA data_root not found; pass --data_root')
    prompt_cands = [source_prompt_file, 'data/IMBA/source_prompts.json',
                    '/home/ubuntu/Hoang/imba_bench_viewer/source_prompts.json']
    prompt_file = None
    for c in prompt_cands:
        if c and osp.isfile(c):
            prompt_file = c
            break
    if prompt_file is None:
        raise FileNotFoundError('new source_prompts.json not found; pass --source_prompt_file')
    return data_root, prompt_file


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
    return (torch.cat(kv_compact, dim=0), lens, cu, ltext)


def main():
    args = build_parser().parse_args()
    device = 'cuda'
    data_root, prompt_file = _resolve_paths(args.data_root, args.source_prompt_file)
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

    cfg = SpaceVarConfig(
        edit_end=7,
        source_rho=float(args.source_rho),
        gate_mode=str(args.gate_mode),
        edit_strength=float(args.edit_strength),
        contrast_gate=float(args.contrast_gate),
        use_soft_edit=bool(args.use_soft_edit),
        use_residual_gate=bool(args.use_residual_gate),
        use_dynamic_mask=bool(args.use_dynamic_mask),
        dyn_start=3,
        dyn_tau=0.5,
        dyn_dilate=16,
        gate_dilate=0,
        gate_blur=0,
        use_cgma=bool(args.use_cgma),
        cgma_lambda=float(args.cgma_lambda),
        cfg=float(args.cfg), tau=float(args.tau),
        top_k=int(args.top_k), top_p=float(args.top_p), seed=int(args.seed))

    print(f'[imba_space_var] data={data_root} prompts={prompt_file} cases={len(selected)} '
          f'gate_mode={cfg.gate_mode} edit_strength={cfg.edit_strength} '
          f'contrast_gate={cfg.contrast_gate} source_rho={cfg.source_rho} '
          f'cgma={cfg.use_cgma}(lam={cfg.cgma_lambda}) '
          f'dynamic_mask={cfg.use_dynamic_mask}', flush=True)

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
            roi = _resize_mask(_load_imba_mask(mask_path), H, W)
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
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                src_cond = _encode_prompt(text_tokenizer, text_encoder, source_prompt)
                tgt_cond = _encode_prompt(text_tokenizer, text_encoder, target_prompt)
                mask_t = torch.from_numpy(mask_np.astype(np.float32)).to(device)
                out = space_var_edit(infinity, vae, scale_schedule, vae_scale_schedule,
                                     src_bits, src_cond, tgt_cond, mask_t, cfg)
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
            Image.fromarray((mask_np.astype(np.uint8) * 255)).save(osp.join(rec_dir, 'mask.png'))
            retain = bool(row.get('retain_object', False))
            meta = dict(case_id=case_id, imba_index=int(idx), img_name=row['img_name'],
                        object=row.get('object'), retain_object=retain,
                        alter_mask=row.get('alter_mask'),
                        source_prompt=source_prompt, target_prompt=target_prompt,
                        mask_edit_area=float(mask_np.mean()),
                        config=dict(gate_mode=cfg.gate_mode, edit_end=cfg.edit_end,
                                    source_rho=cfg.source_rho,
                                    edit_strength=cfg.edit_strength,
                                    contrast_gate=cfg.contrast_gate,
                                    use_soft_edit=cfg.use_soft_edit,
                                    use_residual_gate=cfg.use_residual_gate,
                                    use_dynamic_mask=cfg.use_dynamic_mask,
                                    use_cgma=cfg.use_cgma,
                                    cgma_lambda=cfg.cgma_lambda,
                                    cfg=cfg.cfg, tau=cfg.tau,
                                    top_k=cfg.top_k, top_p=cfg.top_p,
                                    seed=cfg.seed),
                        scales=out.get('scales', []))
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

    print(f'[imba_space_var] done: ok={n_ok} skip={n_skip} fail={n_fail}', flush=True)
    try:
        all_items = []
        for idx, row in selected:
            case_id = f'{idx:03d}_{osp.splitext(row["img_name"])[0]}'
            retain = bool(row.get('retain_object', False))
            item_row = dict(row)
            item_row['editing_type_id'] = f"{row.get('object', '')}/retain={retain}"
            item_row['editing_instruction'] = str(row.get('target_text', ''))
            all_items.append((case_id, item_row))
            retain_labels.setdefault(case_id, retain)
        make_compare_sheet(all_items, args.out_dir, retain_labels,
                           cols=int(args.sheet_cols),
                           cell_width=int(args.sheet_cell_width),
                           max_cases=int(args.sheet_max_cases))
    except Exception as exc:
        print(f'[imba_space_var] contact sheet FAILED: {type(exc).__name__}: {exc}', flush=True)


if __name__ == '__main__':
    main()
