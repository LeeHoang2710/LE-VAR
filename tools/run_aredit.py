"""AREdit reproduction runner adapted to CPAM inputs: source image + source mask + target prompt.

Implements the AREdit pipeline (Training-Free Text-Guided Image Editing with Visual Autoregressive
Model): source cache pass with source prompt, reuse first gamma scales from source bits, per-position
per-bit probability-drop mask M_k = (P_src[R_k] - P_tgt[R_k]) > tau, bit reassembly, and optional
prompt-aligned cross-attention control at early scales.

Usage:
    VARIANTS=... is not needed; see scripts/aredit_repro.sh
"""
import argparse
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
from PIL import Image

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer,
                          encode_prompt, transform)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import load_cpam_mask, transform_mask, dilate_mask
from infinity.models.aredit_editor import AREditConfig, aredit_edit, derive_neutral_source_prompt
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


def _load_source_prompt_file(path):
    """Load source prompts from JSON: {'by_image': {...}, 'records': [{idx,img_name,source_prompt}]},
    or a plain dict mapping img_name / str(idx) -> prompt."""
    if not path:
        return {}, {}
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
    print(f'[aredit] records={len(todo)} indices={[i for i, _ in todo]} gamma={args.aredit_gamma} '
          f'tau_drop={args.aredit_tau_drop} cfg={args.cfg} mask_mode={args.aredit_mask_mode} '
          f'bound={args.aredit_mask_bound} attention_control={args.attention_control}', flush=True)
    with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)

    cfg = AREditConfig(
        gamma=args.aredit_gamma, tau_drop=args.aredit_tau_drop, cfg=_parse_cfg(args.cfg),
        tau_temp=args.tau, top_k=args.top_k, top_p=args.top_p, seed=args.seed,
        mask_mode=args.aredit_mask_mode, mask_bound=args.aredit_mask_bound,
        attention_control=bool(args.attention_control),
        attention_control_max_res=args.attention_control_max_res,
        source_prompt_mode=args.source_prompt_mode,
    )

    log_path = osp.join(args.out_dir, 'results.jsonl')
    for pos, (idx, rec) in enumerate(todo, 1):
        stem = osp.splitext(rec['img_name'])[0]
        mask_stem = rec.get('alter_mask') or stem
        kind = rec.get('object', 'foreground')
        prompt = rec['target_text']
        obj_prompt = rec.get('object_prompt')
        rec_dir = osp.join(args.out_dir, f'{idx:03d}_{stem}')
        os.makedirs(rec_dir, exist_ok=True)
        if osp.exists(osp.join(rec_dir, 'edited.png')) and not args.overwrite:
            print(f'  skip {rec_dir}/edited.png')
            continue
        print(f'[{pos}/{len(todo)}] index={idx} {rec["img_name"]} | {kind} | {prompt}', flush=True)
        try:
            if args.source_prompt:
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

            src_ids = _token_ids(text_tokenizer, source_prompt) if source_prompt else None
            tgt_ids = _token_ids(text_tokenizer, prompt)
            print(f'  source_prompt={source_prompt if source_prompt else "(null prompt)"!r}', flush=True)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                src_text_cond = encode_prompt(text_tokenizer, text_encoder, source_prompt) if source_prompt else None
                tgt_text_cond = encode_prompt(text_tokenizer, text_encoder, prompt)
                out = aredit_edit(infinity, vae, scale_schedule, vae_scale_schedule, src_bits,
                                  src_text_cond, tgt_text_cond, mask_t, cfg,
                                  src_token_ids=src_ids, tgt_token_ids=tgt_ids)

            src_np = ((inp[0] + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
            save_png(osp.join(rec_dir, 'source.png'), src_np)
            save_png(osp.join(rec_dir, 'mask_input.png'), mask_png(mask_t.float().cpu().numpy()))
            save_png(osp.join(rec_dir, 'recon.png'), out['recon'])
            save_png(osp.join(rec_dir, 'edited.png'), out['edited'])
            save_png(osp.join(rec_dir, 'mask_allowed.png'), mask_png(out['mask']))
            save_png(osp.join(rec_dir, 'grid.png'), hstack([
                src_np, out['recon'], mask_overlay(src_np, out['mask0']),
                mask_overlay(src_np, out['mask'], color=(0, 200, 0)), out['edited']]))

            # per-scale AREdit editable-token maps
            tiles = []
            arrays = {f'edit_s{si}': m for si, m in enumerate(out['mask_maps'])}
            arrays['mask_allowed'] = out['mask'].astype(np.float32)
            arrays['mask0'] = out['mask0'].astype(np.float32)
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

            if args.trajectory:
                save_trajectory(osp.join(rec_dir, 'aredit'), osp.join(rec_dir, 'source.png'),
                                osp.join(rec_dir, 'edited.png'),
                                mask_png(mask_t.float().cpu().numpy()), idx, 'aredit', prompt,
                                vae, tgt_h, tgt_w, vae_scale_schedule, device)

            m_px = np.array(Image.fromarray(mask_png(out['mask'])).resize(
                (src_np.shape[1], src_np.shape[0]), Image.NEAREST)) > 127
            diff = np.abs(out['edited'].astype(np.float32) - src_np.astype(np.float32)).mean(-1)
            change_in = float(diff[m_px].mean()) if m_px.any() else 0.0
            change_out = float(diff[~m_px].mean()) if (~m_px).any() else 0.0
            with open(log_path, 'a') as f:
                f.write(json.dumps(dict(
                    idx=idx, img_name=rec['img_name'], mask=mask_stem, kind=kind,
                    target_text=prompt, object_prompt=obj_prompt,
                    source_prompt=source_prompt if source_prompt else '(null)',
                    source_prompt_source=source_prompt_source,
                    source_prompt_mode=args.source_prompt_mode,
                    gamma=args.aredit_gamma, tau_drop=args.aredit_tau_drop,
                    cfg=args.cfg, tau=args.tau, mask_mode=args.aredit_mask_mode,
                    mask_bound=args.aredit_mask_bound, attention_control=args.attention_control,
                    mask_area_input=float((mask_np > 0).mean()),
                    mask_area_allowed=float((out['mask'] > 0.5).mean()),
                    scale_edit_frac=[x['edit_frac'] for x in out['scales']],
                    scale_drop_mean=[x['drop_mean'] for x in out['scales']],
                    align_pairs=len(out['align_map']),
                    change_in=change_in, change_out=change_out,
                    edited=osp.join(rec_dir, 'edited.png'),
                )) + '\n')
            print(f'  saved {rec_dir}/edited.png | mask {float((out["mask"] > 0.5).mean()):.3f} | '
                  f'change in/out {change_in:.1f}/{change_out:.1f} | edit frac '
                  f'{[round(x["edit_frac"], 3) for x in out["scales"]]}', flush=True)
        except Exception:
            traceback.print_exc()
            print(f'  FAILED record {idx} ({rec["img_name"]})', flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
