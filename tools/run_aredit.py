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
from infinity.models.cpam_editor import load_cpam_mask, transform_mask, dilate_mask, find_object_token_ids
from infinity.models.aredit_editor import (AREditConfig, CADiffConfig, aredit_edit, adaptive_aredit_edit,
                                           ca_diff_edit, derive_neutral_source_prompt)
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
                        choices=['standard', 'adaptive', 'ca_diff'],
                        help='standard: original AREdit reproduction; adaptive: retain=true scale3/4 + cell mask '
                             'pipeline; ca_diff: cross-attention-difference mask (MLN-style) + AREdit reassembly')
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
    parser.add_argument('--ca_diff_scales', type=str, default='4,5,6,13',
                        help="1-based scales whose source-vs-target CA differences are recorded "
                             "(comma list, or 'all'; default 4,5,6,13)")
    parser.add_argument('--ca_diff_layer_start', type=int, default=3,
                        help='first 0-based Infinity block used for CA difference (MLN default: 3)')
    parser.add_argument('--ca_diff_layer_end', type=int, default=27,
                        help='exclusive 0-based Infinity block end for CA difference (MLN default: 27)')
    parser.add_argument('--ca_diff_quantile', type=float, default=0.80,
                        help='threshold quantile on normalized CA-diff map (0.80 = top ~20%% edit cells)')
    parser.add_argument('--ca_diff_token_mode', type=str, default='all',
                        choices=['all', 'shared', 'unmatched'],
                        help='prompt tokens included in the CA difference (aligned shared/unmatched/all)')
    parser.add_argument('--ca_diff_edit_mask_scale', type=int, default=13,
                        help='1-based scale whose CA-diff mask is resized to all edit scales; 0=per-scale')
    parser.add_argument('--ca_diff_mask_combine', type=str, default='none',
                        choices=['none', 'given', 'bound'],
                        help='combine CA-diff mask with input mask: none (paper-like), given, or dilated bound')
    parser.add_argument('--ca_diff_drop_gate', type=int, default=0, choices=[0, 1],
                        help='if 1, also require AREdit probability drop > tau_drop inside CA-diff mask')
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
    dcfg = CADiffConfig(
        scales=tuple(ca_diff_scale_labels), layer_start=args.ca_diff_layer_start,
        layer_end=args.ca_diff_layer_end, quantile=args.ca_diff_quantile,
        token_mode=args.ca_diff_token_mode, edit_mask_scale=args.ca_diff_edit_mask_scale,
        mask_combine=args.ca_diff_mask_combine, drop_gate=bool(args.ca_diff_drop_gate),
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

    if args.edit_pipeline == 'ca_diff' and not (
            args.source_prompt or sp_by_idx or sp_by_image
            or args.source_prompt_mode in ('neutral', 'target')):
        raise ValueError(
            'PIPELINE=ca_diff requires source prompts; pass '
            '--source_prompt_file docs/source_prompts_imba42.json (or --source_prompt / '
            '--source_prompt_mode neutral)')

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

            if args.edit_pipeline == 'ca_diff' and not source_prompt:
                raise ValueError(f'ca_diff pipeline needs a source prompt for record {idx}')
            src_ids = _token_ids(text_tokenizer, source_prompt) if source_prompt else None
            tgt_ids = _token_ids(text_tokenizer, prompt)
            cue_ids = None
            if args.edit_pipeline == 'adaptive':
                if args.adaptive_ca_tokens == 'all':
                    cue_ids = list(range(max(len(tgt_ids) - 1, 1)))
                else:
                    cue_ids = find_object_token_ids(text_tokenizer, prompt, obj_prompt,
                                                    mode=args.adaptive_ca_tokens)
                print(f'  adaptive ref={args.ref_conditioning} approach={args.approach} '
                      f'cue_tokens={len(cue_ids) if cue_ids is not None else 0}', flush=True)
            elif args.edit_pipeline == 'ca_diff':
                print(f'  ca_diff source_prompt={source_prompt!r} scales={ca_diff_scale_labels} '
                      f'layers=[{args.ca_diff_layer_start},{args.ca_diff_layer_end}) '
                      f'q={args.ca_diff_quantile} mask_scale={args.ca_diff_edit_mask_scale} '
                      f'combine={args.ca_diff_mask_combine}', flush=True)
            else:
                print(f'  source_prompt={source_prompt if source_prompt else "(null prompt)"!r}', flush=True)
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
                                       special_ids=special_ids)
                else:
                    src_text_cond = encode_prompt(text_tokenizer, text_encoder, source_prompt) if source_prompt else None
                    out = aredit_edit(infinity, vae, scale_schedule, vae_scale_schedule, src_bits,
                                      src_text_cond, tgt_text_cond, mask_t, cfg,
                                      src_token_ids=src_ids, tgt_token_ids=tgt_ids)

            src_np = ((inp[0] + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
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
                    ca_diff_token_mode=args.ca_diff_token_mode if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_edit_mask_scale=args.ca_diff_edit_mask_scale if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_mask_combine=args.ca_diff_mask_combine if args.edit_pipeline == 'ca_diff' else None,
                    ca_diff_drop_gate=args.ca_diff_drop_gate if args.edit_pipeline == 'ca_diff' else None,
                    scale_edit_frac=[x['edit_frac'] for x in out['scales']],
                    scale_drop_mean=[x['drop_mean'] for x in out['scales']],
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


if __name__ == '__main__':
    main()
