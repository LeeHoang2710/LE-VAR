"""
edit3 baseline over the CPAM dataset (docs/EDIT3_BASELINE.md): target-prompt edit stream from SOS(target),
soft retain on the inverted source K/V inside the mask, background blend. No refinement, nothing copied.

Variants per record (one forward each):
    base      blend + soft retain                 (the baseline)
    noretain  blend only                          (what the prompt alone does inside the mask)
    restore   two passes, no retain: the prompt places the new object in the loose blend_region; its mask T comes
              from cross-attention; everything outside T goes back to the source background (edit3_refine.py)
    retain          first a pass without retain to locate the new object T, then the same seed with soft retain for
                    the queries inside T only
    restore_retain  retain, then the background restoration of restore
    t2i       neither: plain Infinity on the target prompt, same seed (reference for "free" generation)

Outputs, same layout as tools/run_cpam_edit.py (so tools/score_edits.py and tools/montage_runs.py work):
    <out_dir>/<idx>_<stem>/{source,recon,mask_input}.png, <variant>_{edited,mask_pred,grid}.png
    <out_dir>/results.jsonl   one line per (record, variant); src_mass = per-scale mass on the source keys

A record of --data_file may set its own 'seed', 'src_prompt' and 'source_class' (scripts/name_test.sh).

Example: scripts/edit3_baseline.sh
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
from dataclasses import replace
from PIL import Image

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer,
                          encode_prompt, transform)
from run_cpam_edit import select_records, parse_bands, save_png, mask_png, mask_overlay, hstack, _floats
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import load_cpam_mask, transform_mask, dilate_mask, head_word, find_object_token_ids
from infinity.models.edit3_baseline import BaselineConfig, baseline_edit
from infinity.models.edit3_refine import BG_KV, fill_background, grow_mask, object_heat, object_mask, shift_fill, smooth_fill
from infinity.models.edit4_guide import Guide, guide_region, paste, scale_weights, warp_box
from infinity.models.edit4_match import source_latent

VARIANTS = dict(base=dict(blend=True, retain=True), noretain=dict(blend=True, retain=False),
                restore=dict(blend=True, retain=False), retain=dict(blend=True, retain=True),
                restore_retain=dict(blend=True, retain=True), t2i=dict(blend=False, retain=False))
_COMPOUND = {'teddy'}            # kept in front of the head noun: 'a standing teddy bear' -> 'teddy bear'


def source_class(rec) -> str:
    """Source object class for src_prompt='class', or '' if the data does not give it.
    A 'source_class' field in data.json wins. Otherwise the head noun of object_prompt, which names the TARGET
    object: it is the source class only when the object is kept (retain_object=true: pose / attribute edits).
    For replacements (zebra -> 'a horse') there is no source class: '' (the runner falls back to the null prompt)."""
    if rec.get('source_class'):
        return rec['source_class']
    if not rec.get('retain_object') or not rec.get('object_prompt'):
        return ''
    head = head_word(rec['object_prompt'])
    words = [w.strip('.,!?;:"\'').lower() for w in rec['object_prompt'].split()]
    j = words.index(head.lower()) if head.lower() in words else -1
    if j > 0 and words[j - 1] in _COMPOUND:
        head = f'{words[j - 1]} {head}'
    return head


def class_prompt(cls: str, template: str) -> str:
    """'dog' -> 'A photo of a dog.'; plural nouns ('parrots') get no article."""
    plural = cls.endswith('s') and not cls.endswith('ss')
    art = '' if plural else ('an ' if cls[0].lower() in 'aeiou' else 'a ')
    return template.format(art + cls)


def blend_region(mask_t: torch.Tensor, region: str, pad: float, mask_raw: torch.Tensor = None) -> torch.Tensor:
    """Region the edit may change. 'mask': the dilated mask | 'dilate': the input
    mask (mask_raw) dilated by pad instead of mask_dilate | 'bbox': its bounding box, grown on every side by
    pad * the longer box side | 'full': whole image | 'x0,y0,x1,y1': a box in image fractions (0..1)."""
    if region == 'mask':
        return mask_t
    if region == 'dilate':
        return dilate_mask(mask_raw, pad)
    H, W = mask_t.shape
    if region == 'full':
        return torch.ones_like(mask_t)
    if region == 'bbox':
        ys, xs = torch.where(mask_t > 0)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        g = int(round(pad * max(y1 - y0, x1 - x0)))
        y0, y1, x0, x1 = max(0, y0 - g), min(H, y1 + g), max(0, x0 - g), min(W, x1 + g)
    else:
        fx0, fy0, fx1, fy1 = (float(v) for v in region.split(','))
        assert 0 <= fx0 < fx1 <= 1 and 0 <= fy0 < fy1 <= 1, f'bad blend_region {region}'
        x0, y0, x1, y1 = int(fx0 * W), int(fy0 * H), int(fx1 * W), int(fy1 * H)
    out = torch.zeros_like(mask_t)
    out[y0:y1, x0:x1] = 1
    return out


def mask_box(m: torch.Tensor):
    """Bounding box (y0, x0, y1, x1) of a mask in image fractions."""
    ys, xs = torch.where(m > 0)
    H, W = m.shape
    return (int(ys.min()) / H, int(xs.min()) / W, (int(ys.max()) + 1) / H, (int(xs.max()) + 1) / W)


def make_guide(args, vae, vae_ss, inp, src_bits, mask_raw, mask_t, new_t):
    """Guide of edit4 (infinity/models/edit4_guide.py) and its image [1, 3, H, W].
    mask_raw / mask_t: the source object, exact / dilated; new_t: the new object T of the pass without retain."""
    obj, image, bits = mask_raw.float(), inp, src_bits
    if args.guide == 'box':
        old, new = mask_box(mask_raw), mask_box(new_t)
        obj = warp_box(obj[None, None], old, new, padding='zeros')[0, 0].clamp(0, 1)
        bg = shift_fill(inp, mask_t, ((mask_t > 0) & (obj < 0.5)).float())
        image = paste(warp_box(inp, old, new), bg, obj).to(inp.dtype)
        bits = vae.encode(image, scale_schedule=vae_ss)[3]
    region = guide_region(obj, new_t, tuple(vae_ss[-1][1:]), args.guide_pad)
    weights = scale_weights(parse_bands(args.guide_scales, one_based=True), _floats(args.guide_weights))
    return Guide(latent=source_latent(vae, bits, vae_ss), region=region, weights=weights), image


def build_parser():
    p = argparse.ArgumentParser()
    add_common_arguments(p)
    # dataset (same selection as tools/run_cpam_edit.py)
    p.add_argument('--data_root', type=str, default='data/CPAM/datasets/final_dataset_IMBA')
    p.add_argument('--data_file', type=str, default='data.json')
    p.add_argument('--out_dir', type=str, default='outputs/edit3_baseline')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--limit', type=int, default=-1)
    p.add_argument('--per_image', type=int, default=0)
    p.add_argument('--names', type=str, default='')
    p.add_argument('--retain_filter', type=str, default='', choices=['', 'true', 'false'])
    p.add_argument('--object_filter', type=str, default='', choices=['', 'foreground', 'background', 'object'])
    p.add_argument('--sample_mix', type=str, default='')
    p.add_argument('--variants', type=str, default='base', help='comma list of ' + ' / '.join(VARIANTS))
    p.add_argument('--overwrite', type=int, default=0, choices=[0, 1])
    p.add_argument('--only_idx', type=str, default='',
                   help='comma list of record indices (0-based); replaces every other record filter')
    # sampling
    p.add_argument('--top_k', type=int, default=900)
    p.add_argument('--top_p', type=float, default=0.97)
    # mask
    p.add_argument('--mask_dilate', type=float, default=0.1, help='CPAM mask_scale: kernel = mask_dilate * sqrt(area)')
    p.add_argument('--blend_region', type=str, default='mask',
                   help="where the edit may change the image: mask | dilate | bbox | full | x0,y0,x1,y1 (image fractions)")
    p.add_argument('--blend_pad', type=float, default=0.0, help='bbox: margin / longer box side; dilate: kernel / sqrt(mask area), as mask_dilate')
    p.add_argument('--keep_scales', type=int, default=0, help='copy the first N scales from the source (every variant)')
    p.add_argument('--src_mix', type=float, default=0.0, help='partial source copy of the scale after keep_scales (0..1)')
    p.add_argument('--src_mix_mode', type=str, default='bits', choices=['bits', 'lerp'])
    p.add_argument('--src_pos', type=str, default='same', choices=['same', 'box'],
                   help='retain variants: box = source key positions mapped from the old object box to the new one')
    p.add_argument('--src_exclude', type=float, default=0.0, help='retain queries ignore source keys this close (0..1)')
    # edit4 guide (retain variants)
    p.add_argument('--guide', type=str, default='none', choices=['none', 'source', 'box'],
                   help='pull the coarse object bits towards: the source image | the source object moved to the new box')
    p.add_argument('--guide_scales', type=str, default='3-6', help='1-based guided scales')
    p.add_argument('--guide_weights', type=str, default='0.5,0.4,0.3,0.2', help='one per guided scale, or one for all')
    p.add_argument('--guide_pad', type=float, default=0.3,
                   help='how far the guided region may leave the new object: kernel / sqrt(area), as mask_dilate')
    # variant restore
    p.add_argument('--obj_scales', type=str, default='7-13', help='1-based scales of the cross-attention object map')
    p.add_argument('--obj_layers', type=str, default='3-13', help='blocks of the cross-attention object map')
    p.add_argument('--obj_grabcut', type=int, default=1, choices=[0, 1], help='snap the object mask to image edges')
    p.add_argument('--obj_grow', type=int, default=1, choices=[0, 1],
                   help='restore: add object parts the attention misses (compare the edit with the restored background)')
    p.add_argument('--fill', type=str, default='shift', choices=['shift', 'smooth', 'none'],
                   help='what the vacated area starts from: shifted real background | smooth colours | the raw source')
    p.add_argument('--fill_start', type=int, default=10, help='1-based first scale where vacated tokens are sampled'
                   ' (14 = never: keep the prefill)')
    p.add_argument('--bg_kv', type=str, default='excl', choices=list(BG_KV), help='source background K/V, vacated tokens')
    p.add_argument('--q_thresh', type=float, default=0.0, help='retain query if area fraction of M > this')
    p.add_argument('--k_thresh', type=float, default=0.5, help="src_keys=object: source key if fraction of M > this")
    # soft retain
    p.add_argument('--retain_scales', type=str, default='', help='1-based inclusive scale bands, e.g. 4-13 (empty = all)')
    p.add_argument('--retain_layers', type=str, default='', help='block bands 0..depth-1, e.g. 3-15 (empty = all)')
    p.add_argument('--src_keys', type=str, default='all', choices=['all', 'object'])
    p.add_argument('--src_logit', type=float, default=0.0, help='logit bonus on source keys (1.39 = x4, -1.39 = x1/4)')
    p.add_argument('--retain_rows', type=str, default='eu', choices=['eu', 'e'])
    p.add_argument('--src_prompt', type=str, default='null', choices=['null', 'class', 'target'],
                   help="source row prompt: null | class ('A photo of a dog.', retain_object records; others -> null)"
                        " | target")
    p.add_argument('--src_class_template', type=str, default='A photo of {}.', help="class prompt; {} = 'a dog'")
    p.add_argument('--log_src_mass', type=int, default=1, choices=[0, 1])
    return p


def main():
    args = build_parser().parse_args()
    args.cfg = _floats(args.cfg)
    retain_scales = parse_bands(args.retain_scales, one_based=True)
    retain_layers = parse_bands(args.retain_layers, one_based=False)
    variants = [v.strip() for v in args.variants.split(',') if v.strip()]
    assert all(v in VARIANTS for v in variants), variants
    if args.guide != 'none' and not all(v in ('retain', 'restore_retain') for v in variants):
        raise ValueError('--guide needs the new object T: use the variants retain / restore_retain')
    device = 'cuda'
    os.makedirs(args.out_dir, exist_ok=True)

    with open(osp.join(args.data_root, args.data_file)) as f:
        records = json.load(f)
    todo = select_records(records, names=args.names, retain_filter=args.retain_filter,
                          object_filter=args.object_filter, sample_mix=args.sample_mix,
                          per_image=args.per_image, start=args.start, limit=args.limit)
    if args.only_idx.strip():
        todo = [(int(i), records[int(i)]) for i in args.only_idx.split(',') if i.strip()]
    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    print(f'[edit3] variants={variants} records={len(todo)} indices={[i for i, _ in todo]}', flush=True)
    with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    log_path = osp.join(args.out_dir, 'results.jsonl')
    for pos, (idx, rec) in enumerate(todo, 1):
        stem = osp.splitext(rec['img_name'])[0]
        mask_stem = rec.get('alter_mask') or stem
        kind = rec.get('object', 'foreground')
        prompt, seed = rec['target_text'], int(rec.get('seed', args.seed))
        rec_dir = osp.join(args.out_dir, f'{idx:03d}_{stem}')
        os.makedirs(rec_dir, exist_ok=True)
        print(f'[{pos}/{len(todo)}] index={idx} {rec["img_name"]} | {kind} | mask={mask_stem} | {prompt}')
        try:
            pil_img = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
            w0, h0 = pil_img.size
            tmpl = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
            tgt_h, tgt_w = dynamic_resolution_h_w[tmpl][args.pn]['pixel']
            scale_schedule = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[tmpl][args.pn]['scales']]
            vae_ss = ([(t, 2 * h, 2 * w) for t, h, w in scale_schedule] if args.apply_spatial_patchify
                      else scale_schedule)

            mask_np = load_cpam_mask(osp.join(args.data_root, 'masks', f'{mask_stem}.png'))
            if kind == 'background':
                mask_np = ~mask_np
            mask_t = torch.from_numpy(transform_mask(mask_np, tgt_h, tgt_w)).to(device)
            mask_raw = mask_t
            mask_t = dilate_mask(mask_t, 0.001 if kind == 'background' else args.mask_dilate)
            mask_arr = mask_t.float().cpu().numpy()
            blend_t = blend_region(mask_t, args.blend_region, args.blend_pad, mask_raw)
            blend_arr = blend_t.float().cpu().numpy()

            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_ss)[3]
                src_np = ((inp[0] + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
                if not osp.exists(osp.join(rec_dir, 'source.png')):
                    save_png(osp.join(rec_dir, 'source.png'), src_np)
                    save_png(osp.join(rec_dir, 'mask_input.png'), mask_png(mask_arr))
                text_cond = encode_prompt(text_tokenizer, text_encoder, prompt)
                src_prompt, src_text, src_cond = rec.get('src_prompt', args.src_prompt), '', None
                if src_prompt == 'class':
                    cls = source_class(rec)
                    if cls:
                        src_text = class_prompt(cls, args.src_class_template)
                        src_cond = encode_prompt(text_tokenizer, text_encoder, src_text)
                    else:
                        src_prompt = 'null'
                        print('  no source class for this record (not retain_object): source row uses the null prompt')
                elif src_prompt == 'target':
                    src_text = prompt
                print(f'  source row prompt: {src_prompt} {src_text!r}')

                for variant in variants:
                    prefix = osp.join(rec_dir, variant)
                    if osp.exists(prefix + '_edited.png') and not args.overwrite:
                        print(f'  skip {prefix}_edited.png')
                        continue
                    cfg = BaselineConfig(
                        cfg=args.cfg, tau=args.tau, top_k=args.top_k, top_p=args.top_p, seed=seed,
                        keep_scales=args.keep_scales, src_mix=args.src_mix, src_mix_mode=args.src_mix_mode,
                        src_exclude=args.src_exclude,
                        retain_scales=retain_scales, retain_layers=retain_layers, src_keys=args.src_keys,
                        src_logit=args.src_logit, retain_rows=args.retain_rows, src_prompt=src_prompt,
                        q_thresh=args.q_thresh, k_thresh=args.k_thresh, log_src_mass=bool(args.log_src_mass),
                        **VARIANTS[variant])
                    ids, layers = None, parse_bands(args.obj_layers, one_based=False)[0]
                    if variant in ('restore', 'retain', 'restore_retain'):
                        ids = find_object_token_ids(text_tokenizer, prompt, rec.get('object_prompt'), 'head')
                    obj_scales, q_t = parse_bands(args.obj_scales, one_based=True)[0], None
                    guide = guide_np = None
                    if variant in ('retain', 'restore_retain'):
                        free = baseline_edit(infinity, vae, scale_schedule, src_bits, text_cond, mask_t,
                                             replace(cfg, retain=False), src_text_cond=src_cond, blend_hw=blend_t,
                                             ca_token_ids=ids, ca_layers=layers)
                        q_t = object_mask(object_heat(free['ca_maps'], mask_t.shape, obj_scales), blend_t,
                                          free['edited'], grabcut=bool(args.obj_grabcut))
                        if args.src_pos == 'box':
                            cfg = replace(cfg, src_box=mask_box(mask_raw), dst_box=mask_box(q_t))
                        save_png(prefix + '_mask_query.png', mask_png(q_t.cpu().numpy()))
                        if args.guide != 'none':
                            guide, guide_np = make_guide(args, vae, vae_ss, inp, src_bits, mask_raw, mask_t, q_t)
                            guide_np = ((guide_np[0].float() + 1) * 127.5).clamp(0, 255).permute(1, 2, 0)
                            guide_np = guide_np.byte().cpu().numpy()
                            save_png(prefix + '_guide.png', hstack(
                                [guide_np, mask_overlay(guide_np, guide.region.float().cpu().numpy())]))
                    out = baseline_edit(infinity, vae, scale_schedule, src_bits, text_cond, mask_t, cfg,
                                        src_text_cond=src_cond, blend_hw=blend_t, ca_token_ids=ids, ca_layers=layers,
                                        q_hw=q_t, guide=guide)
                    changed = blend_arr                                          # where the edit differs from the source
                    if variant in ('restore', 'restore_retain'):
                        heat = object_heat(out['ca_maps'], mask_t.shape, obj_scales)
                        obj_t = object_mask(heat, blend_t, out['edited'], grabcut=bool(args.obj_grabcut))
                        if args.obj_grow:
                            bg = shift_fill(inp, mask_t, ((mask_t > 0) & (obj_t <= 0)).float())
                            bg = ((bg[0].float() + 1) * 127.5).clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()
                            obj_t = grow_mask(obj_t, heat, blend_t, mask_t, out['edited'], bg)
                        vac_t = ((mask_t > 0) & (obj_t <= 0)).float()
                        bg_bits = src_bits
                        if args.fill != 'none':
                            bg = shift_fill(inp, mask_t, vac_t) if args.fill == 'shift' else smooth_fill(inp, mask_t)
                            bg_bits = vae.encode(bg, scale_schedule=vae_ss)[3]
                        save_png(prefix + '_pass1.png', out['edited'])
                        out.update(fill_background(infinity, vae, scale_schedule, bg_bits, out['codes'], obj_t, mask_t,
                                                   cfg, bg_kv=args.bg_kv, fill_start=args.fill_start - 1,
                                                   out_bits=src_bits))
                        save_png(prefix + '_mask_obj.png', mask_png(obj_t.cpu().numpy()))
                        changed = ((mask_t > 0) | (obj_t > 0)).float().cpu().numpy()

                    save_png(prefix + '_edited.png', out['edited'])
                    save_png(prefix + '_mask_pred.png', mask_png(changed))      # region the edit could change
                    if not osp.exists(osp.join(rec_dir, 'recon.png')):
                        save_png(osp.join(rec_dir, 'recon.png'), out['recon'])
                    save_png(prefix + '_grid.png', hstack([src_np, out['recon'], mask_overlay(src_np, changed)]
                                                          + ([] if guide_np is None else [guide_np])
                                                          + [out['edited']]))

                    m_px = changed > 0.5
                    diff = np.abs(out['edited'].astype(np.float32) - src_np.astype(np.float32)).mean(-1)
                    change_in = float(diff[m_px].mean()) if m_px.any() else 0.0
                    change_out = float(diff[~m_px].mean()) if (~m_px).any() else 0.0
                    area_in, area = float((mask_arr > 0.5).mean()), float(m_px.mean())
                    mass = [None if np.isnan(x) else round(x, 4) for x in out['src_mass']]
                    g_diff = [None if np.isnan(x) else round(x, 4) for x in out['guide_diff']]
                    with open(log_path, 'a') as f:
                        f.write(json.dumps(dict(
                            idx=idx, img_name=rec['img_name'], mask=mask_stem, kind=kind,
                            retain_object=bool(rec.get('retain_object')), target_text=prompt,
                            object_prompt=rec.get('object_prompt'), variant=variant, seed=seed,
                            pixel=[tgt_h, tgt_w], mask_area_input=area_in, mask_area_pred=area,
                            change_in=change_in, change_out=change_out, src_mass=mass,
                            guide=args.guide, guide_diff=g_diff,
                            src_prompt=src_prompt, src_prompt_text=src_text,
                            edited=prefix + '_edited.png', mask_pred=prefix + '_mask_pred.png')) + '\n')
                    print(f'  saved {prefix}_edited.png  (change in/out {change_in:.1f}/{change_out:.1f}; '
                          f'src mass per scale {mass})', flush=True)
        except Exception:
            traceback.print_exc()
            print(f'  FAILED record {idx} ({rec["img_name"]})')
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
