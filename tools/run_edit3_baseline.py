"""
edit3 baseline over the CPAM dataset (docs/EDIT3_BASELINE.md): target-prompt edit stream from SOS(target),
soft retain on the inverted source K/V inside the mask, background blend. No refinement, nothing copied.

Variants per record (one forward each):
    base      blend + soft retain                 (the baseline)
    noretain  blend only                          (what the prompt alone does inside the mask)
    t2i       neither: plain Infinity on the target prompt, same seed (reference for "free" generation)

Outputs, same layout as tools/run_cpam_edit.py (so tools/score_edits.py and tools/montage_runs.py work):
    <out_dir>/<idx>_<stem>/{source,recon,mask_input}.png, <variant>_{edited,mask_pred,grid}.png
    <out_dir>/results.jsonl   one line per (record, variant); src_mass = per-scale mass on the source keys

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
from PIL import Image

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer,
                          encode_prompt, transform)
from run_cpam_edit import select_records, parse_bands, save_png, mask_png, mask_overlay, hstack, _floats
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import load_cpam_mask, transform_mask, dilate_mask, head_word
from infinity.models.edit3_baseline import BaselineConfig, baseline_edit

VARIANTS = dict(base=dict(blend=True, retain=True), noretain=dict(blend=True, retain=False),
                t2i=dict(blend=False, retain=False))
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
    # sampling
    p.add_argument('--top_k', type=int, default=900)
    p.add_argument('--top_p', type=float, default=0.97)
    # mask
    p.add_argument('--mask_dilate', type=float, default=0.1, help='CPAM mask_scale: kernel = mask_dilate * sqrt(area)')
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
    device = 'cuda'
    os.makedirs(args.out_dir, exist_ok=True)

    with open(osp.join(args.data_root, args.data_file)) as f:
        records = json.load(f)
    todo = select_records(records, names=args.names, retain_filter=args.retain_filter,
                          object_filter=args.object_filter, sample_mix=args.sample_mix,
                          per_image=args.per_image, start=args.start, limit=args.limit)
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
        prompt = rec['target_text']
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
            mask_t = dilate_mask(mask_t, 0.001 if kind == 'background' else args.mask_dilate)
            mask_arr = mask_t.float().cpu().numpy()

            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_ss)[3]
                src_np = ((inp[0] + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
                if not osp.exists(osp.join(rec_dir, 'source.png')):
                    save_png(osp.join(rec_dir, 'source.png'), src_np)
                    save_png(osp.join(rec_dir, 'mask_input.png'), mask_png(mask_arr))
                text_cond = encode_prompt(text_tokenizer, text_encoder, prompt)
                src_prompt, src_text, src_cond = args.src_prompt, '', None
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
                        cfg=args.cfg, tau=args.tau, top_k=args.top_k, top_p=args.top_p, seed=args.seed,
                        retain_scales=retain_scales, retain_layers=retain_layers, src_keys=args.src_keys,
                        src_logit=args.src_logit, retain_rows=args.retain_rows, src_prompt=src_prompt,
                        q_thresh=args.q_thresh, k_thresh=args.k_thresh, log_src_mass=bool(args.log_src_mass),
                        **VARIANTS[variant])
                    out = baseline_edit(infinity, vae, scale_schedule, src_bits, text_cond, mask_t, cfg,
                                        src_text_cond=src_cond)

                    save_png(prefix + '_edited.png', out['edited'])
                    save_png(prefix + '_mask_pred.png', mask_png(mask_arr))       # the mask is fixed: M = M_0
                    if not osp.exists(osp.join(rec_dir, 'recon.png')):
                        save_png(osp.join(rec_dir, 'recon.png'), out['recon'])
                    save_png(prefix + '_grid.png', hstack([src_np, out['recon'], mask_overlay(src_np, mask_arr),
                                                           out['edited']]))

                    m_px = mask_arr > 0.5
                    diff = np.abs(out['edited'].astype(np.float32) - src_np.astype(np.float32)).mean(-1)
                    change_in = float(diff[m_px].mean()) if m_px.any() else 0.0
                    change_out = float(diff[~m_px].mean()) if (~m_px).any() else 0.0
                    area = float(m_px.mean())
                    mass = [None if np.isnan(x) else round(x, 4) for x in out['src_mass']]
                    with open(log_path, 'a') as f:
                        f.write(json.dumps(dict(
                            idx=idx, img_name=rec['img_name'], mask=mask_stem, kind=kind,
                            retain_object=bool(rec.get('retain_object')), target_text=prompt,
                            object_prompt=rec.get('object_prompt'), variant=variant,
                            pixel=[tgt_h, tgt_w], mask_area_input=area, mask_area_pred=area,
                            change_in=change_in, change_out=change_out, src_mass=mass,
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
