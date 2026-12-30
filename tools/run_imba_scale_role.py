#!/usr/bin/env python3
"""Run the editor on IMBA: --method twin (docs/TWIN_EDIT.md) or staged (docs/SCALE_ROLE_EDIT.md).

GPU:  bash scripts/imba_scale_role.sh
CPU:  python3 tools/run_imba_scale_role.py --cpu_threads 20 --weights DIR --ids 0,40 --out_dir DIR
      (slow, for a few cases; lowers its own priority and stops if memory runs low)

The settings follow the edit kind, which is read from the prompts. Any config field can be changed for
the whole run: --set source_scales=0 --set grow=0.1
Without --sam there is no draft/place/refine: each case gets one plain run.
"""
import argparse
import dataclasses
import gc
import json
import os
import os.path as osp
import sys
import time
import traceback

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path[:0] = [ROOT, osp.join(ROOT, 'tools')]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default='weights')
    p.add_argument('--model', default='2b', choices=['2b', '8b'])
    p.add_argument('--data_root', default='data/IMBA/final_dataset_IMBA')
    p.add_argument('--source_prompt_file', default='data/IMBA/source_prompts.json')
    p.add_argument('--out_dir', default='outputs/imba_scale_role')
    p.add_argument('--ids', default='', help='comma list of IMBA indices (default: all)')
    p.add_argument('--overwrite', type=int, default=0)
    p.add_argument('--sam', default='', help='SAM 2.1 folder (transformers format); enables drafts')
    p.add_argument('--method', default='twin', choices=['twin', 'staged'])
    p.add_argument('--seeds', default='', help='comma list (default: 0,1,2 for twin, 0 for staged)')
    p.add_argument('--pick', default='', help='chosen seed per case, e.g. 0:6,9:7 (default: first usable)')
    p.add_argument('--small_change_ids', default='', help='cases that keep the pose, e.g. 40')
    p.add_argument('--prompts', default='', help='JSON {id: [source, target]} replacing the IMBA prompts')
    p.add_argument('--colour', type=float, default=0.8, help='colour matching of a moved object, 0..1')
    p.add_argument('--size', default='', help='manual resize per case, e.g. 0:0.85')
    p.add_argument('--lift', default='', help='height above the ground per case, e.g. 1:0.1 (jumps)')
    p.add_argument('--drafts_only', type=int, default=0, help='1: save the placed drafts, skip refine')
    p.add_argument('--set', action='append', default=[], metavar='FIELD=VALUE')
    p.add_argument('--cpu_threads', type=int, default=0)
    p.add_argument('--max_rss_gb', type=float, default=22)
    p.add_argument('--min_free_gb', type=float, default=22)
    return p.parse_args()


def overrides(cls, items):
    types, out = {f.name: type(f.default) for f in dataclasses.fields(cls)}, {}
    for it in items:
        k, v = it.split('=', 1)
        if k == 'sampled':                                       # scales, e.g. sampled=3,4 or sampled=
            out[k] = tuple(int(x) for x in v.split(',') if x)
            continue
        if types.get(k) not in (int, float):
            raise SystemExit(f'unknown or unsupported option: {k}')
        out[k] = types[k](v)
    return out


def object_positions(tokens, content, object_prompt):
    """Target-prompt tokens that name the edited object; all content words if none match."""
    from infinity.models.pie_mask_utils import DEFAULT_STOPWORDS
    import re
    want = [w for w in re.findall(r'[a-z0-9]+', (object_prompt or '').lower())
            if w not in DEFAULT_STOPWORDS]
    words, cur = [], None                                        # group pieces into words
    for i, t in enumerate(tokens):
        if t.startswith('▁') or cur is None:
            cur = [[], '']
            words.append(cur)
        cur[0].append(i)
        cur[1] += re.sub(r'[^a-z0-9]', '', t.lower())
    hit = [i for pos, w in words for i in pos if w in want and i in set(content)]
    return hit or list(content)


def run_twin(model, vae, sched, image, source, target, mask, kind, cutout, seeds, colour, changes, drafts_only):
    """twin_edit with the result fields the runners save."""
    from infinity.models.twin_edit import TwinConfig, twin_edit
    r = twin_edit(model, vae, sched, image, source, target, mask, kind=kind, cutout=cutout,
                  cfg=TwinConfig(seeds=tuple(seeds), colour=colour, extra=changes),
                  drafts_only=drafts_only and kind in ('move', 'replace'))
    r.pop('redraw', None), r.pop('tries', None)                  # only for experiments
    shots = r.get('shots', {})
    r['drafts'] = [dict(seed=k, draft=shots[k], note={}) for k in ('target', 'twin', 'placed', 'plate') if k in shots]
    blank = image.new_zeros(image.shape[1:]).byte().cpu().numpy()
    return dict(dict(edited=None, recon=((image + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy(),
                     area=blank, maps={}, scales=[]), note=r['log'], **r)


def load(a):
    """Returns (collect_cases, encode_prompts, load_models, device, transform_mask)."""
    argv = sys.argv
    if a.cpu_threads:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.argv = ['x', '--weights', a.weights, '--data_root', a.data_root,
                '--source_prompt_file', a.source_prompt_file,
                '--threads', str(a.cpu_threads or 8),
                '--max_rss_gb', str(a.max_rss_gb if a.cpu_threads else 1e6),
                '--min_free_gb', str(a.min_free_gb if a.cpu_threads else 0)]
    import dump_cross_attention as D                             # guard, loaders, prompt encoding
    sys.argv = argv
    return D


def load_models(D, a):
    import torch
    big = a.model == '8b'
    device = 'cuda' if D.CUDA else 'cpu'
    patch = int(big)
    vae = D.load_visual_tokenizer(argparse.Namespace(
        vae_type=14 if big else 32, apply_spatial_patchify=patch,
        vae_path=osp.join(a.weights, 'infinity_vae_d56_f8_14_patchify.pth' if big
                          else 'infinity_vae_d32reg.pth')))
    if device == 'cuda':
        if big:
            raise SystemExit('8b: use the 2b model first; the 8b loader is not wired in this runner')
        vae = vae.cuda()
    old = torch.nn.Module.load_state_dict
    if device == 'cpu':                                          # keep the weights memory-mapped
        torch.nn.Module.load_state_dict = (
            lambda self, state_dict, strict=True, assign=False: old(self, state_dict, strict=strict, assign=True))
    try:
        model = D.load_infinity(
            rope2d_each_sa_layer=1, rope2d_normalized_by_hw=2, use_scale_schedule_embedding=0,
            pn='1M', use_bit_label=1, add_lvl_embeding_only_first_block=1,
            model_path=osp.join(a.weights, 'infinity_2b_reg.pth'), vae=vae, device=device,
            model_kwargs=dict(depth=32, embed_dim=2048, num_heads=16, drop_path_rate=0.1,
                              mlp_ratio=4, block_chunks=8),
            text_channels=2048, bf16=device == 'cuda')
    finally:
        torch.nn.Module.load_state_dict = old
    gc.collect()
    return vae.eval(), model.eval(), device


def main():
    a = parse()
    if a.model == '8b':
        raise SystemExit('only the 2b model is supported for now')
    D = load(a)
    import numpy as np
    import torch
    from PIL import Image
    from infinity.models.scale_role_editor import ScaleRoleConfig
    from infinity.models.scale_role_pipeline import edit_image, edit_kind, recipe
    changes = overrides(ScaleRoleConfig, a.set)
    seeds = [int(x) for x in (a.seeds or ('0,1,2' if a.method == 'twin' else '0')).split(',')]
    if a.method == 'twin' and not a.sam:
        raise SystemExit('--method twin needs --sam')
    if a.method == 'twin' and (a.pick or a.size or a.lift or a.small_change_ids):
        raise SystemExit('--pick, --size, --lift and --small_change_ids belong to --method staged')
    pick = {int(k): int(v) for k, v in (x.split(':') for x in a.pick.split(',') if x)}
    size, lift = ({int(k): float(v) for k, v in (x.split(':') for x in t.split(',') if x)}
                  for t in (a.size, a.lift))
    small = {int(x) for x in a.small_change_ids.split(',') if x}
    prompts = json.load(open(a.prompts)) if a.prompts else {}
    cutout = None
    if a.sam:
        from infinity.models.object_cutout import Cutout
        cutout = Cutout(a.sam)
    records = json.load(open(osp.join(a.data_root, 'data.json')))
    D.ARGS.ids = a.ids or ','.join(map(str, range(len(records))))
    cases = D.collect_cases(D.ARGS)
    for c in cases:
        c['short'] = (c['src'], c['tgt'])
        new = prompts.get(str(int(c['id'].split('_')[0])))
        if new:
            c['src'], c['tgt'] = new
    todo = [c for c in cases if a.overwrite or not osp.exists(osp.join(a.out_dir, c['id'], 'edited.png'))]
    print(f'[scale_role] {len(todo)} of {len(cases)} cases to run', flush=True)
    if not todo:
        return
    t0 = time.time()
    text = D.encode_prompts([c[k] for c in todo for k in ('src', 'tgt')],
                            osp.join(a.weights, 'flan-t5-xl'), 'cuda' if D.CUDA else 'cpu')
    vae, model, device = load_models(D, a)
    print(f'[scale_role] models ready after {time.time() - t0:.0f}s on {device}', flush=True)
    failed = 0
    for n, c in enumerate(todo, 1):
        t = time.time()
        d = osp.join(a.out_dir, c['id'])
        try:
            idx = int(c['id'].split('_')[0])
            row = records[idx]
            pil = Image.open(c['image']).convert('RGB')
            w, h = pil.size
            ratio = D.h_div_w_templates[np.argmin(np.abs(D.h_div_w_templates - h / w))]
            res = D.dynamic_resolution_h_w[ratio]['1M']
            th, tw = res['pixel']
            sched = [(1, x, y) for _, x, y in res['scales']]
            inp = D.transform(pil, th, tw).to(device)
            mask = D._transform_mask(D._resize_mask(c['mask'], h, w), th, tw)
            enc = text[c['tgt']]
            words = object_positions(enc['tokens'], enc['content'], row.get('object_prompt'))
            pack = lambda s: (text[s]['feat'], [text[s]['feat'].shape[0]], None, text[s]['feat'].shape[0])
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                # The kind comes from the short prompts: a longer description would add words to compare.
                kind = edit_kind(*c['short'], row.get('object_prompt'), bool(row.get('retain_object')),
                                 row.get('object') == 'background')
                cfg = dataclasses.replace(recipe(kind, idx in small), **changes)
                m = torch.from_numpy(mask.astype('f4'))
                if a.method == 'twin':
                    e = text[c['src']]
                    swords = object_positions(e['tokens'], e['content'], row.get('object_prompt'))
                    o = run_twin(model, vae, sched, inp, (pack(c['src']), swords), (pack(c['tgt']), words), m,
                                 kind, cutout, seeds, a.colour, changes, bool(a.drafts_only))
                else:
                    o = edit_image(model, vae, sched, inp, pack(c['src']), pack(c['tgt']), m, kind=kind,
                                   object_words=words, cutout=cutout, seeds=[pick[idx]] if idx in pick else seeds,
                                   config=cfg, colour=a.colour, size=size.get(idx, 1.0), lift=lift.get(idx, 0.0),
                                   drafts_only=bool(a.drafts_only))
            os.makedirs(d, exist_ok=True)
            src = ((inp.float() + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            tint = src.copy()
            tint[mask] = tint[mask] // 2 + np.array([110, 20, 20], np.uint8)
            m8 = lambda x: np.asarray(Image.fromarray((np.clip(x, 0, 1) * 255).astype('u1')).resize((tw, th)))
            last = o['maps'][max(o['maps'])] if o['maps'] else None
            area = src // 3 * 2
            if last is not None:                                 # green = new object, blue = uncovered
                obj, ar = m8(last['object']) > 127, m8(last['area']) > 127
                area[obj & ar] = area[obj & ar] // 2 + np.array([10, 120, 10], np.uint8)
                area[~obj & ar] = area[~obj & ar] // 2 + np.array([10, 40, 120], np.uint8)
                np.savez_compressed(osp.join(d, 'maps.npz'),
                                    **{f'{s}_{k}': v.astype('f2') for s, mm in o['maps'].items()
                                       for k, v in mm.items()})
            for q in o['drafts']:
                Image.fromarray(q.get('placed', q['draft'])).save(osp.join(d, f"draft_{q['seed']}.png"))
            for name, im in (('source', src), ('recon', o['recon']), ('mask', mask.astype('u1') * 255),
                             ('area', o['area']), ('roles', area)):
                Image.fromarray(im).save(osp.join(d, name + '.png'))
            Image.fromarray(np.concatenate([src, tint, area, o['edited']], 1)).save(osp.join(d, 'compare.png'))
            json.dump(dict(case_id=c['id'], source_prompt=c['src'], target_prompt=c['tgt'],
                           retain_object=bool(row.get('retain_object')), object=row.get('object'),
                           object_words=[enc['tokens'][i] for i in words],
                           kind=kind, note=o['note'],
                           drafts=[dict(q['note'], seed=q['seed']) for q in o['drafts']],
                           config=dataclasses.asdict(cfg), scales=o['scales'],
                           seconds=round(time.time() - t)),
                      open(osp.join(d, 'meta.json'), 'w'), indent=1)
            if not a.drafts_only:
                Image.fromarray(o['edited']).save(osp.join(d, 'edited.png'))  # last: marks it done
            print(f'[{n}/{len(todo)}] {c["id"]} ok {time.time() - t:.0f}s peak {D.PEAK[0]:.1f} GB '
                  f'{kind} {o["note"]}', flush=True)
        except Exception:
            failed += 1
            print(f'[{n}/{len(todo)}] {c["id"]} FAILED', flush=True)
            traceback.print_exc()
    if failed:
        raise SystemExit(f'{failed} cases failed')


if __name__ == '__main__':
    main()
