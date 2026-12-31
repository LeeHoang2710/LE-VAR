"""
edit11 experiment (docs/EDIT11_TRANSPORT.md): the baseline is the best edit3 setting with the animal's name in both
prompts (edit10, 3_name_both); every other run adds the source object's own bits, or removes the retain as a control.

Run names (--runs, comma list):
    base        the baseline, unchanged
    noretain    the baseline without the soft retain: what the name alone gives
    <map>_<a>-<b>_w<x>[_nr|_r]   source bits from scale a to scale b (1-based) with weight x;
                              _nr / _r = without / with soft retain in this pass (default: as the pose pass)
        map:  inf   Infinity's own features + smooth map (the proposal)
              dino  the same with DINOv2 features (reference, uses an extra network)
              box   the old box stretched to the new one (edit4's guide)
              tone  Infinity's map, but only the source's local colour; the structure stays the new pose's
              mix   tone, plus the source's detail where the match is reliable
              gate  tone, plus the source's detail where the pose word changes little (pose_map)
              ltone, lgate   as tone and gate, but the target is built in the VAE latent, no composed image
              part  edit13: lgate, and the source's head placed as it is where Infinity's word "head" finds the new
                    head; the body is matched with the body only. For prompts that do not name the breed (--pose free)
    _v<m> after the weight: the model may refuse a bit whose log-odds under the target prompt are below -m
--pose base | free: the new pose comes from the baseline | from its pass without retain.

Outputs: <out_dir>/<idx>_<stem>/{source,match,guide_<map>,<run>}.png, <out_dir>/sheet.png, <out_dir>/scores.jsonl
Example: scripts/edit11_transport.sh
"""
import json
import os
import os.path as osp
import re
import sys
import traceback
from dataclasses import replace

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from run_infinity import load_tokenizer, load_visual_tokenizer, load_transformer, encode_prompt, transform
from run_cpam_edit import parse_bands, save_png, _floats
from run_edit3_baseline import build_parser, blend_region, class_prompt, mask_box, source_class
from probe_match import Dino
from name_test import CASES
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import (_encode_text, load_cpam_mask, transform_mask, dilate_mask,
                                         find_object_token_ids)
from infinity.models.edit3_baseline import BaselineConfig, baseline_edit, _frac
from infinity.models.edit3_refine import fill_background, grow_mask, object_heat, object_mask, shift_fill
from infinity.models.edit4_guide import Guide, paste, warp_box
from infinity.models.edit4_match import centres, source_latent
from infinity.models.edit5_parts import PartProbe, word_token_ids
from infinity.models.edit11_transport import (FeatureTap, confidence, grid_features, latent_target, match, pose_gate, pose_map,
                                                fit_part, grow_cells, part_region, part_target,
                                                tone_transfer, warp_image)

RUN = re.compile(r'(inf|dino|box|tone|mix|gate|ltone|lgate|part)_(\d+)-(\d+)_w([\d.]+)(?:_v([\d.]+))?(_nr|_r)?')


def to_np(x):
    return ((x[0].float() + 1) * 127.5).clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()


def to_tensor(a, device):
    return torch.from_numpy(a).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1


class Scorer:
    """Compares the object only (background grey). dino: cosine of the DINOv2 CLS token (rises if the old pose
    returns); lab: sliced Wasserstein distance of the object's Lab colours, position-free, lower is closer;
    iou: new object against the baseline's new object (did the pose stay)."""

    def __init__(self, dino):
        self.dino = dino

    @torch.no_grad()
    def cls(self, im, m):
        ys, xs = np.nonzero(m)
        c = np.where(m[..., None], im, 127).astype(np.uint8)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        s = max(c.shape[:2])
        sq = np.full((s, s, 3), 127, np.uint8)
        a, b = (s - c.shape[0]) // 2, (s - c.shape[1]) // 2
        sq[a:a + c.shape[0], b:b + c.shape[1]] = c
        x = torch.from_numpy(cv2.resize(sq, (448, 448), interpolation=cv2.INTER_AREA)).float().permute(2, 0, 1) / 255
        x = (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
        with torch.autocast('cuda', enabled=False):
            return F.normalize(self.dino.model(x[None].to(self.dino.device)).last_hidden_state[0, 0].float(), dim=0)

    @staticmethod
    def lab(a, ma, b, mb, n=20000):
        rng = np.random.default_rng(0)
        d = rng.normal(size=(64, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        p = []
        for im, m in ((a, ma), (b, mb)):
            v = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[m]
            p.append(np.sort(v[rng.integers(0, len(v), n)] @ d.T, axis=0))
        return float(np.abs(p[0] - p[1]).mean())

    def __call__(self, src, ms, ed, me, mb):
        return dict(dino=float(self.cls(src, ms) @ self.cls(ed, me)), lab=self.lab(src, ms, ed, me),
                    iou=float((me & mb).sum() / max((me | mb).sum(), 1)))


def run_record(args, idx, rec, models, dino, score, runs):
    tok, enc, vae, inf = models
    dev = 'cuda'
    stem = osp.splitext(rec['img_name'])[0]
    out_dir = osp.join(args.out_dir, f'{idx:03d}_{stem}')
    os.makedirs(out_dir, exist_ok=True)
    pil = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
    w0, h0 = pil.size
    tmpl = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
    H, W = dynamic_resolution_h_w[tmpl][args.pn]['pixel']
    ss = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[tmpl][args.pn]['scales']]
    assert not args.apply_spatial_patchify, '2B only'
    grid = ss[-1][1:]
    m_np = load_cpam_mask(osp.join(args.data_root, 'masks', f"{rec.get('alter_mask') or stem}.png"))
    raw = torch.from_numpy(transform_mask(m_np, H, W)).to(dev)
    m0 = dilate_mask(raw, args.mask_dilate)
    blend = blend_region(m0, args.blend_region, args.blend_pad, raw)
    inp = transform(pil, H, W).unsqueeze(0).to(dev)
    src_np = to_np(inp)
    save_png(osp.join(out_dir, 'source.png'), src_np)
    src_bits = vae.encode(inp, scale_schedule=ss)[3]
    prompt = rec['target_text']
    text = encode_prompt(tok, enc, prompt)
    generic = CASES[rec['case']]['generic'] if rec.get('case') in CASES else source_class(rec)
    use_part = any(r.startswith('part_') for r in runs)
    assert not use_part or args.pose == 'free', 'part needs --pose free'
    named = rec.get('src_prompt') == 'class'
    src_words = class_prompt(rec['source_class'] if named else generic, args.src_class_template)
    named = named or use_part                                      # the source's head map is clearer with a class prompt
    src_text = encode_prompt(tok, enc, src_words) if named else None
    ids = find_object_token_ids(tok, prompt, rec['object_prompt'], 'head')
    obj_s, obj_l = parse_bands(args.obj_scales, one_based=True)[0], parse_bands(args.obj_layers, one_based=False)[0]
    cfg = BaselineConfig(cfg=args.cfg, tau=args.tau, top_k=args.top_k, top_p=args.top_p, seed=int(rec['seed']),
                         keep_scales=args.keep_scales, src_mix=args.src_mix, src_mix_mode=args.src_mix_mode,
                         src_exclude=args.src_exclude, retain_scales=parse_bands(args.retain_scales, one_based=True),
                         src_keys=args.src_keys, src_prompt='class' if named else 'null', log_src_mass=False)
    edit = lambda c, area=blend, **k: baseline_edit(inf, vae, ss, src_bits, text, m0, c, src_text_cond=src_text,
                                                    blend_hw=area, ca_token_ids=ids, ca_layers=obj_l, **k)

    def finish(o, known=None):
        """Background restoration of the runner (variant restore_retain). -> final image, new object's mask.
        known: the new object's mask when it is known, instead of finding it in the image."""
        t = known
        if t is None:
            heat = object_heat(o['ca_maps'], (H, W), obj_s)
            t = object_mask(heat, blend, o['edited'], grabcut=True)
            bg = shift_fill(inp, m0, ((m0 > 0) & (t <= 0)).float())
            t = grow_mask(t, heat, blend, m0, o['edited'], to_np(bg))
        bg = shift_fill(inp, m0, ((m0 > 0) & (t <= 0)).float())
        bits = vae.encode(bg, scale_schedule=ss)[3]
        img = fill_background(inf, vae, ss, bits, o['codes'], t, m0, cfg, bg_kv=args.bg_kv,
                              fill_start=args.fill_start - 1, out_bits=src_bits)['edited']
        return img, t

    inside = lambda c: torch.zeros(grid[0] * grid[1], dtype=torch.bool, device=dev).index_fill_(0, c, True)

    def locate(t):
        """Cells of the new object, of the source object, and the new object without its dilated rim."""
        rim = int(0.04 * float(t.sum()) ** 0.5) | 1                # T is dilated: leave its background rim alone
        return ((_frac(t, *grid).flatten() > 0.25).nonzero(as_tuple=True)[0],
                (_frac(raw, *grid).flatten() > 0.5).nonzero(as_tuple=True)[0],
                1 - F.max_pool2d(1 - t[None, None].float(), rim, 1, rim // 2)[0, 0])

    def pose_heat(image):
        pb = vae.encode(to_tensor(image, dev).to(inp.dtype), scale_schedule=ss)[3]
        plain = encode_prompt(tok, enc, class_prompt(rec.get('source_class') or generic, args.src_class_template))
        gate_s = [int(v) - 1 for v in args.gate_scales.split(',')]
        read = lambda t: baseline_edit(inf, vae, ss, pb, t, m0, replace(cfg, retain=False, keep_scales=len(ss),
                                       src_prompt='null'), record_scales=gate_s, last_scale=max(gate_s))['records']
        return pose_map(read(text), read(plain), (H, W))

    tap = FeatureTap([int(s) - 1 for s in args.match_scales.split(',')], [int(s) for s in args.match_layers.split(',')])
    from_free = args.pose == 'free'
    hook = tap if from_free else None
    if use_part:
        words = f'{src_words} head, body, legs.'
        kv = _encode_text(inf, encode_prompt(tok, enc, words)[0])[1]
        parts = PartProbe(kv, {w: word_token_ids(tok, words, w) for w in ('head', 'body', 'legs')}, [(3, 13)], (6, 11))

        def hook(*a):
            tap(*a)
            parts(*a)
    free = edit(replace(cfg, retain=False), ca_probe=hook)
    q = object_mask(object_heat(free['ca_maps'], (H, W), obj_s), blend, free['edited'], grabcut=True)
    cfg = replace(cfg, src_box=mask_box(raw), dst_box=mask_box(q), retain=not from_free)
    pose = free if from_free else edit(cfg, q_hw=q, ca_probe=tap)
    base_img, T = finish(pose)
    mb = T.cpu().numpy() > 0
    ms = raw.cpu().numpy() > 0

    # ---- maps and guide images
    tc, sc, core = locate(T)
    old, new = mask_box(raw), mask_box(T)
    region = _frac(core, *grid)
    maps, guides, tiles = {}, {}, []
    pos_all = centres(*grid, device=dev)
    kinds = sorted({RUN.fullmatch(r).group(1) for r in runs if RUN.fullmatch(r)} | {'inf', 'dino'},
                   key=('inf', 'dino', 'box', 'tone', 'mix', 'gate', 'ltone', 'lgate', 'part').index)
    heat = None
    if {'gate', 'lgate', 'part'} & set(kinds):
        heat = pose_heat(base_img)
    region_of, trust, known, tight, area = {}, None, None, None, blend
    for kind in kinds:
        if kind == 'part':
            f_pose, f_src, core_g = sum(pose['codes']).float(), source_latent(vae, src_bits, ss), _frac(core, *grid)
            he, hs = part_region(parts.maps('edit', 0, ss, grid), tc, grid), part_region(parts.maps('source', 0, ss, grid),
                                                                                       sc, grid)
            cells = lambda m: m.nonzero(as_tuple=True)[0]
            field, fit = fit_part(grid_features(tap.edit, ss, grid, he), grid_features(tap.src, ss, grid, hs), cells(he),
                                  cells(hs), tc, sc, grid)
            print('  head:', {k: v if isinstance(v, bool) else round(v, 2) for k, v in fit.items()}, flush=True)
            bt, bs = tc[~he[tc]], sc[~hs[sc]]                          # the body is matched with the body only
            box = lambda c: tuple(float(v) for v in torch.cat((pos_all[c].amin(0) - 0.5 / grid[0],
                                                               pos_all[c].amax(0) + 0.5 / grid[0])))
            pos_b = match(grid_features(tap.edit, ss, grid, inside(bt)), grid_features(tap.src, ss, grid, inside(bs)),
                          bt, bs, grid, box(bs), box(bt))[0]
            body = core * (F.interpolate((~he).view(1, 1, *grid).float(), size=(H, W))[0, 0])
            body_g = _frac(body, *grid)
            inner = latent_target(f_pose, f_src, pos_b, bt, grid, body_g, args.tone_sigma * float(core_g.sum()) ** 0.5,
                                  _frac(pose_gate(heat, body, args.gate_lo, args.gate_hi), *grid))
            f_bg = source_latent(vae, vae.encode(shift_fill(inp, m0, (m0 > 0).float()).to(inp.dtype),
                                                 scale_schedule=ss)[3], ss)
            every = torch.arange(grid[0] * grid[1], device=dev)
            moved = warp_image(inp, field, every, grid).to(inp.dtype)
            f_part = source_latent(vae, vae.encode(moved, scale_schedule=ss)[3], ss)
            guides[kind], region_of[kind], trust, placed = part_target(inner, f_part, f_bg, raw[None, None], field, he, hs,
                                                                     core_g, grid)
            # the new object is known: the pose's object with the old head taken off and the placed one put on
            # with the two cells around the head that the decoder needs (part_target): the restored background stays out
            rim = 2 * H // grid[0]
            off = F.interpolate(grow_cells(he, grid, 1).view(1, 1, *grid).float(), size=(H, W))[0, 0]
            put_on = lambda d: torch.maximum(T * (1 - off), F.max_pool2d(placed, 2 * d + 1, 1, d)[0, 0])
            known, tight = put_on(rim), put_on(12)                     # tight: without that rim, for the scores
            area = torch.maximum(blend.float(), F.interpolate((region_of[kind] > 0).float()[None, None],
                                                              size=(H, W))[0, 0])
            tiles.append(to_np(vae.decode(torch.where(region_of[kind][None, None, None] > 0, guides[kind], f_pose)
                                          .to(inp.dtype).squeeze(-3))))     # only to look at
            save_png(osp.join(out_dir, f'guide_{kind}.png'), tiles[-1])
            continue
        if kind in ('ltone', 'lgate'):                             # no composed image: the target is a latent
            f_pose, core_g = sum(pose['codes']).float(), _frac(core, *grid)
            c = _frac(pose_gate(heat, T, args.gate_lo, args.gate_hi), *grid) if kind == 'lgate' else None
            sigma = args.tone_sigma * float(core_g.sum()) ** 0.5
            guides[kind] = latent_target(f_pose, source_latent(vae, src_bits, ss), maps['inf'][0], tc, grid, core_g,
                                         sigma, c)
            tiles.append(to_np(vae.decode(torch.where(region[None, None, None] > 0, guides[kind], f_pose)
                                          .to(inp.dtype).squeeze(-3))))     # only to look at
            save_png(osp.join(out_dir, f'guide_{kind}.png'), tiles[-1])
            continue
        if kind == 'box':
            warped = warp_box(inp, old, new)
        elif kind in ('tone', 'mix', 'gate'):
            pose_t, src_warp = to_tensor(base_img, dev), warp_image(inp, maps['inf'][0], tc, grid)
            warped = tone_transfer(pose_t, src_warp, core, args.tone_sigma * float(T.sum()) ** 0.5)
            if kind == 'gate':
                conf = pose_gate(heat, T, args.gate_lo, args.gate_hi)
                warped = conf * src_warp + (1 - conf) * warped
                tiles_conf = (conf * T * 255).byte().cpu().numpy()[..., None].repeat(3, -1)
            if kind == 'mix':
                conf = confidence(maps['inf'][1], maps['inf'][2], tc, grid, (H, W), args.conf_lo, args.conf_hi)
                warped = conf * src_warp + (1 - conf) * warped
                tiles_conf = (conf * T * 255).byte().cpu().numpy()[..., None].repeat(3, -1)
        else:
            if kind == 'inf':
                fe, fs = (grid_features(f, ss, grid, inside(c)) for f, c in ((tap.edit, tc), (tap.src, sc)))
            else:
                fe, fs = dino(base_img, grid).float(), dino(src_np, grid).float()
            maps[kind] = match(fe, fs, tc, sc, grid, old, new)
            warped = warp_image(inp, maps[kind][0], tc, grid)
        # the source background must not enter the object: take the shifted background's place from the baseline image
        g = paste(warped, to_tensor(base_img, dev), core)
        g_np = to_np(g)
        save_png(osp.join(out_dir, f'guide_{kind}.png'), g_np)
        tiles.append(g_np)
        latent = source_latent(vae, vae.encode(g.to(inp.dtype), scale_schedule=ss)[3], ss)
        guides[kind] = latent
    err = (maps['inf'][0] - maps['dino'][0]).norm(dim=-1) / float(np.hypot(old[2] - old[0], old[3] - old[1]))
    info = dict(match_vs_dino=float(err.mean()), hit=float((err < 0.2).float().mean()),
                cycle_inf=float(maps['inf'][2].mean()), cycle_dino=float(maps['dino'][2].mean()))
    print(f'  {rec["case"]} seed {rec["seed"]} match: ' + ' '.join(f'{k}={v:.3f}' for k, v in info.items()), flush=True)

    q10 = [round(float(v), 2) for v in torch.quantile(maps['inf'][1], torch.tensor([.1, .25, .5, .75, .9], device=dev))]
    print('  similarity quantiles 10/25/50/75/90:', q10, flush=True)

    # ---- runs
    rows, images = [], [('source', src_np, '')] + [(f'guide {k}', t, '') for k, t in zip(kinds, tiles)
                                                      if k != 'dino']
    if {'mix', 'gate'} & set(kinds):
        images.append(('confidence', tiles_conf, ''))
    for name in runs:
        if name == 'base':
            img, t = base_img, T
        elif name == 'noretain':
            img, t = finish(free)
        else:
            kind, a, b, w, v, nr = RUN.fullmatch(name).groups()
            on_part = kind == 'part'
            g = Guide(latent=guides[kind], region=region_of.get(kind, region), trust=trust if on_part else None,
                      weights={s - 1: float(w) for s in range(int(a), int(b) + 1)},
                      veto=None if v is None else float(v))
            where = dict(area=area) if on_part else {}
            img, t = finish(edit(replace(cfg, retain=cfg.retain if nr is None else nr == '_r'), q_hw=q, guide=g, **where),
                            known=known if on_part else None)
            t = tight if on_part else t
        save_png(osp.join(out_dir, f'{name}.png'), img)
        r = score(src_np, ms, img, t.cpu().numpy() > 0, mb)
        rows.append(dict(idx=idx, case=rec['case'], seed=rec['seed'], run=name, **r, **info))
        images.append((name, img, f"DINO {r['dino']:.2f} Lab {r['lab']:.1f} IoU {r['iou']:.2f}"))
        print(f'    {name:20s} ' + ' '.join(f'{k}={v:.3f}' for k, v in r.items()), flush=True)
    return rows, images


def sheet(all_images, size=384, head=30):
    n = max(len(r) for r in all_images)
    im = Image.new('RGB', (n * (size + 4), len(all_images) * (size + head)), 'white')
    d = ImageDraw.Draw(im)
    for y, row in enumerate(all_images):
        for x, (name, a, note) in enumerate(row):
            im.paste(Image.fromarray(a).resize((size, size), Image.LANCZOS), (x * (size + 4), y * (size + head) + head))
            d.text((x * (size + 4) + 2, y * (size + head) + 2), f'{name}\n{note}', fill='black')
    return im


def main():
    p = build_parser()
    p.add_argument('--runs', default='base,noretain,inf_6-13_w1,inf_8-13_w1,box_8-13_w1,dino_8-13_w1')
    p.add_argument('--match_scales', default='8,9,10', help='1-based scales of the matching features')
    p.add_argument('--match_layers', default='12,16,20', help='blocks of the matching features')
    p.add_argument('--pose', default='base', choices=['base', 'free'])
    p.add_argument('--tone_sigma', type=float, default=0.06, help='blur of the tone transfer / sqrt(object area)')
    p.add_argument('--conf_lo', type=float, default=0.45, help='similarity below which no source detail is used')
    p.add_argument('--gate_scales', default='5,6,7,8', help='1-based scales of the pose map')
    p.add_argument('--gate_lo', type=float, default=0.4, help='object quantile of the pose map: below it, full detail')
    p.add_argument('--gate_hi', type=float, default=0.7, help='above it, no source detail')
    p.add_argument('--conf_hi', type=float, default=0.65)
    args = p.parse_args()
    args.cfg = _floats(args.cfg)
    runs = [r.strip() for r in args.runs.split(',') if r.strip()]
    bad = [r for r in runs if r not in ('base', 'noretain') and not RUN.fullmatch(r)]
    assert not bad, f'unknown runs {bad}'
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.data_file) as f:
        records = json.load(f)
    todo = [int(i) for i in args.only_idx.split(',')] if args.only_idx else range(len(records))
    tok, enc = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    models = (tok, enc, vae, load_transformer(vae, args))
    dino = Dino('cuda')
    score = Scorer(dino)
    with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=1, default=str)
    rows, images, failed = [], [], []
    for i in todo:
        try:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                r, im = run_record(args, i, records[i], models, dino, score, runs)
        except Exception:                                          # one bad record must not lose the others
            traceback.print_exc()
            failed.append(i)
            torch.cuda.empty_cache()
            continue
        rows += r
        images.append(im)
        with open(osp.join(args.out_dir, 'scores.jsonl'), 'w') as f:
            f.writelines(json.dumps(x) + '\n' for x in rows)
        sheet(images).save(osp.join(args.out_dir, 'sheet.png'))
        torch.cuda.empty_cache()
    print(f'\n{"run":22s}' + ''.join(f'{k:>8s}' for k in ('dino', 'lab', 'iou')))
    for name in runs:
        print(f'{name:22s}' + ''.join(f"{np.mean([r[k] for r in rows if r['run'] == name]):8.3f}" for k in ('dino', 'lab', 'iou')))
    if failed:
        sys.exit(f'FAILED records: {failed}')


if __name__ == '__main__':
    main()
