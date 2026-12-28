"""
Probe: does Infinity's own likelihood match the source object's parts to the new pose? (docs/EDIT4_MATCH.md)

One pass per record: the retain-free pose pass of edit3 (copy scales 1-2, mix scale 3, loose blend region). It is not
modified; the matching only reads its predictions. DINOv2 is a REFERENCE to score the matches (--dino 0 to skip it),
it is not part of the method.

Matches compared, all from new-object cells to source-object cells on one common token grid:
    balanced   likelihood + Sinkhorn (the proposal)
    nearest    likelihood, best source cell of each new cell
    box        control: one affine map between the two bounding boxes (SRC_POS=box)
    same       control: same position (what plain soft retain does)
    random     control: chance level
    dino       reference: DINOv2 nearest neighbour

Outputs:
    <out_dir>/match_<idx>_<stem>.png    maps and mosaics (see docs/EDIT4_MATCH.md, "Reading the sheet")
    <out_dir>/match_<idx>_<stem>.npz    plan, scores, cells
    <out_dir>/match_stats.jsonl         one line per (record, match); the table is printed at the end

Example: scripts/match_probe.sh
"""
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
from dataclasses import replace
from PIL import Image, ImageDraw

from run_infinity import load_tokenizer, load_visual_tokenizer, load_transformer, encode_prompt, transform
from run_cpam_edit import parse_bands, hstack, vstack, _floats
from run_edit3_baseline import build_parser, blend_region, mask_box
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import load_cpam_mask, transform_mask, dilate_mask, find_object_token_ids
from infinity.models.edit3_baseline import BaselineConfig, baseline_edit, _frac
from infinity.models.edit3_refine import object_heat, object_mask
from infinity.models.edit4_match import (box_match, centres, closest, likelihood_match, match_stats, source_latent)

METHODS = ('balanced', 'nearest', 'box', 'same', 'random', 'dino')
SELF = ('self_bal', 'self_near')                             # the source matched to itself: the right answer is known
CELL = 24                                                    # pixels per grid cell in the sheet


# ---------------------------------------------------------------------------------------------- DINOv2 (reference only)

class Dino:
    def __init__(self, device):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained('facebook/dinov2-base').to(device).eval()
        self.device, self.patch = device, 14

    @torch.no_grad()
    def __call__(self, image: np.ndarray, grid) -> torch.Tensor:
        """uint8 HxWx3 -> L2-normalised features [gh*gw, C] averaged on the common grid."""
        H, W = image.shape[:2]
        s = 518 / max(H, W)
        nh, nw = (max(self.patch, int(round(v * s / self.patch)) * self.patch) for v in (H, W))
        im = np.asarray(Image.fromarray(image).resize((nw, nh), Image.BICUBIC), np.float32) / 255
        im = (im - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = torch.from_numpy(im).permute(2, 0, 1)[None].to(self.device)
        gh, gw = nh // self.patch, nw // self.patch
        f = self.model(pixel_values=x).last_hidden_state[:, -gh * gw:].float()
        f = F.normalize(f, dim=-1).transpose(1, 2).reshape(1, -1, gh, gw)
        f = F.adaptive_avg_pool2d(f, grid)[0].flatten(1).transpose(0, 1)
        return F.normalize(f, dim=-1)


# ---------------------------------------------------------------------------------------------- drawing

def fit(image: np.ndarray, grid) -> np.ndarray:
    return np.array(Image.fromarray(image).resize((grid[1] * CELL, grid[0] * CELL), Image.LANCZOS))


def tile(image: np.ndarray, label: str) -> np.ndarray:
    im = Image.new('RGB', (image.shape[1], image.shape[0] + 18), 'white')
    im.paste(Image.fromarray(image), (0, 18))
    ImageDraw.Draw(im).text((4, 3), label, fill='black')
    return np.array(im)


def position_colours(s_pos: np.ndarray) -> np.ndarray:
    """One colour per source cell from its place in the object: red = right, green = low, blue = left."""
    lo, hi = s_pos.min(0), s_pos.max(0)
    u = (s_pos - lo) / np.maximum(hi - lo, 1e-6)
    return (255 * np.stack((u[:, 1], u[:, 0], 1 - u[:, 1]), -1)).astype(np.uint8)


def paint(image: np.ndarray, cells: np.ndarray, colours: np.ndarray, grid, alpha: float = 0.7) -> np.ndarray:
    out = image.astype(np.float32).copy()
    for c, col in zip(cells, colours):
        y, x = divmod(int(c), grid[1])
        box = (slice(y * CELL, (y + 1) * CELL), slice(x * CELL, (x + 1) * CELL))
        out[box] = (1 - alpha) * out[box] + alpha * col.astype(np.float32)
    return out.clip(0, 255).astype(np.uint8)


def mosaic(edit: np.ndarray, source: np.ndarray, t_cells: np.ndarray, src_of: np.ndarray, grid) -> np.ndarray:
    """The pose image with every new-object cell replaced by the source patch it is matched to."""
    out = (0.35 * edit + 0.65 * 255).astype(np.uint8)
    for c, s in zip(t_cells, src_of):
        (y, x), (v, u) = divmod(int(c), grid[1]), divmod(int(s), grid[1])
        out[y * CELL:(y + 1) * CELL, x * CELL:(x + 1) * CELL] = source[v * CELL:(v + 1) * CELL, u * CELL:(u + 1) * CELL]
    return out


def grey(cells: np.ndarray, values: np.ndarray, grid) -> np.ndarray:
    v = np.zeros(grid[0] * grid[1], np.float32)
    v[cells] = np.clip(values, 0, 1)
    im = (v.reshape(grid) * 255).astype(np.uint8).repeat(CELL, 0).repeat(CELL, 1)
    return np.stack((im,) * 3, -1)


# ---------------------------------------------------------------------------------------------- main

def add_probe_args(p):
    p.add_argument('--indices', type=str, default='0,3,10,19,40,43', help='records of data.json (0-based)')
    p.add_argument('--match_scales', type=str, default='6-9', help='1-based scale band the likelihood is read from')
    p.add_argument('--match_grid', type=int, default=7, help='1-based scale whose token grid is the common grid')
    p.add_argument('--match_eps', type=float, default=0.5, help='Sinkhorn temperature, in std of the score')
    p.add_argument('--match_logits', type=str, default='raw', choices=['raw', 'cfg'])
    p.add_argument('--cell_cover', type=float, default=0.25,
                   help='a grid cell belongs to an object above this coverage (0.5 drops thin parts such as ears)')
    p.add_argument('--self_match', type=int, default=1, choices=[0, 1],
                   help='also match the source to itself: checks the score where the right answer is known')
    p.add_argument('--dino', type=int, default=1, choices=[0, 1], help='score the matches against DINOv2')
    p.add_argument('--dino_min', type=float, default=0.4, help='trust the reference only above this similarity')
    return p


def probe_record(args, idx, rec, models, dino, device):
    tokenizer, encoder, vae, infinity = models
    stem, prompt = osp.splitext(rec['img_name'])[0], rec['target_text']
    pil = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
    w0, h0 = pil.size
    tmpl = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
    res = dynamic_resolution_h_w[tmpl][args.pn]
    tgt_h, tgt_w = res['pixel']
    schedule = [(1, h, w) for (_, h, w) in res['scales']]
    patchify = bool(args.apply_spatial_patchify)
    vae_ss = [(t, 2 * h, 2 * w) for t, h, w in schedule] if patchify else schedule
    lo, hi = parse_bands(args.match_scales, one_based=True)[0]
    grid = tuple(schedule[args.match_grid - 1][1:])

    mask_np = load_cpam_mask(osp.join(args.data_root, 'masks', f"{rec.get('alter_mask') or stem}.png"))
    m_raw = torch.from_numpy(transform_mask(mask_np, tgt_h, tgt_w)).to(device)
    m_t = dilate_mask(m_raw, args.mask_dilate)
    blend_t = blend_region(m_t, args.blend_region, args.blend_pad, m_raw)

    # ---- pose pass
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
        inp = transform(pil, tgt_h, tgt_w).unsqueeze(0).to(device)
        src_bits = vae.encode(inp, scale_schedule=vae_ss)[3]
        text_cond = encode_prompt(tokenizer, encoder, prompt)
        cfg = BaselineConfig(cfg=args.cfg, tau=args.tau, top_k=args.top_k, top_p=args.top_p, seed=args.seed,
                             keep_scales=args.keep_scales, src_mix=args.src_mix, src_mix_mode=args.src_mix_mode,
                             retain=False, log_src_mass=False)
        ids = find_object_token_ids(tokenizer, prompt, rec.get('object_prompt'), 'head')
        pose = baseline_edit(infinity, vae, schedule, src_bits, text_cond, m_t, cfg, blend_hw=blend_t,
                             ca_token_ids=ids, ca_layers=parse_bands(args.obj_layers)[0],
                             record_scales=tuple(range(lo, hi + 1)))
        own = None
        if args.self_match:                                  # every scale copied: the edit stream is the source
            own = baseline_edit(infinity, vae, schedule, src_bits, text_cond, m_t,
                                replace(cfg, keep_scales=len(schedule), src_mix=0.0), blend_hw=blend_t,
                                record_scales=tuple(range(lo, hi + 1)))['records']
        obj_scales = parse_bands(args.obj_scales, one_based=True)[0]
        t_mask = object_mask(object_heat(pose['ca_maps'], m_t.shape, obj_scales), blend_t, pose['edited'],
                             grabcut=bool(args.obj_grabcut))
    src_np = ((inp[0].float() + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()

    # ---- matching (full precision)
    t_cells = (_frac(t_mask, *grid).flatten() > args.cell_cover).nonzero()[:, 0]
    s_cells = (_frac(m_raw, *grid).flatten() > args.cell_cover).nonzero()[:, 0]
    if len(t_cells) < 4 or len(s_cells) < 4:
        print(f'  skipped: object too small on the {grid} grid (new {len(t_cells)}, source {len(s_cells)} cells)')
        return []
    pos = centres(*grid, device=device)
    s_pos, t_pos = pos[s_cells], pos[t_cells]
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        latent = source_latent(vae, src_bits, vae_ss)
        out = likelihood_match(pose['records'], latent, t_cells, s_cells, grid, patchify,
                               eps=args.match_eps, logits=args.match_logits)
        if own is not None:
            own = likelihood_match(own, latent, s_cells, s_cells, grid, patchify, eps=args.match_eps,
                                   logits=args.match_logits)
        gen = torch.Generator().manual_seed(0)
        matches = dict(balanced=out['balanced'], nearest=out['nearest'],
                       box=box_match(t_pos, s_pos, mask_box(m_raw), mask_box(t_mask)), same=closest(t_pos, s_pos),
                       random=torch.randint(len(s_cells), (len(t_cells),), generator=gen).to(device))
        ref = ref_ok = sim = None
        if dino is not None:
            sim, ref = (dino(pose['edited'], grid)[t_cells] @ dino(src_np, grid)[s_cells].T).max(1)
            ref_ok = sim >= args.dino_min
            matches['dino'] = ref

    # ---- numbers
    rows = []
    for name in METHODS:
        if name in matches:
            st = match_stats(matches[name], s_pos, t_cells, grid, ref, ref_ok)
            rows.append(dict(idx=idx, img_name=rec['img_name'], target_text=prompt, match=name, n_new=len(t_cells),
                             n_src=len(s_cells), n_ref=None if ref_ok is None else int(ref_ok.sum()),
                             **{k: round(v, 4) for k, v in st.items()}))

    if own is not None:
        truth = torch.arange(len(s_cells), device=device)
        for name, m in zip(SELF, (own['balanced'], own['nearest'])):
            st = match_stats(m, s_pos, s_cells, grid, truth)
            rows.append(dict(idx=idx, img_name=rec['img_name'], target_text=prompt, match=name, n_new=len(s_cells),
                             n_src=len(s_cells), n_ref=len(s_cells), **{k: round(v, 4) for k, v in st.items()}))

    # ---- sheet
    tc, sc = t_cells.cpu().numpy(), s_cells.cpu().numpy()
    src_s, pose_s = fit(src_np, grid), fit(pose['edited'], grid)
    colours = position_colours(s_pos.cpu().numpy())
    names = [n for n in ('balanced', 'nearest', 'box', 'dino') if n in matches]
    stat = {r['match']: r for r in rows}
    lines = [[tile(src_s, f'source: {rec["img_name"]}'), tile(paint(src_s, sc, colours, grid), 'source parts by colour'),
              tile(pose_s, f'pose pass: {prompt}'),
              tile(paint(pose_s, tc, np.full((len(tc), 3), (255, 0, 0), np.uint8), grid, 0.4), 'new object T')],
             [tile(paint(pose_s, tc, colours[matches[n].cpu().numpy()], grid),
                   f'{n}: hit {stat[n]["hit"]:.2f} used {stat[n]["used"]:.2f} jump {stat[n]["jump"]:.1f}') for n in names],
             [tile(mosaic(pose_s, src_s, tc, sc[matches[n].cpu().numpy()], grid), f'{n}: matched source patches')
              for n in names],
             [tile(paint(pose_s, tc, colours[s.argmax(1).cpu().numpy()], grid), f'nearest, scale {si + 1} only')
              for si, s in out['per_scale'].items()]]
    last = [tile(grey(tc, out['conf'].cpu().numpy(), grid), 'balanced: confidence')]
    if sim is not None:
        last.append(tile(grey(tc, sim.cpu().numpy(), grid), 'dino similarity'))
    if own is not None:
        last += [tile(paint(src_s, sc, colours[own[k].cpu().numpy()], grid), f'source to itself, {k}: hit {stat[n]["hit"]:.2f}')
                 for n, k in zip(SELF, ('balanced', 'nearest'))]
    lines.append(last)
    base = osp.join(args.out_dir, f'match_{idx:03d}_{stem}')
    Image.fromarray(vstack([hstack(line) for line in lines])).save(base + '.png')
    np.savez_compressed(base + '.npz', grid=np.array(grid), t_cells=tc, s_cells=sc, plan=out['plan'].cpu().numpy(),
                        score=out['score'].cpu().numpy(), conf=out['conf'].cpu().numpy(),
                        **{f'match_{k}': v.cpu().numpy() for k, v in matches.items()},
                        **{f'raw_scale{si + 1}': s.cpu().numpy() for si, s in out['per_scale'].items()})
    print(f'  saved {base}.png', flush=True)
    return rows


def print_table(rows):
    print(f'\n{"match":10s} {"cases":>5s} {"hit":>6s} {"err":>6s} {"used":>6s} {"jump":>6s}')
    for name in METHODS + SELF:
        rs = [r for r in rows if r['match'] == name]
        if rs:
            avg = [np.nanmean([r[k] for r in rs]) if not all(np.isnan(r[k]) for r in rs) else float('nan')
                   for k in ('hit', 'err', 'used', 'jump')]
            print(f'{name:10s} {len(rs):5d} ' + ' '.join(f'{a:6.2f}' for a in avg))
    print('hit / err: agreement with DINOv2 (within 0.2 of the object diagonal / mean distance). '
          'balanced should clearly beat box and same.\n'
          'self_*: the source matched to itself, scored against the true cell. Low = the score cannot tell parts apart '
          'even in the ideal case (or a bug).')


def main():
    args = add_probe_args(build_parser()).parse_args()
    args.cfg = _floats(args.cfg)
    lo, hi = parse_bands(args.match_scales, one_based=True)[0]
    if lo < 1:
        raise ValueError('match_scales must start at scale 2 or later')
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda'
    with open(osp.join(args.data_root, args.data_file)) as f:
        records = json.load(f)
    todo = [int(i) for i in args.indices.split(',') if i.strip()]
    tokenizer, encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    dino = Dino(device) if args.dino else None
    with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    rows, failed = [], []
    for n, idx in enumerate(todo, 1):
        rec = records[idx]
        print(f'[{n}/{len(todo)}] index={idx} {rec["img_name"]} | {rec["target_text"]}', flush=True)
        try:
            rows += probe_record(args, idx, rec, (tokenizer, encoder, vae, infinity), dino, device)
        except Exception:
            traceback.print_exc()
            failed.append(idx)
        torch.cuda.empty_cache()
    with open(osp.join(args.out_dir, 'match_stats.jsonl'), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    print_table(rows)
    if failed:
        print(f'FAILED records: {failed}')
        sys.exit(1)


if __name__ == '__main__':
    main()
