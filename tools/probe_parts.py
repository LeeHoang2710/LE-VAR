"""
Probe (docs/EDIT5_PARTS.md): do the words "head", "body", "legs" light up the right part of the object, both on the
source image and on the pose pass (new pose, no retain)? Nothing is edited with the answer yet.

Per record:
    pose pass, every seed      edit3 without retain: target prompt on the edit row, null prompt on the source row
    source class prompt        the first seed again with 'A photo of a dog.' on the source row: clearer source maps?
The part words are read out with a separate probe text and never reach the model.

Outputs:
    <out_dir>/parts_<idx>_<stem>.png            sheet: rows = source (null), source (class prompt), edit
    <out_dir>/<idx>_<stem>/{source,mask_source}.png, pose_s<seed>.png, mask_s<seed>.png     for hand-drawn boxes
    <out_dir>/part_stats.jsonl                  one line per (record, row, block band)

Example: scripts/part_probe.sh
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
from dataclasses import replace
from PIL import Image, ImageDraw

from run_infinity import load_tokenizer, load_visual_tokenizer, load_transformer, encode_prompt, transform
from run_cpam_edit import parse_bands, hstack, vstack, save_png, mask_png, _floats
from run_edit3_baseline import build_parser, blend_region, class_prompt, mask_box, source_class
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import (_encode_text, load_cpam_mask, transform_mask, dilate_mask,
                                         find_object_token_ids)
from infinity.models.edit3_baseline import BaselineConfig, baseline_edit, _centres, _frac
from infinity.models.edit3_refine import object_heat, object_mask
from infinity.models.edit5_parts import (PartProbe, map_overlap, move_points, part_centres, part_labels,
                                         word_token_ids)

PARTS = dict(bird=('head', 'body', 'wings'))                 # other objects: --parts
COLOURS = ((230, 40, 40), (40, 180, 60), (50, 90, 240), (240, 180, 0), (170, 60, 200), (0, 180, 190))
COLOUR_NAMES = ('red', 'green', 'blue', 'yellow', 'purple', 'cyan')
WIDTH = 190                                                  # pixels per tile
CELL_COVER = 0.25                                            # a grid cell belongs to the object above this coverage


def tile(image: np.ndarray, label: str) -> np.ndarray:
    im = Image.new('RGB', (image.shape[1], image.shape[0] + 16), 'white')
    im.paste(Image.fromarray(image), (0, 16))
    ImageDraw.Draw(im).text((2, 2), label, fill='black')
    return np.array(im)


def shrink(image: np.ndarray) -> np.ndarray:
    h = round(WIDTH * image.shape[0] / image.shape[1])
    return np.array(Image.fromarray(image).resize((WIDTH, h), Image.LANCZOS))


def draw_heat(image: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Attention over the whole picture as a red overlay on the greyed image."""
    v = (m - m.min()) / max(float(m.max() - m.min()), 1e-8)
    v = Image.fromarray((v * 255).astype(np.uint8)).resize((image.shape[1], image.shape[0]), Image.BILINEAR)
    v = 0.8 * np.asarray(v, np.float32)[..., None] / 255
    grey = image.astype(np.float32).mean(-1, keepdims=True).repeat(3, -1)
    return ((1 - v) * grey + v * np.array((255, 30, 0), np.float32)).clip(0, 255).astype(np.uint8)


def draw_parts(image: np.ndarray, grid, cells: np.ndarray, labels: np.ndarray, centres: np.ndarray,
               moved: np.ndarray = None) -> np.ndarray:
    """Object cells in the colour of the winning word; dot = centre of a part; cross = the source part's centre
    after one box-to-box map (what SRC_POS=box already gives without any words)."""
    lab = np.full(grid[0] * grid[1], -1)
    lab[cells] = labels
    lab = np.array(Image.fromarray(lab.reshape(grid).astype(np.int32)).resize((image.shape[1], image.shape[0]),
                                                                              Image.NEAREST))
    out = image.astype(np.float32).copy()
    for i, c in enumerate(COLOURS[:len(centres)]):
        out[lab == i] = 0.5 * out[lab == i] + 0.5 * np.array(c, np.float32)
    im = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    d, (H, W) = ImageDraw.Draw(im), image.shape[:2]
    for i, c in enumerate(COLOURS[:len(centres)]):
        y, x = centres[i][0] * H, centres[i][1] * W
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=c, outline='white', width=2)
        if moved is not None:
            y, x = moved[i][0] * H, moved[i][1] * W
            for w, col in ((5, 'white'), (2, c)):
                d.line((x - 6, y - 6, x + 6, y + 6), fill=col, width=w)
                d.line((x - 6, y + 6, x + 6, y - 6), fill=col, width=w)
    return np.array(im)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    return ((x.float() + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()


def probe_record(args, idx, rec, models, device):
    tokenizer, encoder, vae, infinity = models
    stem, prompt = osp.splitext(rec['img_name'])[0], rec['target_text']
    cls = source_class(rec)
    if not cls:
        raise ValueError('no source class: the record needs retain_object=true and an object_prompt')
    words = [w.strip() for w in args.parts.split(',') if w.strip()] or list(PARTS.get(cls, ('head', 'body', 'legs')))
    if not 2 <= len(words) <= len(COLOURS):
        raise ValueError(f'give 2 to {len(COLOURS)} part words, got {words}')
    class_text = class_prompt(cls, args.src_class_template)
    probe_text = f'{class_text} {", ".join(words)}.'
    ids = {w: word_token_ids(tokenizer, probe_text, w) for w in words}
    print(f'  probe text {probe_text!r}, tokens {ids}')

    pil = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
    w0, h0 = pil.size
    res = dynamic_resolution_h_w[h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]][args.pn]
    tgt_h, tgt_w = res['pixel']
    schedule = [(1, h, w) for (_, h, w) in res['scales']]
    vae_ss = [(t, 2 * h, 2 * w) for t, h, w in schedule] if args.apply_spatial_patchify else schedule
    scales = parse_bands(args.part_scales, one_based=True)[0]
    bands = parse_bands(args.part_layers)
    grid = tuple(schedule[scales[1]][1:])

    mask_np = load_cpam_mask(osp.join(args.data_root, 'masks', f"{rec.get('alter_mask') or stem}.png"))
    m_raw = torch.from_numpy(transform_mask(mask_np, tgt_h, tgt_w)).to(device)
    m_t = dilate_mask(m_raw, args.mask_dilate)
    blend_t = blend_region(m_t, args.blend_region, args.blend_pad, m_raw)
    rec_dir = osp.join(args.out_dir, f'{idx:03d}_{stem}')
    os.makedirs(rec_dir, exist_ok=True)

    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    obj_scales, obj_layers = parse_bands(args.obj_scales, one_based=True)[0], parse_bands(args.obj_layers)[0]
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
        inp = transform(pil, tgt_h, tgt_w).unsqueeze(0).to(device)
        src_bits = vae.encode(inp, scale_schedule=vae_ss)[3]
        text_cond = encode_prompt(tokenizer, encoder, prompt)
        src_cond = encode_prompt(tokenizer, encoder, class_text)
        kv_probe = _encode_text(infinity, encode_prompt(tokenizer, encoder, probe_text)[0])[1]
        obj_ids = find_object_token_ids(tokenizer, prompt, rec.get('object_prompt'), 'head')
        cfg = BaselineConfig(cfg=args.cfg, tau=args.tau, top_k=args.top_k, top_p=args.top_p, seed=seeds[0],
                             keep_scales=args.keep_scales, src_mix=args.src_mix, src_mix_mode=args.src_mix_mode,
                             retain=False, log_src_mass=False)

        def run(c, probe=None, src=None):
            return baseline_edit(infinity, vae, schedule, src_bits, text_cond, m_t, c, src_text_cond=src,
                                 blend_hw=blend_t, ca_token_ids=obj_ids, ca_layers=obj_layers, ca_probe=probe)

        null, classed = (PartProbe(kv_probe, ids, bands, scales) for _ in range(2))
        pose = t_mask = None
        for s in seeds:
            out = run(replace(cfg, seed=s), null if s == seeds[0] else None)
            t = object_mask(object_heat(out['ca_maps'], m_t.shape, obj_scales), blend_t, out['edited'],
                            grabcut=bool(args.obj_grabcut))
            save_png(osp.join(rec_dir, f'pose_s{s}.png'), out['edited'])
            save_png(osp.join(rec_dir, f'mask_s{s}.png'), mask_png(t.cpu().numpy()))
            if s == seeds[0]:
                pose, t_mask = out['edited'], t
        run(replace(cfg, src_prompt='class'), classed, src_cond)          # only its source row is read
    src_np = to_uint8(inp[0])
    save_png(osp.join(rec_dir, 'source.png'), src_np)
    save_png(osp.join(rec_dir, 'mask_source.png'), mask_png(m_raw.float().cpu().numpy()))

    # ---- maps -> sheet and numbers
    pos = _centres(*grid, device)
    s_cells, t_cells = ((_frac(m, *grid).flatten() > CELL_COVER).nonzero()[:, 0] for m in (m_raw, t_mask))
    if min(len(s_cells), len(t_cells)) < 8:
        raise ValueError(f'object too small on the {grid} grid (source {len(s_cells)}, new {len(t_cells)} cells)')
    old, new = mask_box(m_raw), mask_box(t_mask)
    diag = ((new[2] - new[0]) ** 2 + (new[3] - new[1]) ** 2) ** 0.5
    small_src, small_pose = shrink(src_np), shrink(pose)
    legend = ' '.join(f'{c}={w}' for w, c in zip(words, COLOUR_NAMES))
    lines, rows, src_centres = [], [], {}
    for name, probe, row, image, cells in (('source, null prompt', null, 'source', small_src, s_cells),
                                           ('source, class prompt', classed, 'source', small_src, s_cells),
                                           ('edit, target prompt', null, 'edit', small_pose, t_cells)):
        line = [tile(image, name)]
        for b, (lo, hi) in enumerate(bands):
            maps = probe.maps(row, b, schedule, grid)
            c, moved, gap = part_centres(maps, cells, pos), None, None
            if row == 'edit':
                moved = move_points(src_centres[b], old, new)
                gap = [round(float(g), 3) for g in (c - moved).norm(dim=1) / diag]
            elif probe is null:
                src_centres[b] = c
            overlap = map_overlap(maps, cells)
            rows.append(dict(idx=idx, img_name=rec['img_name'], target_text=prompt, row=name, blocks=f'{lo}-{hi}',
                             words=words, overlap=round(overlap, 3), box_gap=gap,
                             centres=[[round(float(v), 3) for v in p] for p in c]))
            line += [tile(draw_heat(image, m.cpu().numpy()), f'{w}, blocks {lo}-{hi}') for w, m in zip(words, maps)]
            line.append(tile(draw_parts(image, grid, cells.cpu().numpy(), part_labels(maps, cells).cpu().numpy(),
                                        c.cpu().numpy(), None if moved is None else moved.cpu().numpy()),
                             f'parts, overlap {overlap:.2f}'))
        lines.append(hstack(line))
    title = f'{idx} {rec["img_name"]} | {prompt} | {legend} | dot = part centre, cross = source part moved by one box'
    path = osp.join(args.out_dir, f'parts_{idx:03d}_{stem}.png')
    save_png(path, tile(vstack(lines), title))
    print(f'  saved {path}', flush=True)
    return rows


def print_table(rows):
    print(f'\n{"row":22s} {"blocks":>7s} {"cases":>5s} {"overlap":>8s} {"box_gap":>8s}')
    for key in dict.fromkeys((r['row'], r['blocks']) for r in rows):
        rs = [r for r in rows if (r['row'], r['blocks']) == key]
        gaps = [g for r in rs if r['box_gap'] for g in r['box_gap']]
        print(f'{key[0]:22s} {key[1]:>7s} {len(rs):5d} {np.nanmean([r["overlap"] for r in rs]):8.2f} '
              + (f'{np.mean(gaps):8.2f}' if gaps else f'{"-":>8s}'))
    print('overlap: correlation between the words\' maps on the object. Near 1 = the words do not separate the parts.\n'
          'box_gap: distance between a part\'s centre in the new pose and the source part moved by one box, over the\n'
          'object diagonal. Near 0 = the words add nothing to SRC_POS=box. Large is useful only if the sheet shows the '
          'dot on the right part.')


def main():
    p = build_parser()
    p.add_argument('--seeds', type=str, default='0,1,2', help='pose passes; the maps are read on the first one')
    p.add_argument('--parts', type=str, default='', help="part words for every record, e.g. 'head,ears,body,legs' "
                   '(empty = head,body,legs; birds: head,body,wings)')
    p.add_argument('--part_scales', type=str, default='6-9', help='1-based scales of the part maps')
    p.add_argument('--part_layers', type=str, default='3-13,14-23,24-31', help='block bands shown side by side')
    args = p.parse_args()
    args.cfg = _floats(args.cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(osp.join(args.data_root, args.data_file)) as f:
        records = json.load(f)
    todo = [int(i) for i in args.only_idx.split(',') if i.strip()]
    if not todo:
        raise ValueError('give the records with --only_idx')
    tokenizer, encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    rows, failed = [], []
    for n, idx in enumerate(todo, 1):
        rec = records[idx]
        print(f'[{n}/{len(todo)}] index={idx} {rec["img_name"]} | {rec["target_text"]}', flush=True)
        try:
            rows += probe_record(args, idx, rec, (tokenizer, encoder, vae, infinity), 'cuda')
        except Exception:
            traceback.print_exc()
            failed.append(idx)
        torch.cuda.empty_cache()
    with open(osp.join(args.out_dir, 'part_stats.jsonl'), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    if rows:
        print_table(rows)
    if failed:
        print(f'FAILED records: {failed}')
        sys.exit(1)


if __name__ == '__main__':
    main()
