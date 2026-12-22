"""Run SPACE-VAR editing on PIE-Bench with Infinity-2B/8B.

Per case outputs:
  <out_dir>/<case_id>/edited.png     edited image
  <out_dir>/<case_id>/compare.png    source | source + given mask | edited
  <out_dir>/<case_id>/meta.json      retain_object flag and per-scale info
Run summary:
  <out_dir>/compare_sheet.png        grid of compare.png for selected cases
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
from PIL import Image, ImageDraw, ImageFont

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer,
                          load_transformer, transform)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.space_var_editor import SpaceVarConfig, space_var_edit
from infinity.models.pie_mask_utils import (
    decode_rle_mask, overlay_mask_on_source, resize_mask_to, strip_edit_brackets,
)


def build_parser():
    p = argparse.ArgumentParser()
    add_common_arguments(p)
    p.add_argument('--pie_root', default='data/PIE_Bench')
    p.add_argument('--out_dir', default='outputs/pie_space_var')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--limit', type=int, default=-1)
    p.add_argument('--ids', type=str, default='')
    p.add_argument('--overwrite', type=int, default=0)
    p.add_argument('--retain_filter', type=str, default='all',
                   choices=['all', 'true', 'false'])
    p.add_argument('--anchor_end', type=int, default=0,
                   help='1-based last source-anchored scale (0 = edit from scale 1, no source copy)')
    p.add_argument('--edit_end', type=int, default=7,
                   help='1-based last differential-edit scale (default 7)')
    p.add_argument('--eta_schedule', type=str, default='1.0,1.0,1.0,1.0,1.0,1.0,1.0')
    p.add_argument('--edit_mode', type=str, default='target', choices=['target', 'differential'],
                   help='target: target-prompt CFG probability inside mask; differential: anchored Q_t - Q_s')
    p.add_argument('--edit_strength', type=float, default=0.5,
                   help='blend strength toward target probability inside mask (0..1)')
    p.add_argument('--contrast_gate', type=float, default=0.15,
                   help='per-bit prompt-contrast gate scale (0 disables; larger preserves more)')
    p.add_argument('--source_rho', type=float, default=0.80)
    p.add_argument('--conf_margin', type=float, default=0.0,
                   help='bits with |Q_edit - 0.5| < margin revert to source anchor (0 = disabled)')
    p.add_argument('--coarse_mask_full', type=int, default=2,
                   help='first N scales use full edit gate instead of coarse area-averaged mask')
    p.add_argument('--use_soft_edit', type=int, default=1)
    p.add_argument('--use_cgma', type=int, default=1)
    p.add_argument('--cgma_lambda', type=float, default=0.25)
    p.add_argument('--cgma_start_scale', type=int, default=3,
                   help='1-based first scale where CGMA source attention is active')
    p.add_argument('--cgma_layer_start', type=int, default=14)
    p.add_argument('--cgma_layer_end', type=int, default=-1)
    p.add_argument('--cgma_rows', type=str, default='e', choices=['e', 'eu'])
    p.add_argument('--use_retain_flag', type=int, default=1)
    p.add_argument('--use_residual_gate', type=int, default=1)
    p.add_argument('--gate_dilate', type=int, default=0)
    p.add_argument('--gate_blur', type=int, default=0)
    p.add_argument('--probe_editability', type=int, default=1)
    p.add_argument('--top_k', type=int, default=900)
    p.add_argument('--top_p', type=float, default=0.97)
    p.add_argument('--sheet_cols', type=int, default=2,
                   help='columns in compare_sheet.png (0 = disable)')
    p.add_argument('--sheet_cell_width', type=int, default=900,
                   help='width in pixels of one compare.png cell in the contact sheet')
    p.add_argument('--sheet_max_cases', type=int, default=40,
                   help='max cases per contact-sheet image; larger runs are split')
    return p


def _encode_prompt_quiet(tokenizer, encoder, prompt):
    tokens = tokenizer(text=[prompt], max_length=512, padding='max_length',
                       truncation=True, return_tensors='pt')
    input_ids = tokens.input_ids.cuda(non_blocking=True)
    mask = tokens.attention_mask.cuda(non_blocking=True)
    features = encoder(input_ids=input_ids, attention_mask=mask)['last_hidden_state'].float()
    lens = mask.sum(dim=-1).tolist()
    cu_seqlens_k = torch.nn.functional.pad(
        mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    ltext = max(lens)
    kv_compact = [feat_i[:len_i] for len_i, feat_i in zip(lens, features.unbind(0))]
    return (torch.cat(kv_compact, dim=0), lens, cu_seqlens_k, ltext)


def _load_mask(mask_path, mapping_mask, size_hw):
    h, w = int(size_hw[0]), int(size_hw[1])
    if osp.exists(mask_path):
        mask = np.asarray(Image.open(mask_path).convert('L')) > 127
    else:
        mask = decode_rle_mask(mapping_mask)
    if mask.shape != (h, w):
        mask = resize_mask_to(mask, (h, w))
    return mask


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


def _load_retain_labels(pie_root):
    p = osp.join(pie_root, 'retain_object.json')
    if osp.exists(p):
        return json.loads(open(p).read())
    return {}


def _load_sheet_font(size: int):
    for path in (
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    ):
        if osp.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_text(draw, text, font, max_w):
    text = str(text or '')
    if draw.textlength(text, font=font) <= max_w:
        return text
    ell = '...'
    while text and draw.textlength(text + ell, font=font) > max_w:
        text = text[:-1]
    return (text + ell) if text else ell


def make_compare_sheet(items, out_dir, retain_labels, cols=2, cell_width=900,
                       max_cases=40):
    """Render compare.png for selected cases into one or more contact sheets."""
    if int(cols) <= 0:
        return []
    entries = []
    for cid, row in items:
        cid = str(cid)
        p = osp.join(out_dir, cid, 'compare.png')
        if osp.exists(p):
            try:
                im = Image.open(p).convert('RGB')
            except Exception:
                continue
            entries.append((cid, row, im))
    if not entries:
        print('[space_var] contact sheet: no compare.png found', flush=True)
        return []

    cell_width = max(120, int(cell_width))
    max_cases = max(1, int(max_cases))
    chunks = [entries[i:i + max_cases] for i in range(0, len(entries), max_cases)]
    font = _load_sheet_font(15)
    label_h = 30
    pad = 8
    written = []
    for ci, chunk in enumerate(chunks):
        # preserve aspect ratio of compare.png (usually 3:1)
        ratio = chunk[0][2].height / max(1, chunk[0][2].width)
        cell_h = max(60, int(round(cell_width * ratio)))
        ncols = max(1, min(int(cols), len(chunk)))
        nrows = (len(chunk) + ncols - 1) // ncols
        sheet_w = pad + ncols * (cell_width + pad)
        sheet_h = pad + nrows * (label_h + cell_h + pad)
        sheet = Image.new('RGB', (sheet_w, sheet_h), (244, 241, 234))
        draw = ImageDraw.Draw(sheet)
        for i, (cid, row, im) in enumerate(chunk):
            r, c = divmod(i, ncols)
            x = pad + c * (cell_width + pad)
            y = pad + r * (label_h + cell_h + pad)
            retain = bool(retain_labels.get(cid, True))
            typ = row.get('editing_type_id', '')
            instr = str(row.get('editing_instruction', '') or '').strip()
            label = f'{cid} | retain={str(retain).lower()} | type={typ} | {instr}'
            draw.rectangle([x, y, x + cell_width, y + label_h], fill=(30, 42, 38))
            text_col = (220, 240, 230) if retain else (255, 225, 205)
            draw.text((x + 7, y + 6), _fit_text(draw, label, font, cell_width - 14),
                      fill=text_col, font=font)
            img_y = y + label_h
            # preserve aspect; center inside cell
            tw, th = im.size
            scale = min(cell_width / max(1, tw), cell_h / max(1, th))
            nw, nh = max(1, int(round(tw * scale))), max(1, int(round(th * scale)))
            thumb = im.resize((nw, nh), Image.LANCZOS)
            ox = x + (cell_width - nw) // 2
            oy = img_y + (cell_h - nh) // 2
            sheet.paste(thumb, (ox, oy))
        if len(chunks) == 1:
            out_path = osp.join(out_dir, 'compare_sheet.png')
        else:
            out_path = osp.join(out_dir, f'compare_sheet_{ci + 1:03d}.png')
        sheet.save(out_path, format='PNG', compress_level=6)
        written.append(out_path)
        print(f'[space_var] contact sheet: {out_path} '
              f'({len(chunk)} cases, {ncols} cols)', flush=True)
    return written


def main():
    args = build_parser().parse_args()
    device = 'cuda'
    pie_root = args.pie_root
    mapping = json.loads(open(osp.join(pie_root, 'mapping_file.json')).read())
    retain_labels = _load_retain_labels(pie_root)
    image_root = osp.join(pie_root, 'annotation_images')
    mask_root = osp.join(pie_root, 'masks')
    os.makedirs(args.out_dir, exist_ok=True)

    items = list(mapping.items())
    wanted = [x.strip() for x in str(args.ids).split(',') if x.strip()]
    if wanted:
        ws = set(wanted)
        items = [(cid, r) for cid, r in items if str(cid) in ws]
    if args.retain_filter != 'all':
        want = args.retain_filter == 'true'
        items = [(cid, r) for cid, r in items
                 if bool(retain_labels.get(str(cid), False)) == want]
    if args.start and args.start > 0:
        items = items[int(args.start):]
    if args.limit is not None and int(args.limit) >= 0:
        items = items[:int(args.limit)]

    eta_schedule = tuple(float(x) for x in str(args.eta_schedule).split(',') if x.strip())
    cfg = SpaceVarConfig(
        anchor_end=int(args.anchor_end), edit_end=int(args.edit_end),
        eta_schedule=eta_schedule, edit_mode=str(args.edit_mode),
        edit_strength=float(args.edit_strength),
        contrast_gate=float(args.contrast_gate),
        source_rho=float(args.source_rho),
        conf_margin=float(args.conf_margin),
        coarse_mask_full=int(args.coarse_mask_full),
        use_soft_edit=bool(args.use_soft_edit), use_cgma=bool(args.use_cgma),
        cgma_lambda=float(args.cgma_lambda),
        cgma_start_scale=int(args.cgma_start_scale),
        cgma_layer_start=int(args.cgma_layer_start),
        cgma_layer_end=int(args.cgma_layer_end), cgma_rows=str(args.cgma_rows),
        use_retain_flag=bool(args.use_retain_flag),
        use_residual_gate=bool(args.use_residual_gate),
        gate_dilate=int(args.gate_dilate), gate_blur=int(args.gate_blur),
        probe_editability=bool(args.probe_editability),
        cfg=float(args.cfg), tau=float(args.tau), top_k=int(args.top_k),
        top_p=float(args.top_p), seed=int(args.seed),
    )
    anchor_desc = 'none' if cfg.anchor_end <= 0 else f'1..{cfg.anchor_end}'
    print(f'[space_var] cases={len(items)} anchor={anchor_desc} '
          f'edit={cfg.anchor_end + 1}..{cfg.edit_end} '
          f'refine={cfg.edit_end + 1}..13 mode={cfg.edit_mode} soft={cfg.use_soft_edit} '
          f'cgma={cfg.use_cgma}(lambda={cfg.cgma_lambda}) '
          f'gate={cfg.use_residual_gate}', flush=True)

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    vae.eval()
    infinity.eval()

    n_ok = n_skip = n_fail = 0
    for pos, (case_id, row) in enumerate(items, 1):
        case_id = str(case_id)
        rec_dir = osp.join(args.out_dir, case_id)
        edit_path = osp.join(rec_dir, 'edited.png')
        cmp_path = osp.join(rec_dir, 'compare.png')
        if (not args.overwrite) and osp.exists(edit_path) and osp.exists(cmp_path):
            n_skip += 1
            continue
        t0 = time.time()
        try:
            pil_img = Image.open(osp.join(image_root, row['image_path'])).convert('RGB')
            src_np = np.asarray(pil_img)
            H, W = src_np.shape[:2]
            roi = _load_mask(osp.join(mask_root, f'{case_id}.png'),
                             row.get('mask'), (H, W))
            if not roi.any():
                print(f'[{pos}/{len(items)}] {case_id} skip: empty mask', flush=True)
                n_skip += 1
                continue
            source_prompt = strip_edit_brackets(row.get('original_prompt', ''))
            target_prompt = strip_edit_brackets(row.get('editing_prompt', ''))
            if not source_prompt:
                source_prompt = target_prompt

            h_div_w = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - H / W))]
            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w][args.pn]['pixel']
            scale_schedule = [(1, h, w) for (_, h, w) in
                              dynamic_resolution_h_w[h_div_w][args.pn]['scales']]
            vae_scale_schedule = ([(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
                                  if args.apply_spatial_patchify else scale_schedule)

            retain = bool(retain_labels.get(case_id, True))
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                src_cond = _encode_prompt_quiet(text_tokenizer, text_encoder, source_prompt)
                tgt_cond = _encode_prompt_quiet(text_tokenizer, text_encoder, target_prompt)
                mask_t = _transform_mask(roi, tgt_h, tgt_w)
                mask_t = torch.from_numpy(mask_t.astype(np.float32)).to(device)
                out = space_var_edit(
                    infinity, vae, scale_schedule, vae_scale_schedule, src_bits,
                    src_cond, tgt_cond, mask_t, cfg, retain_object=retain)

            edited = out['edited']
            src_rgb = ((inp[0].float() + 1.0) * 0.5).permute(1, 2, 0).mul(255).clamp(0, 255).cpu().numpy().astype(np.uint8)
            overlay = overlay_mask_on_source(src_rgb, mask_t.detach().cpu().numpy() > 0.5)
            compare = np.concatenate([src_rgb, overlay, edited], axis=1)
            os.makedirs(rec_dir, exist_ok=True)
            Image.fromarray(edited).save(edit_path)
            Image.fromarray(compare).save(cmp_path)
            meta = dict(case_id=case_id, retain_object=retain,
                        source_prompt=source_prompt, target_prompt=target_prompt,
                        editing_instruction=row.get('editing_instruction', ''),
                        editing_type_id=str(row.get('editing_type_id', '')),
                        config=dict(anchor_end=cfg.anchor_end, edit_end=cfg.edit_end,
                                    eta_schedule=list(cfg.eta_schedule), edit_mode=cfg.edit_mode,
                                    edit_strength=cfg.edit_strength,
                                    contrast_gate=cfg.contrast_gate,
                                    cgma=cfg.use_cgma, cgma_lambda=cfg.cgma_lambda,
                                    cgma_start_scale=cfg.cgma_start_scale,
                                    cgma_layer_start=cfg.cgma_layer_start,
                                    use_soft_edit=cfg.use_soft_edit,
                                    use_residual_gate=cfg.use_residual_gate,
                                    source_rho=cfg.source_rho,
                                    conf_margin=cfg.conf_margin,
                                    coarse_mask_full=cfg.coarse_mask_full,
                                    cfg=cfg.cfg, tau=cfg.tau, seed=cfg.seed),
                        scales=out.get('scales', []))
            json.dump(meta, open(osp.join(rec_dir, 'meta.json'), 'w'), indent=2)
            n_ok += 1
            print(f'[{pos}/{len(items)}] {case_id} ok | retain={retain} '
                  f'mask={roi.mean():.4f} edited={edited.shape} '
                  f'{time.time() - t0:.1f}s', flush=True)
        except Exception as exc:
            n_fail += 1
            print(f'[{pos}/{len(items)}] {case_id} FAILED: {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc()
            continue
    print(f'[space_var] done: ok={n_ok} skip={n_skip} fail={n_fail}', flush=True)
    try:
        make_compare_sheet(items, args.out_dir, retain_labels,
                           cols=int(args.sheet_cols),
                           cell_width=int(args.sheet_cell_width),
                           max_cases=int(args.sheet_max_cases))
    except Exception as exc:
        print(f'[space_var] contact sheet FAILED: {type(exc).__name__}: {exc}', flush=True)


if __name__ == '__main__':
    main()
