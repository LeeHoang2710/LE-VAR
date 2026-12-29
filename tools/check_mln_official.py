#!/usr/bin/env python3
"""Run the official MLN code on PIE-Bench cases and check it against the authors' numbers.

  run     <out>/<variant>/<case id>/edited.png (+ mask.png for mln)
  report  <out>/report.md, per_case.csv, sheet_*.jpg

Variants: mln     the release exactly as is: image + two prompts, no mask given to it
          nomask  same nudging with the whole image editable and no background repair
                  (the release's own global_edit=True) -> what the mask and repair contribute
          recon   source tokens decoded without any edit -> what tokenization alone costs
The report adds 'source' (the untouched image), the CLIP score of doing nothing.

Use scripts/check_mln_official.sh, which sets up the environment.
"""
import argparse, csv, json, os, os.path as osp, sys, time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_pie_bench import mask_decode

# columns: structure, PSNR, LPIPS, MSE, SSIM, CLIP whole, CLIP edited
METRICS = ['structure_distance', 'psnr_unedit_part', 'lpips_unedit_part', 'mse_unedit_part', 'ssim_unedit_part',
           'clip_similarity_target_image', 'clip_similarity_target_image_edit_part']
HEAD = ['Structure ↓', 'PSNR ↑', 'LPIPS ×10³ ↓', 'MSE ×10⁴ ↓', 'SSIM ×10² ↑', 'CLIP whole ↑', 'CLIP edited ↑']
SCALE = [1, 1, 1e3, 1e4, 1e2, 1, 1]
README_512 = [.0125, 27.52, 41.07, 32.77, 86.01, 24.96, 21.55]     # MLN repo README, 700 images, 512 px
PAPER = [None, 29.70, 36.50, 23.30, 86.80, 26.15, 22.72]           # as listed in our comparison table


def pick_cases(mapping, n):
    """n cases in proportion to the size of each edit type, evenly spaced within a type."""
    groups = {}
    for cid, r in mapping.items():
        groups.setdefault(str(r['editing_type_id']), []).append(cid)
    n = min(n, len(mapping))
    share = {t: n * len(c) / len(mapping) for t, c in groups.items()}
    k = {t: int(s) for t, s in share.items()}
    for t in sorted(groups, key=lambda t: (k[t] - share[t], int(t)))[:n - sum(k.values())]:
        k[t] += 1
    return [groups[t][int(i * len(groups[t]) / k[t])] for t in sorted(groups, key=int) for i in range(k[t])]


def prompts(row):
    return [str(row[k]).replace('[', '').replace(']', '') for k in ('original_prompt', 'editing_prompt')]


def run(a, mapping, ids):
    sys.path.insert(0, a.mln_dir)
    from methods import switti_backbone as sb
    from methods.mln import MLN
    local = lambda name: osp.join(a.weights, name)
    sb.MODEL_IDS = {512: local(sb.MODEL_IDS[512])}
    sb.VAE_ID, sb.TEXT_ENCODERS = local(sb.VAE_ID), tuple(map(local, sb.TEXT_ENCODERS))
    t0 = time.time()
    model = MLN(512)
    print(f'loaded in {time.time() - t0:.0f}s', flush=True)
    masks, find = [], model.edit_mask
    def keep_mask(*x):
        masks.append(find(*x))
        return masks[-1]
    model.edit_mask = keep_mask

    for n, cid in enumerate(ids, 1):
        src, tgt = prompts(mapping[cid])
        img = Image.open(osp.join(a.pie_root, 'annotation_images', mapping[cid]['image_path'])).convert('RGB')
        if img.size != (512, 512):
            img = img.resize((512, 512), Image.BICUBIC)
        x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1)[None] / 127.5 - 1
        for v in a.variants.split(','):
            d = osp.join(a.out_dir, v, cid)
            if osp.isfile(osp.join(d, 'edited.png')):
                continue
            t0 = time.time()
            if v == 'recon':
                with torch.inference_mode():
                    s, y = model.s, x.to('cuda', model.s.dtype)
                    f = s.empty_fhat()
                    for si, idx in enumerate(s.vae.img_to_idxBl(y)):
                        f = s.add_scale(si, f, s.token_embed(si, idx))
                    out = (s.vae.fhat_to_img(f).float().clamp(-1, 1) + 1) / 2
            else:
                out = model.edit(x, src, tgt, global_edit=v == 'nomask', seed=a.seed)
            os.makedirs(d, exist_ok=True)
            if v == 'mln':
                m = masks.pop()[0, 0].float().cpu().numpy()
                Image.fromarray((m * 255).astype('u1')).save(osp.join(d, 'mask.png'))
            assert torch.isfinite(out).all()
            arr = (out[0].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(osp.join(d, 'tmp.png'))
            os.replace(osp.join(d, 'tmp.png'), osp.join(d, 'edited.png'))
            print(f'[{n}/{len(ids)}] {cid} {v} {time.time() - t0:.1f}s', flush=True)
    if torch.cuda.is_available():
        print(f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
    print('RUN FINISHED', flush=True)


def ci(x, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = np.random.default_rng(seed).choice(x, (4000, len(x))).mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5]), len(x)


def sheets(a, mapping, ids, variants):
    from PIL import ImageDraw
    S, H = 256, 34
    for p in range(0, len(ids), 10):
        part = ids[p:p + 10]
        cols = ['source + PIE mask', 'MLN mask'] + variants
        im = Image.new('RGB', (S * len(cols), (S + H) * len(part)), 'white')
        dr = ImageDraw.Draw(im)
        for r, cid in enumerate(part):
            row, y = mapping[cid], r * (S + H)
            src, tgt = prompts(row)
            text = f"type {row['editing_type_id']}  {cid}   {src}\n -> {tgt}      [{' | '.join(cols)}]"
            dr.text((4, y + 3), text.encode('latin-1', 'replace').decode('latin-1'), fill='black')
            img = Image.open(osp.join(a.pie_root, 'annotation_images', row['image_path'])).convert('RGB').resize((512, 512))
            A = np.asarray(img).astype(float)
            def tint(m, c):
                B = A.copy(); B[m] = B[m] * .55 + np.array(c) * .45
                return Image.fromarray(B.astype('u1'))
            gt = mask_decode(row['mask'], (512, 512)) > 0
            mm = np.asarray(Image.open(osp.join(a.out_dir, 'mln', cid, 'mask.png')).resize((512, 512), Image.NEAREST)) > 127
            tiles = [tint(gt, (255, 0, 0)), tint(mm, (0, 255, 90))] + \
                [Image.open(osp.join(a.out_dir, v, cid, 'edited.png')) for v in variants]
            for c, t in enumerate(tiles):
                im.paste(t.resize((S, S), Image.LANCZOS), (c * S, y + H))
        im.save(osp.join(a.out_dir, f'sheet_{p // 10 + 1}.jpg'), quality=88)


def report(a, mapping, ids):
    from eval_pie_bench import MetricsCalculator
    variants = a.variants.split(',')
    done = [c for c in ids if all(osp.isfile(osp.join(a.out_dir, v, c, 'edited.png')) for v in variants)]
    if not done:
        sys.exit('no finished cases')
    calc = MetricsCalculator('cuda' if torch.cuda.is_available() else 'cpu')
    rows, R = [], {}
    for n, cid in enumerate(done, 1):
        row = mapping[cid]
        src_p, tgt_p = prompts(row)
        S = np.asarray(Image.open(osp.join(a.pie_root, 'annotation_images', row['image_path'])).convert('RGB').resize((512, 512)))
        M = mask_decode(row['mask'], (512, 512))
        e, u = (np.repeat(x[:, :, None], 3, 2) for x in (M, 1 - M))
        local = u.sum() > 0
        for v in ['source'] + variants:
            T = S if v == 'source' else np.asarray(Image.open(osp.join(a.out_dir, v, cid, 'edited.png')).convert('RGB'))
            bg = local and v != 'source'
            vals = [calc.calculate_structure_distance(T, S) if v != 'source' else 0.,
                    calc.calculate_psnr(S, T, u, u) if bg else np.nan, calc.calculate_lpips(S, T, u, u) if bg else np.nan,
                    calc.calculate_mse(S, T, u, u) if bg else np.nan, calc.calculate_ssim(S, T, u, u) if bg else np.nan,
                    calc.calculate_clip_similarity(T, tgt_p), calc.calculate_clip_similarity(T, tgt_p, e)]
            d = np.abs(T.astype(float) - S).mean(2)
            r = dict(id=cid, type=row['editing_type_id'], variant=v, **dict(zip(METRICS, vals)),
                     change_inside=d[M > 0].mean(), change_outside=d[M == 0].mean() if local else np.nan)
            if v == 'mln' and local:
                g = np.asarray(Image.fromarray((M * 255).astype('u1')).resize((32, 32), Image.BOX)) > 127
                m = np.asarray(Image.open(osp.join(a.out_dir, v, cid, 'mask.png'))) > 127
                if g.any() and m.any():
                    r.update(mask_area=g.mean(), mask_precision=g[m].mean(), mask_recall=m[g].mean(),
                             mask_iou=(g & m).sum() / (g | m).sum())
            rows.append(r); R[cid, v] = r
        if n % 10 == 0 or n == len(done):
            print(f'scored {n}/{len(done)}', flush=True)
    keys = max((list(r) for r in rows), key=len)
    with open(osp.join(a.out_dir, 'per_case.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

    col = lambda v, k: np.array([R[c, v].get(k, np.nan) for c in done], float)
    fmt = lambda x, i: '–' if x is None or not np.isfinite(x) else f'{x:.4f}' if i == 0 else f'{x:.2f}'
    L = [f'# Official MLN on {len(done)} PIE-Bench cases\n',
         f'Unmodified release at commit `3824c21`, Switti 512 px, seed {a.seed}. '
         'Cases follow the proportions of the 10 edit types. '
         'Brackets: 95% bootstrap interval over cases.\n',
         '| | ' + ' | '.join(HEAD) + ' |', '|---|' + '---:|' * len(HEAD),
         '| MLN paper, 700 images | ' + ' | '.join(fmt(x, i) for i, x in enumerate(PAPER)) + ' |',
         '| MLN README, 700 images | ' + ' | '.join(fmt(x, i) for i, x in enumerate(README_512)) + ' |']
    inside = []
    for v in variants + ['source']:
        cells = []
        for i, k in enumerate(METRICS):
            if not np.isfinite(col(v, k)).any() or (v == 'source' and i == 0):
                cells.append('–'); continue
            m, lo, hi, _ = ci(col(v, k) * SCALE[i])
            cells.append(f'**{fmt(m, i)}** [{fmt(lo, i)}, {fmt(hi, i)}]' if v == 'mln' else fmt(m, i))
            if v == 'mln':
                inside.append((HEAD[i], lo <= README_512[i] <= hi))
        L.append(f'| {v}, our run | ' + ' | '.join(cells) + ' |')
    L += ['', 'README value inside our interval: ' + ', '.join(f'{h[:-2]} {"yes" if ok else "**no**"}' for h, ok in inside) + '.', '',
          '## Does it edit, and in the right place?\n']
    for k, nm in (('clip_similarity_target_image', 'whole image'), ('clip_similarity_target_image_edit_part', 'edited region')):
        for v in [v for v in variants if v != 'recon']:
            m, lo, hi, n = ci(col(v, k) - col('source', k))
            L.append(f'- CLIP gain over the untouched source, {nm}, {v}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}], '
                     f'higher in {(col(v, k) > col("source", k)).sum()}/{n} cases')
    for v in variants:
        L.append(f'- mean pixel change (0-255), {v}: {np.nanmean(col(v, "change_inside")):.1f} inside the PIE mask, '
                 f'{np.nanmean(col(v, "change_outside")):.1f} outside')
    p, ar = col('mln', 'mask_precision'), col('mln', 'mask_area')
    ok = np.isfinite(p)
    L.append(f'- MLN mask vs PIE mask ({ok.sum()} local edits): precision {p[ok].mean():.2f} (random placement {ar[ok].mean():.2f}), '
             f'recall {np.nanmean(col("mln", "mask_recall")):.2f}, IoU {np.nanmean(col("mln", "mask_iou")):.2f}; '
             f'better than random in {(p[ok] > ar[ok]).sum()}/{ok.sum()}')
    L += ['', '## MLN by edit type\n', '| Type | n | PSNR | CLIP whole gain | CLIP edited gain | Mask precision / random |', '|---|---:|---:|---:|---:|---:|']
    names = 'random,change object,add object,delete object,change content,change pose,change color,change material,change background,change style'.split(',')
    ty = np.array([int(mapping[c]['editing_type_id']) for c in done])
    mean = lambda x: f'{np.nanmean(x):.2f}' if np.isfinite(x).any() else '–'
    for t in sorted(set(ty)):
        s = ty == t
        g = [(col('mln', k) - col('source', k))[s] for k in METRICS[-2:]]
        L.append(f'| {t} {names[t]} | {s.sum()} | {mean(col("mln", METRICS[1])[s])} | {g[0].mean():+.2f} | {g[1].mean():+.2f} | {mean(p[s])} / {mean(ar[s])} |')
    text = '\n'.join(L) + '\n'
    open(osp.join(a.out_dir, 'report.md'), 'w').write(text)
    sheets(a, mapping, done, variants)
    print(text)
    print('REPORT FINISHED', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['run', 'report'])
    p.add_argument('--mln_dir', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--pie_root', default='data/PIE_Bench')
    p.add_argument('--out_dir', default='outputs/mln_official')
    p.add_argument('--cases', type=int, default=50)
    p.add_argument('--ids', default='', help='comma-separated case ids instead of --cases')
    p.add_argument('--variants', default='mln,nomask,recon')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if 'mln' not in a.variants.split(','):
        p.error('--variants must include mln')
    a.mln_dir, a.weights = osp.abspath(a.mln_dir), osp.abspath(a.weights)
    mapping = json.load(open(osp.join(a.pie_root, 'mapping_file.json')))
    for r in mapping.values():
        if isinstance(r['mask'], str):
            r['mask'] = r['mask'].strip('[]').replace(',', ' ')
    ids = [x for x in a.ids.split(',') if x] or pick_cases(mapping, a.cases)
    (run if a.step == 'run' else report)(a, mapping, ids)


if __name__ == '__main__':
    main()
