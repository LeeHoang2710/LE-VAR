#!/usr/bin/env python3
"""Run the official MLN code on PIE-Bench cases and check it against the authors' numbers.

  run     <out>/<variant>/<case id>/edited.png (+ mask.png, and words.txt for mlnfix)
  report  <out>/report.md, per_case.csv, sheet_*.jpg

Variants (Switti has 10 scales; "copied" ones are taken from the source image):
  mln      the release exactly as is: image + two prompts, no mask given to it
  paper    the method as written in the paper, see PAPER_STYLE below
  papergt  paper, but with PIE's own edit mask: a wrong mask cannot be the reason it fails
  free4    papergt, but only 4 scales copied and no pull to the source inside the mask
  free2    the same with 2 scales copied -> do the copied scales block the edit?
  recon    source tokens decoded without any edit -> what tokenization alone costs
Older variants, still available:
  mlnfix   mln, but its mask compares the right words (see fixed_mask)
  mlngt    mln with PIE's own edit mask
  nomask   mln with the whole image editable and no background repair (the release's global_edit=True)
Style edits (type 9) use no mask and no background repair in every variant, as the paper specifies.
The report adds 'source' (the untouched image), the CLIP score of doing nothing.

Use scripts/check_mln_official.sh, which sets up the environment.
"""
import argparse, csv, difflib, json, os, os.path as osp, sys, time
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_pie_bench import mask_decode

# columns: structure, PSNR, LPIPS, MSE, SSIM, CLIP whole, CLIP edited
MASKED = ('mln', 'mlnfix', 'mlngt', 'paper', 'papergt', 'free4', 'free2')       # variants that find or get an edit mask
ALL = 'mln,paper,papergt,free4,free2,recon'
# Paper vs release: 6 scales copied instead of 5 (Sec. 4, 6.3), guidance off from scale 8 instead of 9
# (Sec. 6.3), no (1 - TV)^1.5 factor (Eq. 9), attention maps normalized one by one (Sec. 3.3).
# alpha (Fig. 7), beta = 12, q = 0.80 and the repair (5 steps, tau 0.2) are the same in both.
PAPER_STYLE = {                          # copied scales, pull inside the mask, mask
    'paper': (6, True, 'words'), 'papergt': (6, True, 'pie'),
    'free4': (4, False, 'pie'), 'free2': (2, False, 'pie')}
PAPER_CFG_OFF = 8

# The evenly spaced selection has 13 cases that cannot show whether an edit works. They are replaced by
# cases of the same edit type, chosen from the source image, prompts and PIE mask before any result of
# the new case was seen. Cases that are clear tests stay, also where MLN fails on them.
SWAPS = {
    '000000000014': ('000000000094', 'raised hands would be outside the picture'),
    '000000000042': ('000000000062', 'the wolf is almost invisible in the source'),
    '000000000070': ('000000000082', 'the source already looks sunny'),
    '113000000006': ('121000000002', 'photo -> painting of a framed face: no clear target'),
    '312000000003': ('312000000002', 'tiny scattered bats'),
    '313000000006': ('321000000005', 'PIE marks the lamp, the prompt removes the chair'),
    '413000000003': ('421000000002', 'wedding cookies: no clear target'),
    '513000000003': ('511000000002', 'the prompt never mentions the spoons that should move'),
    '522000000001': ('522000000000', 'the face is only a few pixels wide'),
    '713000000003': ('721000000000', 'cottony couch: no clear target'),
    '814000000002': ('811000000003', 'sunset with a blue sky contradicts itself'),
    '911000000000': ('921000000003', 'the source already looks like a photo'),
    '914000000002': ('924000000002', 'realistic photo of a fantasy scene: no clear target')}
METRICS = ['structure_distance', 'psnr_unedit_part', 'lpips_unedit_part', 'mse_unedit_part', 'ssim_unedit_part',
           'clip_similarity_target_image', 'clip_similarity_target_image_edit_part']
HEAD = ['Structure ↓', 'PSNR ↑', 'LPIPS ×10³ ↓', 'MSE ×10⁴ ↓', 'SSIM ×10² ↑', 'CLIP whole ↑', 'CLIP edited ↑']
SCALE = [1, 1, 1e3, 1e4, 1e2, 1, 1]
README_512 = [.0125, 27.52, 41.07, 32.77, 86.01, 24.96, 21.55]     # MLN repo README, 700 images, 512 px
PAPER_IOU = .63                                                     # paper, Table 5, q=80, 512 px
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


# Entries of the release's stop-word list that name things or poses. Skipping them hides the edited
# word in prompts such as "cat -> dog".
NOT_STOPWORDS = {'cat</w>', 'cup</w>', 'ocean</w>', 'rocks</w>', 'standing</w>'}


def word_pairs(src, tgt, stop):
    """Content tokens of both prompts, matched by word: [(source position or None, target position or None)]."""
    S, T = ([(i, w) for i, w in enumerate(x[:77]) if w not in stop] for x in (src, tgt))
    out = []
    for _, i0, i1, j0, j1 in difflib.SequenceMatcher(None, [w for _, w in S], [w for _, w in T], autojunk=False).get_opcodes():
        for k in range(max(i1 - i0, j1 - j0)):
            out.append((S[i0 + k][0] if i0 + k < i1 else None, T[j0 + k][0] if j0 + k < j1 else None))
    return out


def token_maps(s, si, f_hat, cond):
    """Attention map of every text token [77, pn, pn], averaged exactly like the release's word_attention."""
    maps, pn = [], s.patch_nums[si]
    s._forward(si, f_hat, cond, both=False, attn=maps)
    return torch.cat(maps, 0)[:30].mean(1)[3:27].mean(0).T.reshape(-1, pn, pn)


def fixed_mask(model, image, c_src, c_tgt, src, tgt, normalize=False):
    """MLN's mask (paper Eq. 7-8) with the word selection of the release repaired; the rest is unchanged.
    The release (1) reads each word's map one token too early, because it drops the start token from the
    word list but not from the maps, (2) uses the source word positions for the target prompt too, so an
    inserted word misaligns all later ones, and (3) skips content words such as 'cat' as stop words."""
    from methods.switti_backbone import STOPWORDS
    s, last = model.s, len(model.s.patch_nums) - 1
    f = s.vae.img_to_fhat(image)[last - 1]
    A, B = (token_maps(s, last, f.clone(), c) for c in (c_src, c_tgt))
    tok = s.clip[0].tokenizer
    ws, wt = (tok.convert_ids_to_tokens(tok([x])['input_ids'][0]) for x in (src, tgt))
    pairs = word_pairs(ws, wt, STOPWORDS - NOT_STOPWORDS) or word_pairs(ws, wt, set())
    if normalize:                        # paper: every attention map is scaled to [0, 1] first
        A, B = ((m - m.amin((1, 2), True)) / (m.amax((1, 2), True) - m.amin((1, 2), True)).clamp(min=1e-9) for m in (A, B))
    zero = torch.zeros_like(A[0])
    d = torch.stack([((zero if i is None else A[i]) - (zero if j is None else B[j])).abs() for i, j in pairs])
    d = (d / d.max()).mean(0)
    d = (d / d.max()).float()
    words = [('-' if i is None else ws[i], '-' if j is None else wt[j]) for i, j in pairs]
    return (d > torch.quantile(d, model.p['q'])).float()[None, None].to(s.dtype), words


def pie_mask(row, grid=32):
    m = np.asarray(Image.fromarray((mask_decode(row['mask'], (512, 512)) * 255).astype('u1')).resize((grid, grid), Image.BOX))
    return m > 127 if (m > 127).any() else m == m.max()


def is_style(row):
    return str(row['editing_type_id']) == '9'


def edit_with(model, image, src, tgt, mask, copied, alphas, cfg_off, gamma, seed, repair=True, coarse='bilinear'):
    """The release's editing loop with its settings as arguments; the sampling and nudging step is the
    release's own. gamma = 0 switches its (1 - TV)^gamma factor off."""
    from methods.mln import BETA, CFG
    s = model.s
    s.seed = seed
    cond = s.encode_prompt(tgt, src)                 # source prompt as the negative, as in both releases
    idx, f = s.vae.img_to_idxBl(image), s.empty_fhat()
    for si, pn in enumerate(s.patch_nums):
        if si < copied:
            h = s.token_embed(si, idx[si])
        else:
            m = mask if coarse == 'bilinear' else torch.nn.functional.interpolate(mask, size=(pn, pn), mode=coarse)
            h = s.step(si, f.clone(), cond, CFG, cfg_off, idx[si], alphas[si], BETA, m, gamma)
        f = s.add_scale(si, f, h)
    if repair:
        f = model.refine(image, f, mask)
    return (s.vae.fhat_to_img(f).float().clamp(-1, 1) + 1) / 2


@torch.inference_mode()
def paper_edit(model, x, row, v, seed):
    """One edit with a PAPER_STYLE variant -> image, mask, word pairs."""
    s, (src, tgt), (copied, pull, kind) = model.s, prompts(row), PAPER_STYLE[v]
    image, words, style = x.to('cuda', s.dtype), [], is_style(row)
    grid = s.patch_nums[-1]
    if style:
        mask = torch.ones(1, 1, grid, grid, device='cuda', dtype=s.dtype)
    elif kind == 'pie':
        mask = torch.from_numpy(pie_mask(row, grid)).to(image.device, s.dtype)[None, None]
    else:
        mask, words = fixed_mask(model, image, s.encode_prompt(src, tgt), s.encode_prompt(tgt, src), src, tgt, normalize=True)
    alphas = model.p['alphas'] if pull else [0.] * len(s.patch_nums)
    # small coarse grids: average the mask, so that a thin edit area is not skipped
    return edit_with(model, image, src, tgt, mask, copied, alphas, PAPER_CFG_OFF, 0., seed, repair=not style,
                     coarse='bilinear' if pull else 'area'), mask, words


def settings(v, row):
    """Saved with every result, so that results made with other settings are redone."""
    if v in PAPER_STYLE:
        return f'{v} {PAPER_STYLE[v]} cfg_off={PAPER_CFG_OFF} style={is_style(row)}'
    return f'{v} style' if is_style(row) and v in MASKED else v


def finished(d, v, row):
    if not osp.isfile(osp.join(d, 'edited.png')):
        return False
    f = osp.join(d, 'settings.txt')                  # missing in results of the first script version
    return (open(f).read() if osp.isfile(f) else v) == settings(v, row)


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
    released, now = model.edit_mask, {}      # now: variant, prompts and mask of the current edit
    def edit_mask(image, c_src, c_tgt, source_prompt):
        if now['v'] == 'mlnfix':
            now['mask'], now['words'] = fixed_mask(model, image, c_src, c_tgt, now['src'], now['tgt'])
        elif now['v'] == 'mlngt':
            now['mask'] = torch.from_numpy(pie_mask(now['row'])).to(image.device, image.dtype)[None, None]
        else:
            now['mask'] = released(image, c_src, c_tgt, source_prompt)
        return now['mask']
    model.edit_mask = edit_mask

    for n, cid in enumerate(ids, 1):
        src, tgt = prompts(mapping[cid])
        img = Image.open(osp.join(a.pie_root, 'annotation_images', mapping[cid]['image_path'])).convert('RGB')
        if img.size != (512, 512):
            img = img.resize((512, 512), Image.BICUBIC)
        x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1)[None] / 127.5 - 1
        for v in a.variants.split(','):
            d = osp.join(a.out_dir, v, cid)
            if finished(d, v, mapping[cid]):
                continue
            t0 = time.time()
            if v == 'recon':
                with torch.inference_mode():
                    s, y = model.s, x.to('cuda', model.s.dtype)
                    f = s.empty_fhat()
                    for si, idx in enumerate(s.vae.img_to_idxBl(y)):
                        f = s.add_scale(si, f, s.token_embed(si, idx))
                    out = (s.vae.fhat_to_img(f).float().clamp(-1, 1) + 1) / 2
            elif v in PAPER_STYLE:
                now.clear()
                out, now['mask'], now['words'] = paper_edit(model, x, mapping[cid], v, a.seed)
            else:
                now.clear()
                now.update(v=v, src=src, tgt=tgt, row=mapping[cid])
                out = model.edit(x, src, tgt, seed=a.seed,
                                 global_edit=v == 'nomask' or (v in MASKED and is_style(mapping[cid])))
            os.makedirs(d, exist_ok=True)
            if osp.isfile(osp.join(d, 'edited.png')):
                os.remove(osp.join(d, 'edited.png'))
            if v in MASKED:
                m = now['mask'][0, 0].float().cpu().numpy() if 'mask' in now else np.ones((32, 32))
                Image.fromarray((m * 255).astype('u1')).save(osp.join(d, 'mask.png'))
            if now.get('words') and v != 'recon':
                with open(osp.join(d, 'words.txt'), 'w') as f:
                    f.writelines(f'{p}\t{q}\n' for p, q in now['words'])
            assert torch.isfinite(out).all()
            arr = (out[0].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(osp.join(d, 'tmp.png'))
            with open(osp.join(d, 'settings.txt'), 'w') as f:
                f.write(settings(v, mapping[cid]))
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
        found = [v for v in ('mln', 'mlnfix', 'paper') if v in variants]
        cols = ['source + PIE mask'] + [v + ' mask' for v in found] + variants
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
            mm = [np.asarray(Image.open(osp.join(a.out_dir, v, cid, 'mask.png')).resize((512, 512), Image.NEAREST)) > 127 for v in found]
            tiles = [tint(gt, (255, 0, 0))] + [tint(m, (0, 255, 90)) for m in mm] + \
                [Image.open(osp.join(a.out_dir, v, cid, 'edited.png')) for v in variants]
            for c, t in enumerate(tiles):
                im.paste(t.resize((S, S), Image.LANCZOS), (c * S, y + H))
        im.save(osp.join(a.out_dir, f'sheet_{p // 10 + 1}.jpg'), quality=88)


def report(a, mapping, ids):
    from eval_pie_bench import MetricsCalculator
    variants = a.variants.split(',')
    done = [c for c in ids if all(finished(osp.join(a.out_dir, v, c), v, mapping[c]) for v in variants)]
    if not done:
        sys.exit('no finished cases')
    if len(done) < len(ids):
        print(f'WARNING: only {len(done)} of {len(ids)} cases are finished')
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
            if v in MASKED and local:
                g = pie_mask(row)
                m = np.asarray(Image.open(osp.join(a.out_dir, v, cid, 'mask.png'))) > 127
                r.update(mask_area=g.mean(), mask_precision=g[m].mean(), mask_recall=m[g].mean(),
                         mask_iou=(g & m).sum() / (g | m).sum(),
                         mask_iou_best=min(g.sum(), m.sum()) / max(g.sum(), m.sum()))
            rows.append(r); R[cid, v] = r
        if n % 10 == 0 or n == len(done):
            print(f'scored {n}/{len(done)}', flush=True)
    keys = max((list(r) for r in rows), key=len)
    with open(osp.join(a.out_dir, 'per_case.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)

    col = lambda v, k: np.array([R[c, v].get(k, np.nan) for c in done], float)
    fmt = lambda x, i: '–' if x is None or not np.isfinite(x) else f'{x:.4f}' if i == 0 else f'{x:.2f}'
    L = [f'# Official MLN on {len(done)} PIE-Bench cases\n',
         f'`mln` is the unmodified release (commit `3824c21`); the other rows are explained in docs/MLN_OFFICIAL_CHECK.md. Switti 512 px, seed {a.seed}. '
         + ('Evenly spaced cases, in the proportions of the 10 edit types. ' if a.case_set == 'even' else
            f'{len(set(done) & {n for n, _ in SWAPS.values()})} unclear cases were replaced (see SWAPS), so these averages '
            'are not a fair match for the 700-image rows; use CASE_SET=even or CASES=700 for that. ') +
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
    found = [v for v in ('mln', 'mlnfix', 'paper') if v in variants]
    ar = col('mln', 'mask_area')
    ok = np.isfinite(ar)
    L += ['', f'Mask against the PIE mask, {ok.sum()} local edits. These masks always cover 20% of the image, so even perfect '
          f'placement could only reach IoU {np.nanmean(col("mln", "mask_iou_best")):.2f}; the paper reports {PAPER_IOU:.2f}.\n',
          '| Mask | Precision | Recall | IoU | Better than random |', '|---|---:|---:|---:|---:|',
          f'| random placement | {ar[ok].mean():.2f} | 0.20 | – | – |']
    for v in found:
        p = col(v, 'mask_precision')
        L.append(f'| {v} | {p[ok].mean():.2f} | {np.nanmean(col(v, "mask_recall")):.2f} | {np.nanmean(col(v, "mask_iou")):.2f} '
                 f'| {(p[ok] > ar[ok]).sum()}/{ok.sum()} |')
    L += ['', '## By edit type\n', 'Each cell: ' + ' / '.join(v for v in variants if v != 'recon') + '. Mask precision: random / ' + ' / '.join(found) + '.\n',
          '| Type | n | PSNR | CLIP whole gain | CLIP edited gain | Mask precision |', '|---|---:|---:|---:|---:|---:|']
    names = 'random,change object,add object,delete object,change content,change pose,change color,change material,change background,change style'.split(',')
    ty = np.array([int(mapping[c]['editing_type_id']) for c in done])
    mean = lambda x, f='.2f': format(np.nanmean(x), f) if np.isfinite(x).any() else '–'
    for t in sorted(set(ty)):
        k = ty == t
        cell = lambda g, f='.2f': ' / '.join(mean(g(v)[k], f) for v in variants if v != 'recon')
        L.append(f'| {t} {names[t]} | {k.sum()} | {cell(lambda v: col(v, METRICS[1]))} '
                 f'| {cell(lambda v: col(v, METRICS[5]) - col("source", METRICS[5]), "+.2f")} '
                 f'| {cell(lambda v: col(v, METRICS[6]) - col("source", METRICS[6]), "+.2f")} '
                 f'| {" / ".join([mean(ar[k])] + [mean(col(v, "mask_precision")[k]) for v in found])} |')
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
    p.add_argument('--case_set', choices=['clear', 'even'], default='clear',
                   help="clear: replace the unclear test cases listed in SWAPS")
    p.add_argument('--ids', default='', help='comma-separated case ids instead of --cases')
    p.add_argument('--variants', default=ALL)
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
    if a.case_set == 'clear' and a.cases == 50 and not a.ids:
        ids = [SWAPS[c][0] if c in SWAPS else c for c in ids]
        assert len(set(ids)) == 50
    else:
        a.case_set = 'even'
    (run if a.step == 'run' else report)(a, mapping, ids)


if __name__ == '__main__':
    main()
