"""(tools/compare_sweep.py) Comparison sheets for refine_sweep: per source image, rows = prompts, cols = source + runs,
with per-cell scores (CLIP-T gain, DINO identity, mask area) and the best cell per row highlighted.
Also a summary figure (mean scores per run, trade-off scatter).
usage: python -I tools/compare_sweep.py <sweep_dir> <out_dir> [run1,run2,...] [scores.csv]
"""
import csv, json, os, os.path as osp, sys
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SWEEP, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
FD = '/usr/share/fonts/truetype/dejavu/'
F = lambda s, b=False: ImageFont.truetype(FD + ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'), s)
f_h, f_p, f_s, f_sb = F(22, True), F(20, True), F(17), F(17, True)
T = 360           # tile size
GAP = 8
SCORE_H = 52
PROMPT_H = 34
DESC = {'r0_base': 'sum C + D', 'r1_tokC': 'token C (probe pairs)', 'r2_prior': 'r1 + prior blur(M0)',
        'r3_loose': 'r2 + loose bbox s0-4', 'r4_loose_D': 'r3, D only (alpha=0)', 'r5_loose_pm': 'r3 + prompt mask s8+'}

DESC.update({'r20_early': 'mask from start, retain s5', 'r21_early_norope': 'r20, retain w/o RoPE', 'r22_early_ret3': 'r20, retain s3', 'r23_early_ret4': 'r20, retain s4', 'r13_s5_lg1': 'ret s5, src logit +1.39', 'r14_s5_lg3': 'ret s5, src logit +2.77', 'r15_s8_lg3': 'ret s8, src logit +2.77', 'r11_ret_s5': 'r2 + retain s5', 'r10_ret_s3': 'r2 + retain s3', 'r12_ret_s6': 'r2 + retain s6', 'r16_s5_vac': 'ret s5 + vacate bg KV', 'r17_s5_vac_pm': 'r16 + prompt mask s5', 'r18_s5_vachard_pm': 'r17, vacate hard', 'r6_base_ret': 'r0 + retain (obj KV)', 'r7_tokC_ret': 'r1 + retain (obj KV)',
             'r8_prior_ret': 'r2 + retain (obj KV)', 'r9_prior_retimg': 'r2 + retain (image KV)'})
runs = sys.argv[3].split(',') if len(sys.argv) > 3 else \
    sorted(d for d in os.listdir(SWEEP) if d[:1] == 'r' and osp.isdir(osp.join(SWEEP, d)))
SCORES = sys.argv[4] if len(sys.argv) > 4 else 'scores.csv'
scores = defaultdict(dict)   # (idx) -> run -> row
for r in csv.DictReader(open(osp.join(SWEEP, SCORES))):
    if r['variant'] == 'refine':
        scores[int(r['idx'])][r['run']] = {k: float(r[k]) for k in ('clip_t', 'gain', 'dino_id', 'bg_out', 'area0', 'area')} | {'img': r['img'], 'prompt': r['prompt']}

def outline(img, mask, color, w=7):
    m = mask.convert('L').resize(img.size, Image.NEAREST)
    edge = np.array(m.filter(ImageFilter.MaxFilter(w))) != np.array(m.filter(ImageFilter.MinFilter(w)))
    a = np.array(img).copy(); a[edge] = color
    return Image.fromarray(a)

def tile(p, mask_p, color):
    im = Image.open(p).convert('RGB')
    if mask_p and osp.exists(mask_p):
        im = outline(im, Image.open(mask_p), color)
    return im.resize((T, T), Image.LANCZOS)

groups = defaultdict(list)
for idx, rr in sorted(scores.items()):
    groups[next(iter(rr.values()))['img']].append(idx)

W = (T + GAP) * (len(runs) + 1) + GAP
GREEN, RED, BEST, GREY = (0, 220, 0), (255, 40, 40), (255, 170, 0), (110, 110, 110)

for img, idxs in groups.items():
    HEAD = 70
    H = HEAD + len(idxs) * (PROMPT_H + T + SCORE_H + GAP) + 60
    cv = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(cv)
    cols = ['source  (M0 = red)'] + runs
    for c, name in enumerate(cols):
        x = GAP + c * (T + GAP)
        d.text((x, 8), name, font=f_h, fill=(20, 20, 20))
        d.text((x, 38), DESC.get(name, 'green = predicted mask'), font=f_s, fill=GREY)
    y = HEAD
    for idx in idxs:
        rr = scores[idx]; any_r = next(iter(rr.values()))
        d.text((GAP, y + 6), f'#{idx:03d}  "{any_r["prompt"]}"', font=f_p, fill=(20, 20, 20))
        y += PROMPT_H
        sub = f'{idx:03d}_{img}'
        src_dir = osp.join(SWEEP, runs[0], sub)
        cv.paste(tile(osp.join(src_dir, 'source.png'), osp.join(src_dir, 'mask_input.png'), RED), (GAP, y))
        d.text((GAP, y + T + 6), f'area M0 {any_r["area0"]:.2f}', font=f_s, fill=GREY)
        present = [r for r in runs if r in rr]
        best_gain = max(present, key=lambda r: rr[r]['gain']) if present else None
        best_dino = max(present, key=lambda r: rr[r]['dino_id']) if present else None
        for c, run in enumerate(runs, 1):
            x = GAP + c * (T + GAP); dd = osp.join(SWEEP, run, sub)
            p = osp.join(dd, 'refine_edited.png')
            if run not in rr or not osp.exists(p):
                d.rectangle([x, y, x + T, y + T], fill=(235, 235, 235)); d.text((x + 10, y + 10), 'missing', font=f_s, fill=GREY); continue
            t = tile(p, osp.join(dd, 'refine_mask_pred.png'), GREEN)
            po = osp.join(dd, 'refine_mask_obj.png')
            if osp.exists(po):                                  # target (new-object) mask, magenta
                t = outline(t, Image.open(po), (255, 0, 200), w=5)
            cv.paste(t, (x, y))
            if run == best_gain:
                d.rectangle([x - 4, y - 4, x + T + 3, y + T + 3], outline=BEST, width=5)
            s = rr[run]
            d.text((x, y + T + 4), f'gain {s["gain"]:+.3f}', font=f_sb if run == best_gain else f_s, fill=(200, 110, 0) if run == best_gain else (20, 20, 20))
            d.text((x + 150, y + T + 4), f'DINO {s["dino_id"]:.2f}', font=f_sb if run == best_dino else f_s, fill=(0, 100, 200) if run == best_dino else (20, 20, 20))
            d.text((x, y + T + 26), f'CLIP {s["clip_t"]:.3f}   area {s["area"]:.2f}', font=f_s, fill=GREY)
        y += T + SCORE_H + GAP
    d.text((GAP, y + 10), 'green = M (union), magenta = target mask  |  orange frame/text = best CLIP gain in row  |  blue = best DINO identity in row  |  gain = CLIP-T(edit) - CLIP-T(source)',
           font=f_s, fill=GREY)
    out = osp.join(OUT, f'compare_{img}.png'); cv.save(out); print(out, cv.size)

# ---- summary figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
imgs = list(groups)
mean = lambda run, key, im=None: np.mean([scores[i][run][key] for i in scores if run in scores[i] and (im is None or scores[i][run]['img'] == im)])
fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
x = np.arange(len(runs)); cmap = plt.get_cmap('tab10')
for k, (key, title) in enumerate([('gain', 'CLIP-T gain (higher = follows prompt)'), ('dino_id', 'DINO identity (higher = keeps subject)')]):
    for j, im in enumerate(imgs):
        ax[k].plot(x, [mean(r, key, im) for r in runs], 'o-', color=cmap(j), alpha=.55, label=im)
    ax[k].plot(x, [mean(r, key) for r in runs], 's-', color='black', lw=2.5, label='mean (15)')
    ax[k].set_xticks(x, runs, rotation=25); ax[k].set_title(title); ax[k].grid(alpha=.3)
ax[0].axhline(0, color='grey', lw=.8); ax[1].legend(fontsize=9)
for j, im in enumerate(imgs):
    for i, r in enumerate(runs):
        ax[2].scatter(mean(r, 'dino_id', im), mean(r, 'gain', im), color=cmap(j), s=60, marker='os^DvpXP*'[i])
    ax[2].plot([mean(r, 'dino_id', im) for r in runs], [mean(r, 'gain', im) for r in runs], color=cmap(j), alpha=.35)
for i, r in enumerate(runs):
    ax[2].scatter([], [], color='grey', marker='os^DvpXP*'[i], label=r)
ax[2].set_xlabel('DINO identity'); ax[2].set_ylabel('CLIP-T gain'); ax[2].set_title('Trade-off per image (marker = run)')
ax[2].legend(fontsize=9); ax[2].grid(alpha=.3)
plt.tight_layout(); out = osp.join(OUT, 'summary_scores.png'); plt.savefig(out, dpi=110); print(out)
