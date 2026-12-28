"""Overview image and scores for dumped cases, using the viewer's map definitions.

AUC: chance that a pixel inside the given edit mask scores above one outside it
(0.5 = no localization). Precision: share of the top-q pixels inside the given mask.
"""
import argparse, csv, difflib, json, os, os.path as osp, textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

NAMES = ['full prompt', 'MLN content words', 'shared words', 'changed words']


def norm(x):
    m = float(x.max()) if x.size else 0
    return x / m if m > 1e-9 else np.zeros_like(x)


def token_map(d, meta, mode, side, scale, blocks):
    n = [h * w for h, w in meta['scales']]
    T, off = len(meta[side]['tokens']), sum(n[:scale - 1])
    a = np.memmap(osp.join(d, f'{mode}_{side}.bin'), '<u2', 'r', shape=(meta['blocks'], sum(n), T))
    return (a[blocks[0]:blocks[1] + 1, off:off + n[scale - 1]].astype(np.float32) / 65535).mean(0).T


def align(a, b):
    out = []
    for tag, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        for k in range(max(i1 - i0, j1 - j0)):
            out.append((i0 + k if i0 + k < i1 else -1, j0 + k if j0 + k < j1 else -1, tag == 'equal'))
    return out


def diff_maps(S, T, meta):
    Z = np.zeros(S.shape[1], np.float32)
    s, t = (lambda i: S[i] if i >= 0 else Z), (lambda i: T[i] if i >= 0 else Z)
    cs, ct = meta['src']['content'], meta['tgt']['content']
    P = align(meta['src']['tokens'], meta['tgt']['tokens'])
    mean = lambda prs: norm(np.mean([np.abs(x - y) for x, y in prs], 0)) if prs else Z
    pos = [(s(cs[k]) if k < len(cs) else Z, t(ct[k]) if k < len(ct) else Z)
           for k in range(max(len(cs), len(ct)))]
    rem = [i for i, _, e in P if not e and i in cs]
    add = [j for _, j, e in P if not e and j in ct]
    return [mean([(s(i), t(j)) for i, j, _ in P]), mean(pos),
            mean([(S[i], T[j]) for i, j, e in P if e and i in cs]),
            norm(np.abs(norm(S[rem].sum(0)) - norm(T[add].sum(0))))]


def auc(x, m):
    if m.all() or not m.any() or x.max() <= 0:
        return float('nan')
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    n1, n0 = m.sum(), (~m).sum()
    return float((r[m].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='outputs/xattn')
    p.add_argument('--mode', default='fixed')
    p.add_argument('--scale', type=int, default=13)
    p.add_argument('--blocks', type=int, nargs=2, default=(3, 15))
    p.add_argument('--q', type=float, default=.8)
    p.add_argument('--out', default='overview')
    a = p.parse_args()
    ds = [d for d in sorted(os.listdir(a.dir)) if osp.isfile(osp.join(a.dir, d, 'meta.json'))]
    fig, ax = plt.subplots(len(ds), 5, figsize=(16, 3.55 * len(ds)), squeeze=False)
    rows = []
    for r, name in enumerate(ds):
        d = osp.join(a.dir, name)
        meta = json.load(open(osp.join(d, 'meta.json')))
        h, w = meta['scales'][a.scale - 1]
        S, T = (token_map(d, meta, a.mode, k, a.scale, a.blocks) for k in ('src', 'tgt'))
        img = np.asarray(Image.open(osp.join(d, 'source.jpg')))
        big = (np.asarray(Image.open(osp.join(d, 'mask.png'))) > 127) if meta['has_mask'] else None
        m = (np.asarray(Image.fromarray(big.astype('u1') * 255).resize((w, h), Image.BOX)) > 127).ravel() \
            if big is not None else None
        ext = (0, img.shape[1], img.shape[0], 0)
        ax[r, 0].imshow(img)
        if big is not None and not big.all():
            ax[r, 0].contour(big, [.5], colors='red', linewidths=1.5)
        title = f"{meta.get('group') or meta['id']}\n{meta['src']['prompt']}\n→ {meta['tgt']['prompt']}"
        ax[r, 0].set_title('\n'.join(textwrap.fill(x, 44) for x in title.split('\n')), fontsize=8, loc='left')
        for c, (nm, D) in enumerate(zip(NAMES, diff_maps(S, T, meta)), 1):
            ax[r, c].imshow(img)
            ax[r, c].imshow(D.reshape(h, w), cmap='inferno', alpha=.72, extent=ext, interpolation='bilinear', vmin=0, vmax=1)
            if big is not None and not big.all():
                ax[r, c].contour(big, [.5], colors='cyan', linewidths=1)
            row = dict(case=name, mode=a.mode, scale=a.scale, map=nm, mask_area=np.nan, auc=np.nan, precision=np.nan)
            if m is not None and D.max() > 0:
                sel = np.zeros(D.size, bool); sel[np.argsort(-D, kind='stable')[:round(D.size * (1 - a.q))]] = True
                row.update(mask_area=float(m.mean()), auc=auc(D, m), precision=float(m[sel].mean()))
            rows.append(row)
            ax[r, c].set_title(f"{nm}\nAUC {row['auc']:.2f}  prec {row['precision']:.2f} (area {row['mask_area']:.2f})"
                               if D.max() > 0 else f'{nm}\nnone', fontsize=8)
    for x in ax.ravel():
        x.axis('off')
    fig.tight_layout()
    fig.savefig(osp.join(a.dir, a.out + '.png'), dpi=75)
    with open(osp.join(a.dir, a.out + '.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for x in rows:
        print(f"{x['case'][:48]:48s} {x['map']:18s} area {x['mask_area']:.2f} auc {x['auc']:.3f} prec {x['precision']:.3f}")


if __name__ == '__main__':
    main()
