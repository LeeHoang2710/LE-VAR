"""
Is mask-refinement cue C (cross-attention) informative, or flat? (docs/EDIT1_TWEAKS.md, experiment E7)

The 14/12 report found cue C ~ constant (std ~ 0.006 at every scale), so T was Otsu on noise. This reads the
<variant>_maps.npz files of finished runs and prints, per refined scale:

    C_std    spatial std of cue C (flat if ~0)
    C_cv     std / mean
    C_in-out mean C inside M_0 minus outside it (an informative cue is clearly > 0)
    D_std, D_in-out   the same for the prompt-contrast cue D

No GPU or model needed.

usage: python3 tools/check_refine_cue.py [--variant refine] <run_dir> [<run_dir> ...]
"""
import argparse
import glob
import os.path as osp
import re
from collections import defaultdict

import numpy as np
from PIL import Image


def _resize(m, h, w):
    return np.array(Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--variant', default='refine')
    args = ap.parse_args()
    stats = defaultdict(list)                                  # (run, scale) -> rows
    for run in args.runs:
        files = sorted(glob.glob(osp.join(run, '*', f'{args.variant}_maps.npz')))
        if not files:
            print(f'[cue] no {args.variant}_maps.npz under {run}')
        for f in files:
            z = np.load(f)
            m0 = z['mask_input'] if 'mask_input' in z else None
            for key in z.files:
                mt = re.fullmatch(r'C_s(\d+)', key)
                if not mt:
                    continue
                si = int(mt.group(1))
                C = z[key].astype(np.float64)
                D = z[f'D_s{si}'].astype(np.float64) if f'D_s{si}' in z else None
                row = dict(C_std=C.std(), C_cv=C.std() / max(abs(C.mean()), 1e-8))
                if m0 is not None:
                    w = _resize(m0, *C.shape) > 0.5
                    if w.any() and (~w).any():
                        row['C_in-out'] = C[w].mean() - C[~w].mean()
                        if D is not None:
                            row['D_in-out'] = D[w].mean() - D[~w].mean()
                if D is not None:
                    row['D_std'] = D.std()
                stats[(run, si)].append(row)
    keys = ('C_std', 'C_cv', 'C_in-out', 'D_std', 'D_in-out')
    print(f'\n{"run / scale (1-based)":<52} {"n":>3} ' + ' '.join(f'{k:>9}' for k in keys))
    for (run, si), rows in sorted(stats.items()):
        vals = [np.nanmean([r.get(k, np.nan) for r in rows]) for k in keys]
        print(f'{run + " / " + str(si + 1):<52} {len(rows):>3} ' + ' '.join(f'{v:9.4f}' for v in vals))
    print('\nRead: C_std ~ 0.006 or C_in-out ~ 0 means cue C is flat (T comes from noise); then try REFINE_ALPHA=0.5.')


if __name__ == '__main__':
    main()
