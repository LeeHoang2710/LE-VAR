#!/usr/bin/env python3
"""Convert cpam_metrics.csv into a Markdown comparison table against CPAM Table II.

Usage:
  python tools/make_imba_cpam_report.py \
      --csv outputs/imba_aredit_all/cpam_metrics.csv \
      --out outputs/imba_aredit_all/CPAM_COMPARISON.md \
      --method-name "AREdit (Infinity-2B)"
"""
import argparse
import csv
import math
import os.path as osp
from collections import defaultdict

# CPAM paper Table II (IMBA, all 104 records).
# CLIPScore ↑, LPIPS (bg) ↓, DreamSim ↓, RMSE ↓
REFERENCE = [
    ('SDEdit',       28.19, 0.386, 0.239, 57.16),
    ('MasaCtrl',     28.82, 0.246, 0.121, 32.51),
    ('PnP',          29.03, 0.238, 0.075, 24.36),
    ('FPE',          29.02, 0.201, 0.056, 22.06),
    ('DiffEdit',     28.58, 0.182, 0.080, 35.81),
    ('Pix2Pix-Zero', 27.01, 0.229, 0.117, 31.30),
    ('LEDITS++',     28.74, 0.210, 0.104, 43.30),
    ('Imagic (FT)',  30.34, 0.462, 0.286, 81.55),
    ('CPAM-SD1.5 (Ours)', 29.26, 0.180, 0.072, 23.42),
    ('CPAM-SD2.1 (Ours)', 29.08, 0.125, 0.044, 19.13),
    ('CPAM-SDXL (Ours)',  29.77, 0.118, 0.044, 18.90),
]

METRICS = [
    ('clip', 'CLIPScore ↑', 2, True),   # (csv key, label, decimals, higher_is_better)
    ('lpips', 'LPIPS (bg) ↓', 3, False),
    ('ds', 'DreamSim ↓', 3, False),
    ('rmse', 'RMSE ↓', 2, False),
]


def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def _mean(rows, key):
    vals = []
    for r in rows:
        x = _f(r.get(key))
        if x is not None:
            vals.append(x)
    return sum(vals) / len(vals) if vals else None


def _fmt(v, nd):
    return '–' if v is None else f'{v:.{nd}f}'


def _load_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _select_run(rows, requested):
    runs = defaultdict(list)
    for r in rows:
        runs[str(r.get('run', '')).strip()].append(r)
    if requested:
        if requested not in runs:
            raise SystemExit(f'run {requested!r} not found; available: {sorted(runs)}')
        return requested, runs[requested]
    non_recon = [k for k in runs if 'recon' not in k.lower()]
    if not non_recon:
        raise SystemExit('no non-recon run in CSV')
    # pick the run with the most rows (normally the main AREdit run)
    name = max(non_recon, key=lambda k: len(runs[k]))
    return name, runs[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='outputs/imba_aredit_all/cpam_metrics.csv')
    ap.add_argument('--out', default='')
    ap.add_argument('--run', default='', help='specific run label; default = main non-recon run')
    ap.add_argument('--method-name', default='AREdit (Infinity-2B)')
    ap.add_argument('--title', default='IMBA evaluation — current method vs CPAM Table II')
    args = ap.parse_args()

    rows = _load_rows(args.csv)
    if not rows:
        raise SystemExit('empty CSV')
    run_name, main_rows = _select_run(rows, args.run)
    recon_rows = []
    for r in rows:
        if 'recon' in str(r.get('run', '')).lower():
            recon_rows.append(r)

    # method metrics: all rows in selected run, ignoring nan
    cur = {k: _mean(main_rows, k) for k, _, _, _ in METRICS}
    table = [(name, clip, lp, ds, rmse) for name, clip, lp, ds, rmse in REFERENCE]
    table.append((args.method_name, cur['clip'], cur['lpips'], cur['ds'], cur['rmse']))

    # best values across all methods
    best = {}
    for idx, (_, _, _, higher) in enumerate(METRICS):
        vals = [row[idx + 1] for row in table if row[idx + 1] is not None]
        if vals:
            best[idx] = max(vals) if higher else min(vals)

    lines = [f'# {args.title}', '']
    lines.append(f'Source CSV: `{args.csv}`  ')
    lines.append(f'Run: `{run_name}` — n = {len(main_rows)} cases.  ')
    lines.append('Lower is better for LPIPS, DreamSim and RMSE; higher is better for CLIPScore.')
    lines.append('')
    lines.append('| Method | CLIPScore ↑ | LPIPS (bg) ↓ | DreamSim ↓ | RMSE ↓ |')
    lines.append('|---|---:|---:|---:|---:|')
    for row in table:
        name = row[0]
        is_cur = (name == args.method_name)
        cells = []
        for mi, (_, _, nd, _) in enumerate(METRICS):
            v = row[mi + 1]
            s = _fmt(v, nd)
            if v is not None and best.get(mi) is not None and abs(v - best[mi]) < 1e-12:
                s = f'**{s}**'
            cells.append(s)
        disp = f'**{name}**' if is_cur else name
        lines.append(f'| {disp} | ' + ' | '.join(cells) + ' |')

    lines.append('')
    lines.append('## Summary')
    lines.append('')
    lines.append(f'- Current method: **{args.method_name}** — '
                 + ', '.join(f'{label} {_fmt(cur[key], nd)}' for key, label, nd, _ in METRICS) + '.')
    # ranks
    ranks = []
    for mi, (key, label, nd, higher) in enumerate(METRICS):
        v = cur[key]
        if v is None:
            ranks.append(f'{label}: n/a')
            continue
        vals = [row[mi + 1] for row in table if row[mi + 1] is not None]
        better = sum(1 for x in vals if (x > v if higher else x < v))
        ranks.append(f'{label}: #{better + 1}/{len(vals)}')
    lines.append('- Rank among table methods: ' + '; '.join(ranks) + '.')
    # deltas to CPAM-SDXL and PnP
    refs = {row[0]: row for row in table}
    for ref_name in ('CPAM-SDXL (Ours)', 'CPAM-SD1.5 (Ours)', 'PnP'):
        if ref_name not in refs:
            continue
        ref = refs[ref_name]
        parts = []
        for mi, (key, label, nd, higher) in enumerate(METRICS):
            v, rv = cur[key], ref[mi + 1]
            if v is None or rv is None:
                continue
            diff = v - rv
            sign = '+' if diff >= 0 else ''
            parts.append(f'{label} {sign}{diff:.{nd}f}')
        lines.append(f'- vs {ref_name}: ' + ', '.join(parts) + '.')
    lines.append('- Note: CPAM rows use diffusion backbones; current method uses Infinity-2B VAR. '
                 'Values are therefore not same-backbone comparisons.')
    lines.append('')

    # per-group break-down
    groups = ['all', 'retain', 'replace', 'background']
    lines.append('## Current method by retain/object group')
    lines.append('')
    lines.append('| Group | n | CLIPScore ↑ | LPIPS (bg) ↓ | DreamSim ↓ | RMSE ↓ |')
    lines.append('|---|---:|---:|---:|---:|---:|')
    for g in groups:
        if g == 'all':
            rs = main_rows
        else:
            rs = [r for r in main_rows if str(r.get('group', '')).strip() == g]
        if not rs:
            continue
        vals = [_mean(rs, key) for key, _, _, _ in METRICS]
        lines.append(f'| {g} | {len(rs)} | ' + ' | '.join(_fmt(v, nd) for v, (_, _, nd, _) in zip(vals, METRICS)) + ' |')
    lines.append('')

    # optional VAE recon floor rows
    if recon_rows:
        lines.append('## VAE reconstruction floor (reference)')
        lines.append('')
        lines.append('| Run | n | CLIPScore ↑ | LPIPS (bg) ↓ | DreamSim ↓ | RMSE ↓ |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        by_run = defaultdict(list)
        for r in recon_rows:
            by_run[str(r.get('run', '')).strip()].append(r)
        for rn, rs in by_run.items():
            vals = [_mean(rs, key) for key, _, _, _ in METRICS]
            lines.append(f'| {rn} | {len(rs)} | ' + ' | '.join(_fmt(v, nd) for v, (_, _, nd, _) in zip(vals, METRICS)) + ' |')
        lines.append('')

    out_path = args.out or osp.join(osp.dirname(osp.abspath(args.csv)), 'CPAM_COMPARISON.md')
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'[report] wrote {out_path} ({len(main_rows)} cases, run={run_name})')
    print('\n'.join(lines[:24]))


if __name__ == '__main__':
    main()
