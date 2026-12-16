"""
Interpret a retain-layer sweep (source + retain blocks L..31 across prompts).

Two input modes:
1) Montage image, e.g. the LE-VAR grid with columns
       source | retain blocks 0-31 | 4-31 | 7-31 | 10-31 | 14-31 | 20-31
   and rows = target prompts:
       python tools/interpret_retain_sweep.py --image grid.png --rows 5 --cols 7 \
           --col_labels 0,4,7,10,14,20 --out_dir outputs/interpret/retain_sweep
2) Run directories produced by tools/run_cpam_edit.py, one directory per block start
   (block start parsed from path, or pass --col_labels):
       python tools/interpret_retain_sweep.py --runs out/L0 out/L4 out/L7 out/L10 out/L14 out/L20 \
           --col_labels 0,4,7,10,14,20 --out_dir outputs/interpret/retain_sweep

Outputs:
    retain_sweep_metrics.json : per-column change / color_similarity + detected transition
    retain_sweep_summary.md   : human-readable interpretation + config suggestion
    retain_sweep_profile.png  : change and color-similarity vs retain start block

Notes:
- `change_pct` = mean |edited - source| / 255 * 100: proxy for how much the edit/pose changed.
- `color_sim` = cosine similarity of 8x8x8 RGB histograms vs source: cheap colour/identity proxy
  (NOT DINO): useful for a montage, but for real runs use tools/score_edits.py (gain, dino_id, bg_out).
- This experiment fixes retain scale >= 6 and varies the first retain block. It informs
  RETAIN_START_LAYER_FRAC (= block / n_blocks), not the retain start scale.
"""
import argparse
import json
import os
import os.path as osp
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------------------------------------------------
# image helpers
# ---------------------------------------------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _resize(arr: np.ndarray, size: int = 128) -> np.ndarray:
    pil = Image.fromarray(np.asarray(arr).astype(np.uint8))
    if pil.mode != 'RGB':
        pil = pil.convert('RGB')
    return np.asarray(pil.resize((size, size), Image.LANCZOS)).astype(np.float32)


def _find_tile_bbox(arr: np.ndarray) -> Tuple[int, int, int, int]:
    """Find the rectangular region of image tiles inside a white montage panel."""
    bright = arr.min(-1) > 235
    if not bool(bright.any()):
        return 0, 0, arr.shape[1], arr.shape[0]
    ys, xs = np.where(bright)
    px0, px1, py0, py1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    panel = arr[py0:py1, px0:px1]
    nonwhite = panel.min(-1) < 235
    rr = _runs(nonwhite.mean(1) > 0.5)
    if not rr:
        return 0, 0, arr.shape[1], arr.shape[0]
    y0, y1 = max(rr, key=lambda r: r[1] - r[0])
    cc = _runs(nonwhite[y0:y1].mean(0) > 0.5)
    if not cc:
        return 0, 0, arr.shape[1], arr.shape[0]
    x0, x1 = max(cc, key=lambda r: r[1] - r[0])
    return px0 + x0, py0 + y0, px0 + x1, py0 + y1


def montage_cells(path: str, rows: int, cols: int, bbox: Optional[Sequence[int]] = None,
                  tile: int = 128) -> List[List[np.ndarray]]:
    arr = np.asarray(Image.open(path).convert('RGB')).astype(np.uint8)
    if bbox is None:
        x0, y0, x1, y1 = _find_tile_bbox(arr.astype(np.float32))
    else:
        x0, y0, x1, y1 = [int(v) for v in bbox]
    cell_w, cell_h = (x1 - x0) / cols, (y1 - y0) / rows
    cells = []
    for r in range(rows):
        row = []
        for c in range(cols):
            xa = int(round(x0 + c * cell_w))
            xb = int(round(x0 + (c + 1) * cell_w))
            ya = int(round(y0 + r * cell_h))
            yb = int(round(y0 + (r + 1) * cell_h))
            row.append(_resize(arr[ya:yb, xa:xb], tile))
        cells.append(row)
    return cells


# ---------------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------------
def color_hist(arr: np.ndarray, bins: int = 8) -> np.ndarray:
    q = np.clip((arr / (256.0 / bins)).astype(int), 0, bins - 1)
    idx = (q[..., 0] * bins + q[..., 1]) * bins + q[..., 2]
    h = np.bincount(idx.ravel(), minlength=bins ** 3).astype(np.float64)
    return h / max(h.sum(), 1.0)


def color_similarity(a: np.ndarray, b: np.ndarray) -> float:
    ha, hb = color_hist(a), color_hist(b)
    return float(ha @ hb / max(np.linalg.norm(ha) * np.linalg.norm(hb), 1e-12))


def image_change_pct(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255.0 * 100.0)


def _record_metrics(edited: np.ndarray, source: np.ndarray) -> Dict[str, float]:
    return dict(change_pct=image_change_pct(edited, source),
                color_sim=color_similarity(edited, source))


# ---------------------------------------------------------------------------------------------------------------------
# run-directory mode
# ---------------------------------------------------------------------------------------------------------------------
def parse_block_start(label: str) -> Optional[int]:
    m = re.search(r'(?:blocks?[_-]?|L)(\d+)', label, flags=re.I)
    if m:
        return int(m.group(1))
    m = re.search(r'(\d+)', label)
    return int(m.group(1)) if m else None


def runs_mode(runs: List[str], labels: Optional[List[int]], variant: str) -> Dict[str, object]:
    starts = []
    for r, lab in zip(runs, labels or [None] * len(runs)):
        if lab is None:
            lab = parse_block_start(osp.basename(r.rstrip('/')))
        if lab is None:
            raise ValueError(f'cannot parse block start from {r}; pass --col_labels')
        starts.append(int(lab))
    per_run = {lab: [] for lab in starts}
    for run, lab in zip(runs, starts):
        path = osp.join(run.rstrip('/'), 'results.jsonl')
        if not osp.exists(path):
            print(f'[retain] skip {run}: no results.jsonl')
            continue
        seen = set()
        for line in open(path):
            rec = json.loads(line)
            if rec.get('variant', 'refine') != variant or rec.get('idx') in seen:
                continue
            seen.add(rec.get('idx'))
            d = osp.join(run.rstrip('/'), f"{rec['idx']:03d}_{osp.splitext(rec['img_name'])[0]}")
            src_p = osp.join(d, 'source.png')
            ed_p = osp.join(d, f'{variant}_edited.png')
            if not (osp.exists(src_p) and osp.exists(ed_p)):
                continue
            src = _resize(np.asarray(Image.open(src_p).convert('RGB')), 128)
            ed = _resize(np.asarray(Image.open(ed_p).convert('RGB')), 128)
            per_run[lab].append(_record_metrics(ed, src))
    rows = []
    for lab in starts:
        ms = per_run[lab]
        if not ms:
            rows.append(dict(block=lab, n=0, change_pct=float('nan'), color_sim=float('nan')))
            continue
        rows.append(dict(block=lab, n=len(ms),
                         change_pct=float(np.mean([m['change_pct'] for m in ms])),
                         color_sim=float(np.mean([m['color_sim'] for m in ms]))))
    return dict(mode='runs', labels=starts, rows=rows)


# ---------------------------------------------------------------------------------------------------------------------
# summary / plotting
# ---------------------------------------------------------------------------------------------------------------------
def summarize(data: Dict[str, object], n_blocks: int, target_norm: float) -> Dict[str, object]:
    rows = data['rows']
    valid = [r for r in rows if np.isfinite(r['change_pct'])]
    if not valid:
        raise RuntimeError('no valid metrics')
    ch = np.array([r['change_pct'] for r in valid], dtype=float)
    cs = np.array([r['color_sim'] for r in valid], dtype=float)
    lo, hi = float(ch.min()), float(ch.max())
    norm = (ch - lo) / max(hi - lo, 1e-9)

    def first_at(thr: float) -> Optional[int]:
        for i, v in enumerate(norm):
            if v >= thr:
                return int(valid[i]['block'])
        return None

    onset = first_at(0.25)
    knee = first_at(float(target_norm))
    saturation = first_at(0.80)
    # pick knee as recommended working start if available, else saturation/onset
    rec_block = knee if knee is not None else (saturation if saturation is not None else onset)
    rec_frac = None if rec_block is None else round(rec_block / float(n_blocks), 4)

    out_rows = []
    for r, nv in zip(valid, norm):
        out_rows.append(dict(r, change_norm=float(nv)))
    data = dict(data)
    data['rows'] = out_rows
    summary = dict(
        onset_block_25pct=onset,
        knee_block=knee,
        target_norm=float(target_norm),
        saturation_block_80pct=saturation,
        recommended_block=rec_block,
        recommended_retain_start_layer_frac=rec_frac,
        change_range_pct=[lo, hi],
        notes=(
            'change_pct is a pose/edit-change proxy; color_sim is a colour/identity proxy. '
            'Use tools/score_edits.py (gain, dino_id, bg_out) on the run dirs for CLIP/DINO metrics.'
        ),
    )
    data['summary'] = summary
    return data


def plot_profile(data: Dict[str, object], out_path: str, n_blocks: int) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [r for r in data['rows'] if np.isfinite(r['change_pct'])]
    blocks = [r['block'] for r in rows]
    ch = [r['change_pct'] for r in rows]
    cs = [r['color_sim'] for r in rows]
    summ = data['summary']
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    ax.plot(blocks, ch, color='#c2410c', marker='o', lw=2)
    ax.set_xlabel('retain start block (blocks L..31)')
    ax.set_ylabel('mean change vs source (%)')
    ax.set_title('How much the edit/pose changes', loc='left', fontsize=10)
    ax.grid(axis='y', color='#e5e7eb')
    for key, color in (('onset_block_25pct', '#64748b'), ('saturation_block_80pct', '#64748b')):
        b = summ.get(key)
        if b is not None:
            ax.axvline(b, color=color, ls='--', lw=1)
    if summ.get('recommended_block') is not None:
        ax.axvline(summ['recommended_block'], color='#0f766e', ls='-', lw=2)

    ax = axes[1]
    ax.plot(blocks, cs, color='#1d4ed8', marker='o', lw=2)
    ax.set_xlabel('retain start block (blocks L..31)')
    ax.set_ylabel('colour histogram cosine vs source')
    ax.set_title('Colour / identity proxy', loc='left', fontsize=10)
    ax.grid(axis='y', color='#e5e7eb')
    if summ.get('recommended_block') is not None:
        ax.axvline(summ['recommended_block'], color='#0f766e', ls='-', lw=2,
                   label=f"recommended start L{summ['recommended_block']}")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle('Retain block-start sweep interpretation (blocks L..31)', x=0.02, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor='white')
    plt.close(fig)


def write_summary(data: Dict[str, object], out_path: str, n_blocks: int) -> None:
    rows = data['rows']
    summ = data['summary']
    lines = [
        '# Retain block-start sweep interpretation', '',
        f'Input mode: `{data.get("mode", "montage")}` · n_blocks={n_blocks}', '',
        '| retain start block | n | change vs source (%) | normalised change | colour similarity |',
        '|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        lines.append(f"| L{r['block']} | {r.get('n', '-')} | {r['change_pct']:.2f} | "
                     f"{r.get('change_norm', float('nan')):.2f} | {r['color_sim']:.4f} |")
    lines += [
        '',
        '## Reading the experiment', '',
        '- `L0` (retain blocks 0–31): edit barely changes (close to source copy).',
        '- As the start block moves right (e.g. L4 -> L7 -> L10 -> L14 -> L20), pose/edit freedom '
        'increases and identity/colour similarity usually decreases.',
        '- Transition/onset block(25% change): **' + str(summ['onset_block_25pct']) + '**',
        f"- knee block (normalised change >= {summ.get('target_norm', 0.6):.2f}): **{summ['knee_block']}**",
        '- saturation block (80% change): **' + str(summ['saturation_block_80pct']) + '**',
        '- Recommended working start block: **' + str(summ['recommended_block']) + '** -> '
        f"`RETAIN_START_LAYER_FRAC={summ['recommended_retain_start_layer_frac']}` "
        f"(= block / {n_blocks}; code maps fraction to int(round(frac * depth))).",
        '',
        '## How to use it in this project', '',
        '- This experiment fixes retain scale >= 6 and varies only the **first retain block** '
        '(`RETAIN_START_LAYER_FRAC`): later start block -> more pose freedom, less identity.',
        '- Verify the chosen block with `tools/score_edits.py` on the actual run dirs and inspect '
        'identity/ghost artifacts; `color_sim` here is only a cheap proxy, not DINO.',
        '- To apply the recommendation on top of edit1: add '
        f"`RETAIN_START_LAYER_FRAC={summ['recommended_retain_start_layer_frac']}` to the run command.",
        '- Do not confuse this with the layer-probe experiment (`tools/interpret_layer_probe.py`), '
        'which selects which layers are reliable for mask attention / source KV injection.',
        '',
        f'_Note: {summ["notes"]}_',
    ]
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Interpret a retain block-start sweep.')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--image', help='montage image (source + retain-block columns x prompts)')
    src.add_argument('--runs', nargs='+', help='run directories, one per block start')
    ap.add_argument('--rows', type=int, default=5, help='montage rows (prompts)')
    ap.add_argument('--cols', type=int, default=7, help='montage cols (source + block columns)')
    ap.add_argument('--bbox', type=str, default='', help='optional tile bbox x0,y0,x1,y1')
    ap.add_argument('--col_labels', type=str, default='0,4,7,10,14,20',
                    help='comma list of retain start blocks for the non-source columns')
    ap.add_argument('--row_labels', type=str, default='', help='optional comma list of prompt names')
    ap.add_argument('--variant', type=str, default='refine')
    ap.add_argument('--n_blocks', type=int, default=32)
    ap.add_argument('--target_norm', type=float, default=0.6,
                    help='normalised change threshold used as recommended knee (default 0.6)')
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    labels = [int(x.strip()) for x in args.col_labels.split(',') if x.strip()]

    if args.image:
        if args.cols != len(labels) + 1:
            raise ValueError(f'cols={args.cols} but col_labels has {len(labels)} entries (+1 source)')
        bbox = [int(v) for v in args.bbox.split(',')] if args.bbox else None
        cells = montage_cells(args.image, args.rows, args.cols, bbox=bbox)
        row_names = [x.strip() for x in args.row_labels.split(',')] if args.row_labels else \
            [f'row{r + 1}' for r in range(args.rows)]
        per_prompt = {}
        for r in range(args.rows):
            src = cells[r][0]
            per_prompt[row_names[r]] = {}
            for ci, lab in enumerate(labels, 1):
                m = _record_metrics(cells[r][ci], src)
                per_prompt[row_names[r]][f'L{lab}'] = m
        rows = []
        for lab in labels:
            vals = [per_prompt[p][f'L{lab}'] for p in row_names]
            rows.append(dict(block=lab, n=len(vals),
                             change_pct=float(np.mean([v['change_pct'] for v in vals])),
                             color_sim=float(np.mean([v['color_sim'] for v in vals]))))
        data = dict(mode='montage', labels=labels, rows=rows, per_prompt=per_prompt)
    else:
        if labels and len(labels) != len(args.runs):
            raise ValueError('--col_labels length must match --runs length')
        data = runs_mode(args.runs, labels if labels else None, args.variant)

    data = summarize(data, args.n_blocks, args.target_norm)
    with open(osp.join(args.out_dir, 'retain_sweep_metrics.json'), 'w') as f:
        json.dump(data, f, indent=2)
    plot_profile(data, osp.join(args.out_dir, 'retain_sweep_profile.png'), args.n_blocks)
    write_summary(data, osp.join(args.out_dir, 'retain_sweep_summary.md'), args.n_blocks)
    print(open(osp.join(args.out_dir, 'retain_sweep_summary.md')).read())


if __name__ == '__main__':
    main()
