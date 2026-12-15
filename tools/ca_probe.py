"""
Cross-attention localisation probe for Infinity: does row E's cross-attention to the object words land on the object,
at which scale, in which blocks and heads? Answers whether cue C of the mask refinement can work, and picks the
(block, head) pairs it should use (refine_ca_select).

Per record:
    1. generate with the editor's own loop (same blocks, CFG, sampling), recording every block's cross-attention
       probabilities for scales 0..probe_max_scale through EditContext.ca_probe:
         --probe_mode gen    full mask = plain text-to-image generation of target_text (default; cleanest test)
         --probe_mode edit   the record's mask and your edit settings (localisation inside the edit itself)
    2. ground truth = CLIPSeg segmentation of object_prompt on the generated / edited image
    3. AUROC of each map against the ground truth on each scale's token grid (edit mode: inside the refine bound only)

Maps scored (per scale, block, head):
    sum_obj    softmax mass on all object_prompt tokens        (= the old cue C, mode 'sum')
    tok_obj    per-token map min-max normalised over positions, mean over object_prompt tokens  (mode 'token')
    tok_head   the same on the head noun of object_prompt only (mode 'token', tokens 'head')
plus the aggregated cues the editor uses today (mean over blocks [refine_layer_start, end), all heads) and the
prompt-contrast cue D.

Outputs (<out_dir>):
    <idx>_<stem>/probe.npz, probe_maps.png, gt.png         per record: AUROCs, aggregated maps, ground truth
    records.jsonl                                           one line per record
    summary.md                                              AUROC per scale for every cue, held-out selection check
    auroc_<map>.png, auroc_per_scale.png                    block x scale heatmaps, cue comparison per scale
    ca_select_<map>.json, ca_select.json                    top-k (block, head) pairs (ca_select.json = best map)

Run on the GPU server: scripts/ca_probe.sh   (aggregate again without the model: --aggregate_only 1)
"""
import glob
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
from PIL import Image

MAPS = ('sum_obj', 'tok_obj', 'tok_head')
MAP_TO_FLAGS = {'sum_obj': ('sum', 'object'), 'tok_obj': ('token', 'object'), 'tok_head': ('token', 'head')}


# ---------------------------------------------------------------------------------------------------------------------
# probe hook
# ---------------------------------------------------------------------------------------------------------------------
class CAProbe:
    """EditContext.ca_probe: stores per (map, scale) a [blocks, heads, L] tensor of row E's cross-attention maps."""

    def __init__(self, max_scale: int, n_blocks: int, obj_ids, head_ids):
        from infinity.models.cpam_editor import token_maps
        self.max_scale, self.n_blocks = max_scale, n_blocks
        self.obj_ids, self.head_ids = list(obj_ids), list(head_ids)
        self.token_maps = token_maps
        self.maps = {m: {} for m in MAPS}

    @torch.no_grad()
    def __call__(self, si: int, layer_idx: int, attn: torch.Tensor):      # attn [H, L, N]
        vals = dict(sum_obj=attn[..., self.obj_ids].sum(-1),
                    tok_obj=self.token_maps(attn, self.obj_ids),
                    tok_head=self.token_maps(attn, self.head_ids))
        for name, v in vals.items():
            store = self.maps[name].get(si)
            if store is None:
                store = self.maps[name][si] = torch.zeros(self.n_blocks, *v.shape, device=v.device)
            store[layer_idx] = v.float()


def auroc(scores: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """scores [..., P], y [P] bool -> AUROC [...] (rank form; nan if one class is missing)."""
    n1 = int(y.sum())
    n0 = y.numel() - n1
    if n1 == 0 or n0 == 0:
        return torch.full(scores.shape[:-1], float('nan'), device=scores.device)
    r = scores.float().argsort(-1).argsort(-1).float() + 1
    return (r[..., y].sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


# ---------------------------------------------------------------------------------------------------------------------
# ground truth
# ---------------------------------------------------------------------------------------------------------------------
class Segmenter:
    def __init__(self, name: str, device: str):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        self.proc = CLIPSegProcessor.from_pretrained(name)
        self.model = CLIPSegForImageSegmentation.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img: np.ndarray, text: str):
        """img HxWx3 uint8 -> (probability [H, W] float, binary mask [H, W] bool)."""
        from infinity.models.cpam_editor import _otsu
        pil = Image.fromarray(img)
        inp = self.proc(text=[text], images=[pil], padding=True, return_tensors='pt').to(self.device)
        logits = self.model(**inp).logits
        logits = logits.reshape(1, 1, *logits.shape[-2:])                     # [1, 1, 352, 352]
        p = F.interpolate(logits.float().sigmoid(), size=img.shape[:2], mode='bilinear', align_corners=False)[0, 0]
        pn = p / p.max().clamp_min(1e-6)
        thr = min(max(_otsu(pn), 0.2), 0.8)
        return p.cpu().numpy(), (pn > thr).cpu().numpy()


# ---------------------------------------------------------------------------------------------------------------------
# one record
# ---------------------------------------------------------------------------------------------------------------------
def probe_record(args, rec, idx, models, seg, out_dir):
    from run_infinity import encode_prompt, transform
    from run_cpam_edit import edit_config, save_png, hstack, vstack, heat, mask_overlay
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
    from infinity.models.cpam_editor import (cpam_edit, load_cpam_mask, transform_mask, dilate_mask,
                                             find_object_token_ids, head_word, MaskPyramid)
    text_tokenizer, text_encoder, vae, infinity = models
    depth = len(infinity.unregistered_blocks)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    stem = osp.splitext(rec['img_name'])[0]
    kind = rec.get('object', 'foreground')
    prompt, obj_prompt = rec['target_text'], rec.get('object_prompt') or rec['target_text']
    rec_dir = osp.join(out_dir, f'{idx:03d}_{stem}')
    os.makedirs(rec_dir, exist_ok=True)

    pil_img = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
    w0, h0 = pil_img.size
    h_div_w = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
    tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w][args.pn]['pixel']
    scale_schedule = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[h_div_w][args.pn]['scales']]
    vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule] if args.apply_spatial_patchify \
        else scale_schedule

    if args.probe_mode == 'gen':
        mask_t = torch.ones(tgt_h, tgt_w, device=device)
    else:
        mask_np = load_cpam_mask(osp.join(args.data_root, 'masks', f'{rec.get("alter_mask") or stem}.png'))
        mask_np = transform_mask(mask_np, tgt_h, tgt_w)
        mask_t = dilate_mask(torch.from_numpy(mask_np).to(device), args.mask_dilate)

    obj_ids = find_object_token_ids(text_tokenizer, prompt, rec.get('object_prompt'), mode='object')
    head_ids = find_object_token_ids(text_tokenizer, prompt, rec.get('object_prompt'), mode='head')
    tgt_tokens = text_tokenizer(prompt, add_special_tokens=True).input_ids
    words = dict(obj=text_tokenizer.convert_ids_to_tokens([tgt_tokens[i] for i in obj_ids]),
                 head=text_tokenizer.convert_ids_to_tokens([tgt_tokens[i] for i in head_ids]))

    cfg = edit_config(args, depth, refine=True, retain=bool(rec.get('retain_object')) and args.probe_mode == 'edit',
                      src_bias=[0.0])
    if args.probe_mode == 'gen':                       # plain generation: observe every scale, never change M
        cfg.refine_observe_start, cfg.refine_apply_start = 0, 99
        cfg.refine_end_scale = args.probe_max_scale + 1
        cfg.refine_prior, cfg.loose_region, cfg.prompt_mask = 0.0, 'none', False
    probe = CAProbe(args.probe_max_scale, depth, obj_ids, head_ids)

    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
        inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
        src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
        text_cond = encode_prompt(text_tokenizer, text_encoder, prompt)
        out = cpam_edit(infinity, vae, scale_schedule, src_bits, text_cond, mask_t, cfg, obj_token_ids=obj_ids,
                        ca_probe=probe)
    img = out['edited']
    save_png(osp.join(rec_dir, 'image.png'), img)

    prob, gt = seg(img, obj_prompt)
    gt_t = torch.from_numpy(gt).float().to(device)
    gt_area = float(gt.mean())
    valid = args.gt_min_area <= gt_area <= args.gt_max_area
    save_png(osp.join(rec_dir, 'gt.png'), hstack([img, mask_overlay(img, gt.astype(np.float32), color=(0, 200, 0))]))

    region = None
    if args.probe_mode == 'edit':                      # score inside the refinement bound (where refine decides)
        region = dilate_mask(mask_t.float(), 2 * cfg.refine_bound).clamp(0, 1)   # = the editor's bound

    ls, le = cfg.refine_layer_start, cfg.refine_layer_end
    D = dict(zip(out['refine']['scales'], out['refine']['D']))
    arrays, tiles = {}, []
    for si in range(min(args.probe_max_scale + 1, len(scale_schedule))):
        _, h, w = scale_schedule[si]
        g = MaskPyramid.frac(gt_t, h, w)
        y = (g > 0.5).flatten()
        keep = torch.ones_like(y) if region is None else (MaskPyramid.frac(region, h, w) > 0.5).flatten()
        yk = y[keep]
        arrays[f'gt_s{si}'] = g.cpu().numpy()
        row = [heat(g.cpu().numpy(), 120, f's{si} {h}x{w} GT')]
        for name in MAPS:
            S = probe.maps[name][si]                                       # [B, H, L]
            arrays[f'{name}_s{si}'] = auroc(S[..., keep], yk).cpu().numpy()  # [B, H]
            agg = S[ls:le].mean((0, 1))                                    # the editor's aggregation, all heads
            arrays[f'agg_{name}_s{si}'] = float(auroc(agg[keep][None], yk)[0])
            arrays[f'map_{name}_s{si}'] = agg.view(h, w).cpu().numpy()
            row.append(heat(agg.view(h, w).cpu().numpy(), 120, f'{name} {arrays[f"agg_{name}_s{si}"]:.2f}'))
        if si in D:
            d = torch.from_numpy(np.asarray(D[si])).to(device).flatten()
            arrays[f'D_s{si}'] = float(auroc(d[keep][None], yk)[0])
            row.append(heat(np.asarray(D[si]).reshape(h, w), 120, f'D {arrays[f"D_s{si}"]:.2f}'))
        if si >= 2:
            tiles.append(hstack(row))
    arrays['valid'] = np.array(valid)
    np.savez_compressed(osp.join(rec_dir, 'probe.npz'), **arrays)
    if tiles:
        save_png(osp.join(rec_dir, 'probe_maps.png'), vstack(tiles))

    line = dict(idx=idx, img_name=rec['img_name'], kind=kind, target_text=prompt, object_prompt=obj_prompt,
                head_word=head_word(obj_prompt), obj_tokens=words['obj'], head_tokens=words['head'],
                gt_area=gt_area, valid=valid, mode=args.probe_mode)
    with open(osp.join(out_dir, 'records.jsonl'), 'a') as f:
        f.write(json.dumps(line) + '\n')
    agg_txt = ' '.join(f'{m}={arrays.get(f"agg_{m}_s6", float("nan")):.2f}' for m in MAPS)
    print(f'  gt area {gt_area:.3f} valid={valid} | s6 AUROC {agg_txt} D={arrays.get("D_s6", float("nan")):.2f}')


# ---------------------------------------------------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------------------------------------------------
def _nanmean(x, axis=0):
    import warnings
    with warnings.catch_warnings():                       # all-nan slices (e.g. the 1x1 scale) stay nan quietly
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmean(x, axis=axis)


def aggregate(out_dir: str, sel_lo: int, sel_hi: int, top_pairs: int):
    files = sorted(glob.glob(osp.join(out_dir, '*', 'probe.npz')))
    data = [dict(np.load(f)) for f in files]
    data = [d for d in data if bool(d['valid'])]
    if not data:
        print('[probe] no valid records to aggregate')
        return
    scales = sorted({int(k.split('_s')[-1]) for k in data[0] if k.startswith('sum_obj_s')})
    n = len(data)
    halves = (data[0::2], data[1::2])                        # selection on one half, evaluation on the other

    def mean_pairs(ds, name, si):
        return _nanmean(np.stack([d[f'{name}_s{si}'] for d in ds]), 0)          # [B, H]

    def mean_scalar(ds, key):
        return float(_nanmean(np.array([d.get(key, np.nan) for d in ds], dtype=np.float64)))

    table = {s: {} for s in scales}
    heldout = {}
    selections = {}
    for name in MAPS:
        per_scale = {si: mean_pairs(data, name, si) for si in scales}
        sel_scales = [si for si in scales if sel_lo <= si < sel_hi]
        score = _nanmean(np.stack([per_scale[si] for si in sel_scales]), 0)     # [B, H]
        order = np.argsort(np.nan_to_num(score, nan=-1).flatten())[::-1][:top_pairs]
        H = score.shape[1]
        pairs = [[int(i // H), int(i % H)] for i in order]
        selections[name] = dict(pairs=pairs, scores=[float(score.flatten()[i]) for i in order],
                                map=name, refine_ca_mode=MAP_TO_FLAGS[name][0],
                                refine_ca_tokens=MAP_TO_FLAGS[name][1], sel_scales=sel_scales, n_records=n)
        with open(osp.join(out_dir, f'ca_select_{name}.json'), 'w') as f:
            json.dump(selections[name], f, indent=1)

        # held-out: pick top pairs on half A, report their mean AUROC on half B (and vice versa), per scale
        ho = {si: [] for si in scales}
        for a, b in ((0, 1), (1, 0)):
            if not halves[a] or not halves[b]:
                continue
            sa = _nanmean(np.stack([mean_pairs(halves[a], name, si) for si in sel_scales]), 0)
            oa = np.argsort(np.nan_to_num(sa, nan=-1).flatten())[::-1][:top_pairs]
            for si in scales:
                ho[si].append(float(_nanmean(mean_pairs(halves[b], name, si).flatten()[oa])))
        heldout[name] = {si: float(np.mean(v)) if v else float('nan') for si, v in ho.items()}

        for si in scales:
            pm = per_scale[si]
            best = np.nanargmax(np.nan_to_num(pm, nan=-1))
            table[si][f'agg_{name}'] = mean_scalar(data, f'agg_{name}_s{si}')
            table[si][f'best_{name}'] = (float(pm.flatten()[best]), int(best // pm.shape[1]), int(best % pm.shape[1]))
            table[si][f'heldout_{name}'] = heldout[name][si]
        _plot_heatmap(out_dir, name, per_scale, scales)
    for si in scales:
        table[si]['D'] = mean_scalar(data, f'D_s{si}')

    # best map for the selection = highest held-out AUROC over the selection scales
    def ho_score(name):
        return float(np.nanmean([heldout[name][si] for si in scales if sel_lo <= si < sel_hi]))
    best_map = max(MAPS, key=ho_score)
    with open(osp.join(out_dir, 'ca_select.json'), 'w') as f:
        json.dump(selections[best_map], f, indent=1)
    _plot_per_scale(out_dir, table, scales)
    _write_summary(out_dir, table, scales, n, best_map, selections[best_map], ho_score, sel_lo, sel_hi, top_pairs)
    print(open(osp.join(out_dir, 'summary.md')).read())


def _write_summary(out_dir, table, scales, n, best_map, sel, ho_score, sel_lo, sel_hi, top_pairs):
    L = [f'# Cross-attention localisation probe ({n} valid records)', '',
         'AUROC of each map against the CLIPSeg segmentation of object_prompt, on each scale\'s token grid '
         '(0.5 = chance, 1 = perfect). `agg_*` = the editor\'s aggregation (mean over the refine blocks, all heads); '
         '`best_*` = best single (block, head) for that scale (optimistic: chosen on the same data); '
         f'`heldout_*` = mean AUROC of the top-{top_pairs} pairs chosen on scales [{sel_lo}, {sel_hi}) of the other '
         'half of the records (honest; mean of the pairs\' AUROCs, not the AUROC of their averaged map).', '',
         '| scale | D | ' + ' | '.join(f'agg {m} | heldout {m} | best {m} (blk,head)' for m in MAPS) + ' |',
         '|---|---|' + '---|---|---|' * len(MAPS)]
    for si in scales:
        t = table[si]
        cells = [f'{si}', f'{t["D"]:.3f}']
        for m in MAPS:
            b = t[f'best_{m}']
            cells += [f'{t[f"agg_{m}"]:.3f}', f'{t[f"heldout_{m}"]:.3f}', f'{b[0]:.3f} ({b[1]},{b[2]})']
        L.append('| ' + ' | '.join(cells) + ' |')
    L += ['', '## Selection', '',
          f'Best map by held-out AUROC over scales [{sel_lo}, {sel_hi}): **{best_map}** '
          f'({", ".join(f"{m} {ho_score(m):.3f}" for m in MAPS)}).', '',
          'Use it in the editor:', '', '```bash',
          f'REFINE_CA_MODE={sel["refine_ca_mode"]} REFINE_CA_TOKENS={sel["refine_ca_tokens"]} '
          f'REFINE_CA_SELECT={osp.join(out_dir, "ca_select.json")} bash scripts/edit_cpam.sh', '```', '',
          f'Pairs (block, head): {sel["pairs"]}', '',
          'Reading it: if held-out AUROC stays near 0.5-0.6 at scales 4-7, cross-attention does not localise in '
          'Infinity and refinement should rely on D (REFINE_ALPHA=0). The first scale where it clears ~0.75 is '
          'where observing should start (REFINE_OBSERVE_START).']
    with open(osp.join(out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')


# ---- figures (reference palette: diverging blue <-> red around 0.5, categorical slots in fixed order)
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def _plot_heatmap(out_dir, name, per_scale, scales):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    except ImportError:
        return
    cmap = LinearSegmentedColormap.from_list('div', ['#ec4647', '#efefef', '#257de0'])
    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
    mean_h = np.stack([_nanmean(per_scale[si], 1) for si in scales], 1)        # [B, S] mean over heads
    with np.errstate(invalid='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            max_h = np.stack([np.nanmax(per_scale[si], 1) for si in scales], 1)  # [B, S] best head
    cmap.set_bad('#ffffff')                                                     # no AUROC (e.g. 1x1): blank
    fig, axes = plt.subplots(1, 2, figsize=(8, 7), sharey=True)
    for ax, M, title in ((axes[0], mean_h, 'mean over heads'), (axes[1], max_h, 'best head')):
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect='auto', origin='upper')
        ax.set_xticks(range(len(scales)), [str(s) for s in scales])
        ax.set_xlabel('scale')
        ax.set_title(title, color=INK, fontsize=10, loc='left')
        _style(ax)
    axes[0].set_ylabel('block')
    cb = fig.colorbar(im, ax=axes, shrink=0.6, label='AUROC (0.5 = chance)')
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.outline.set_visible(False)
    fig.suptitle(f'Cross-attention localisation, map "{name}"', color=INK, fontsize=11, x=0.02, ha='left')
    fig.savefig(osp.join(out_dir, f'auroc_{name}.png'), dpi=130, bbox_inches='tight', facecolor='#ffffff')
    plt.close(fig)


def _plot_per_scale(out_dir, table, scales):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    series = [('D (prompt contrast)', [table[s]['D'] for s in scales]),
              ('old C: sum_obj, all heads', [table[s]['agg_sum_obj'] for s in scales]),
              ('tok_obj, all heads', [table[s]['agg_tok_obj'] for s in scales]),
              ('tok_head, all heads', [table[s]['agg_tok_head'] for s in scales]),
              ('tok_head, top pairs (held-out)', [table[s]['heldout_tok_head'] for s in scales])]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhline(0.5, color=AXIS, lw=1, ls='--', zorder=0)
    ax.text(scales[0], 0.505, 'chance', color=INK2, fontsize=8, va='bottom')
    for (label, ys), color in zip(series, SERIES):
        ax.plot(scales, ys, color=color, lw=2, marker='o', ms=4, label=label)
    ax.set_xlim(scales[0] - 0.3, scales[-1] + 0.3)
    ax.set_ylim(0.3, 1.0)
    ax.set_xticks(scales)
    ax.set_xlabel('scale')
    ax.set_ylabel('AUROC vs segmentation')
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False, labelcolor=INK)
    _style(ax)
    ax.set_title('Which cue localises the object, per scale', color=INK, fontsize=11, loc='left')
    fig.savefig(osp.join(out_dir, 'auroc_per_scale.png'), dpi=130, bbox_inches='tight', facecolor='#ffffff')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def main():
    from run_cpam_edit import build_parser, finish_args
    parser = build_parser()
    parser.add_argument('--probe_mode', type=str, default='gen', choices=['gen', 'edit'])
    parser.add_argument('--probe_max_scale', type=int, default=8)
    parser.add_argument('--per_image', type=int, default=1, help='records per source image (0 = all)')
    parser.add_argument('--kinds', type=str, default='foreground,object', help='edit kinds to probe')
    parser.add_argument('--seg_model', type=str, default='CIDAS/clipseg-rd64-refined')
    parser.add_argument('--gt_min_area', type=float, default=0.005)
    parser.add_argument('--gt_max_area', type=float, default=0.9)
    parser.add_argument('--sel_lo', type=int, default=4, help='pairs are selected on scales [sel_lo, sel_hi)')
    parser.add_argument('--sel_hi', type=int, default=8)
    parser.add_argument('--top_pairs', type=int, default=16)
    parser.add_argument('--aggregate_only', type=int, default=0, choices=[0, 1])
    args = finish_args(parser.parse_args())
    os.makedirs(args.out_dir, exist_ok=True)

    if not args.aggregate_only:
        from run_infinity import load_tokenizer, load_visual_tokenizer, load_transformer
        with open(osp.join(args.data_root, args.data_file)) as f:
            records = json.load(f)
        end = len(records) if args.limit < 0 else min(len(records), args.start + args.limit)
        todo = list(enumerate(records))[args.start:end]
        kinds = {k.strip() for k in args.kinds.split(',') if k.strip()}
        todo = [(i, r) for i, r in todo if r.get('object', 'foreground') in kinds]
        if args.names:
            names = {x.strip() for x in args.names.split(',') if x.strip()}
            todo = [(i, r) for i, r in todo if osp.splitext(r['img_name'])[0] in names]
        if args.per_image > 0:
            count, kept = {}, []
            for i, r in todo:
                count[r['img_name']] = count.get(r['img_name'], 0) + 1
                if count[r['img_name']] <= args.per_image:
                    kept.append((i, r))
            todo = kept

        text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
        vae = load_visual_tokenizer(args)
        infinity = load_transformer(vae, args)
        seg = Segmenter(args.seg_model, 'cuda')
        models = (text_tokenizer, text_encoder, vae, infinity)
        with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
            json.dump(vars(args), f, indent=2, default=str)
        print(f'[probe] mode={args.probe_mode} records={len(todo)} max_scale={args.probe_max_scale}')
        for k, (idx, rec) in enumerate(todo):
            if osp.exists(osp.join(args.out_dir, f'{idx:03d}_{osp.splitext(rec["img_name"])[0]}', 'probe.npz')) \
                    and not args.overwrite:
                print(f'[{k + 1}/{len(todo)}] skip {rec["img_name"]} (done)')
                continue
            print(f'[{k + 1}/{len(todo)}] {rec["img_name"]} | {rec["target_text"]} | object: {rec.get("object_prompt")}')
            try:
                probe_record(args, rec, idx, models, seg, args.out_dir)
            except Exception:
                traceback.print_exc()
                print(f'  FAILED record {idx}')
            torch.cuda.empty_cache()

    aggregate(args.out_dir, args.sel_lo, args.sel_hi, args.top_pairs)


if __name__ == '__main__':
    main()
