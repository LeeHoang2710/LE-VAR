"""
Run masked editing with Infinity over the CPAM dataset (data.json): coarse-to-fine editing by default,
the original CPAM port with --route 1 --retain_mode hard --retain_start_scale 2 --retain_src_min_scale 0
--blend_bg 0 (scripts/edit_cpam.sh: METHOD=cpam).

Variants per record:
    fixed   mask M_0 only (no refinement)
    refine  mask refinement R on (skipped for background edits); 'expand' is accepted as an alias

Outputs (one folder per record, <out_dir>/<idx>_<stem>/):
    source.png  recon.png  mask_input.png                 source image, its VAE reconstruction, M_0
    <variant>_edited.png                                   edited image
    <variant>_mask_pred.png                                final mask M (binary, pixel grid)
    <variant>_grid.png                                     source | recon | M_0 overlay | M overlay | edited
    <variant>_maps.png                                     refine: per-scale C / D / E / R / M; all: blend masks m_i
    <variant>_maps.npz                                     the same maps as arrays
<out_dir>/results.jsonl                                    one line per (record, variant)

Design: docs/CPAM_VAR_EDITING.md
Example: scripts/edit_cpam.sh
"""
import os
import os.path as osp
import re
import sys
import json
import argparse
import traceback

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import numpy as np
import torch
from PIL import Image, ImageDraw

from run_infinity import (add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer,
                          encode_prompt, transform)
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import (EditConfig, cpam_edit, load_cpam_mask, transform_mask, dilate_mask,
                                         find_object_token_ids)


def _floats(s):
    return [float(x) for x in str(s).split(',') if x.strip() != '']


def record_category(record):
    """Coarse subject category for --sample_mix: dog, cat, or other."""
    text = f"{record.get('object_prompt', '')} {record.get('target_text', '')}".lower()
    if re.search(r'\bdogs?\b', text):
        return 'dog'
    if re.search(r'\bcats?\b', text):
        return 'cat'
    return 'other'


def parse_sample_mix(spec):
    """Parse 'dog:2,cat:2,other:1' into [('dog', 2), ('cat', 2), ('other', 1)]."""
    if not spec:
        return []
    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' not in part:
            raise ValueError(f'sample_mix entry needs category:count, got {part!r}')
        cat, count = part.split(':', 1)
        cat, count = cat.strip().lower(), int(count)
        if count < 0:
            raise ValueError(f'sample_mix count must be nonnegative: {part!r}')
        out.append((cat, count))
    return out


def parse_bands(spec, one_based=False):
    """Parse 'lo-hi,lo-hi' (inclusive) into [(lo, hi), ...]; empty -> None.
    If one_based=True, subtract 1 from both ends (for 1-based scale bands in CLI/env)."""
    if not spec or not str(spec).strip():
        return None
    out = []
    for part in str(spec).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            a, b = int(a.strip()), int(b.strip())
        else:
            a = b = int(part)
        if one_based:
            a, b = a - 1, b - 1
        if a > b:
            raise ValueError(f'invalid band {part!r}: start > end')
        out.append((a, b))
    return out or None


def select_records(records, *, names='', retain_filter='', object_filter='', sample_mix='',
                   per_image=0, start=0, limit=-1):
    """Select (index, record) pairs independently of data.json row order.

    Filters are applied first (image stems, retain_object, object type), then start/limit count the
    remaining records. Empty filters mean "any". With sample_mix (e.g. 'dog:2,cat:2,other:1'),
    records are grouped by record_category and each group prefers distinct source-image stems before
    repeating an image. Returns a list in sample_mix order (or data.json order without it).
    """
    selected = list(enumerate(records))
    if names:
        wanted = {x.strip() for x in names.split(',') if x.strip()}
        selected = [(i, r) for i, r in selected if osp.splitext(r['img_name'])[0] in wanted]
    if retain_filter:
        if retain_filter not in ('true', 'false'):
            raise ValueError(f'unknown retain_filter: {retain_filter}')
        want_retain = retain_filter == 'true'
        selected = [(i, r) for i, r in selected if bool(r.get('retain_object')) == want_retain]
    if object_filter:
        selected = [(i, r) for i, r in selected if r.get('object', 'foreground') == object_filter]
    if per_image and per_image > 0:
        count, kept = {}, []
        for i, r in selected:
            stem = osp.splitext(r['img_name'])[0]
            count[stem] = count.get(stem, 0) + 1
            if count[stem] <= per_image:
                kept.append((i, r))
        selected = kept
    if sample_mix:
        pool = selected
        picked = []
        used_indices = set()
        used_stems = set()
        for category, count in parse_sample_mix(sample_mix):
            candidates = [(i, r) for i, r in pool if record_category(r) == category]
            remaining = count
            # First pass: distinct source-image stems (e.g. dog2_standing + dog_01).
            for i, r in candidates:
                if remaining <= 0:
                    break
                stem = osp.splitext(r['img_name'])[0]
                if i not in used_indices and stem not in used_stems:
                    picked.append((i, r))
                    used_indices.add(i)
                    used_stems.add(stem)
                    remaining -= 1
            # Fallback: additional prompts from already used images, in data.json order.
            for i, r in candidates:
                if remaining <= 0:
                    break
                if i not in used_indices:
                    picked.append((i, r))
                    used_indices.add(i)
                    remaining -= 1
            if remaining > 0:
                raise ValueError(f'sample_mix: not enough {category!r} records (missing {remaining})')
        selected = picked
    if start:
        selected = selected[start:]
    if limit >= 0:
        selected = selected[:limit]
    return selected

def first_pass_correspondence(pass1_dir, variant, src_np, mask_t, size=448):
    """DINOv2 match of the first pass's object patches (its T) to the source object patches (M_0).
    Returns (corr dict for cpam_edit on mask_t's device, stats dict)."""
    import torch.nn.functional as F
    from infinity.models.corr_utils import compute_correspondence, extract_dino_features
    ed_path, t_path = osp.join(pass1_dir, f'{variant}_edited.png'), osp.join(pass1_dir, f'{variant}_mask_obj.png')
    if not (osp.exists(ed_path) and osp.exists(t_path)):
        raise FileNotFoundError(f'corr_from: missing {ed_path} or {t_path}')
    H, W = src_np.shape[:2]
    ed = Image.open(ed_path).convert('RGB').resize((W, H), Image.BICUBIC)
    t_np = np.array(Image.open(t_path).convert('L').resize((W, H), Image.NEAREST)) > 127
    with torch.autocast('cuda', enabled=False):
        f_src = extract_dino_features(Image.fromarray(src_np), size=size, device=mask_t.device)
        f_tgt = extract_dino_features(ed, size=size, device=mask_t.device)
        gh, gw = f_src.shape[:2]
        area = lambda m: F.interpolate(m.float()[None, None], size=(gh, gw), mode='area')[0, 0]
        m0 = area(mask_t.to(f_src.device)) > 0.5
        valid = area(torch.from_numpy(t_np).to(f_src.device)) > 0.5
        c = compute_correspondence(f_tgt, f_src, m0, topk=1)
    corr = dict(coords=c['coords'][:, 0].reshape(gh, gw, 2), sims=c['sims'][:, 0].reshape(gh, gw), valid=valid)
    s = corr['sims'][valid]
    stats = dict(grid=[gh, gw], n_valid=int(valid.sum()), n_src=int(m0.sum()),
                 sim_mean=float(s.mean()) if s.numel() else float('nan'),
                 sim_min=float(s.min()) if s.numel() else float('nan'))
    return corr, stats


def build_parser():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    # dataset
    parser.add_argument('--data_root', type=str, default='data/CPAM/datasets/final_dataset_IMBA')
    parser.add_argument('--data_file', type=str, default='data.json')
    parser.add_argument('--out_dir', type=str, default='outputs/cpam_edit')
    parser.add_argument('--start', type=int, default=0, help='first selected record after filters')
    parser.add_argument('--limit', type=int, default=-1, help='number of selected records (-1 = all)')
    parser.add_argument('--per_image', type=int, default=0,
                        help='keep at most N records per source-image stem (0 = all); useful for 5-object experiments')
    parser.add_argument('--names', type=str, default='', help='comma list of img_name stems to run (empty = all)')
    parser.add_argument('--indices', type=str, default='',
                        help='comma list of data.json row indices to run, in this order; overrides every other '
                             'selection option (names, filters, sample_mix, start, limit)')
    parser.add_argument('--retain_filter', type=str, default='', choices=['', 'true', 'false'],
                        help='select records by retain_object (empty = any)')
    parser.add_argument('--object_filter', type=str, default='', choices=['', 'foreground', 'background', 'object'],
                        help='select records by object type (empty = any)')
    parser.add_argument('--sample_mix', type=str, default='',
                        help="category mix after filters, e.g. 'dog:2,cat:2,other:1' (empty = disabled)")
    parser.add_argument('--variants', type=str, default='fixed,refine', help='comma list of fixed / refine')
    parser.add_argument('--trajectory', type=int, default=1, choices=[0, 1],
                        help='render <variant>_trajectory.png (source vs edited, scales 1-13 + given mask) per record')
    parser.add_argument('--overwrite', type=int, default=0, choices=[0, 1])
    # sampling
    parser.add_argument('--top_k', type=int, default=900)
    parser.add_argument('--top_p', type=float, default=0.97)
    # mask
    parser.add_argument('--mask_dilate', type=float, default=0.1, help='CPAM mask_scale: kernel = mask_dilate * sqrt(area)')
    # P: prompt
    parser.add_argument('--route', type=int, default=0, choices=[0, 1],
                        help='0: target prompt on every token; 1 (CPAM): per-token prompt + background -> source attention')
    # B: blend
    parser.add_argument('--blend_bg', type=int, default=1, choices=[0, 1])
    parser.add_argument('--keep_scales', type=int, default=0, help='copy the source residual for the first n scales')
    parser.add_argument('--blend_start_scale', type=int, default=0,
                        help='scales below this are generated without the blend; the running sum is rebuilt there')
    # L: soft source bias
    parser.add_argument('--src_bias', type=str, default='0',
                        help='comma list, one logit bias per scale from scale 0 (e.g. 1,0.5,0.25); 0 = off')
    parser.add_argument('--src_bias_retain_only', type=int, default=1, choices=[0, 1],
                        help='apply src_bias only to retain_object records')
    # R: refinement
    parser.add_argument('--refine_start_scale', type=int, default=4)
    parser.add_argument('--refine_end_scale', type=int, default=8, help='mask frozen from this scale on')
    parser.add_argument('--refine_layer_start_frac', type=float, default=0.25, help='CA cue blocks: [start, end) / depth')
    parser.add_argument('--refine_layer_end_frac', type=float, default=0.75)
    parser.add_argument('--refine_alpha', type=float, default=0.5, help='weight of the CA cue vs the prompt-contrast cue')
    parser.add_argument('--refine_beta', type=str, default='0.3,0.4,0.5,0.6', help='accumulation weights over the window')
    parser.add_argument('--refine_quantile', type=float, default=0.99)
    parser.add_argument('--refine_thresh', type=float, default=-1.0, help='< 0: Otsu inside the bound')
    parser.add_argument('--refine_bound', type=float, default=0.3, help='growth bound: dilate M_0 by bound * sqrt(area)')
    parser.add_argument('--refine_observe_start', type=int, default=-1,
                        help='first scale whose maps enter R (-1 = refine_start_scale)')
    parser.add_argument('--refine_apply_start', type=int, default=-1,
                        help='first scale whose maps update M (-1 = refine_start_scale)')
    parser.add_argument('--refine_prior', type=float, default=0.0,
                        help='> 0: R starts from blur(M_0), blur radius = refine_prior * sqrt(area(M_0)); 0 = no prior')
    parser.add_argument('--refine_ca_mode', type=str, default='sum', choices=['sum', 'token'],
                        help="cue C: 'sum' (old: softmax mass on object tokens) or 'token' (per-token spatial maps)")
    parser.add_argument('--refine_ca_tokens', type=str, default='object', choices=['object', 'head', 'content'],
                        help="text tokens of cue C: all object_prompt tokens or only its head noun")
    parser.add_argument('--refine_ca_select', type=str, default='',
                        help='JSON from tools/ca_probe.py with {"pairs": [[block, head], ...]} (empty = block range)')
    parser.add_argument('--loose_region', type=str, default='none', choices=['none', 'bound', 'bbox'],
                        help='refine: blend with a loose region up to refine_apply_start, then rebuild with M')
    parser.add_argument('--loose_free_last_keep', type=int, default=0, choices=[0, 1],
                        help='free the last kept coarse scale (s2 4x4) INSIDE the loose canvas; source outside')
    parser.add_argument('--scale3_keep_source', type=int, default=0, choices=[0, 1],
                        help='scale 3 (4x4): keep source bits by default and allow only minor strong flips')
    parser.add_argument('--scale3_change_budget', type=float, default=0.25,
                        help='scale 3 source-dominant mode: max fraction of gate tokens allowed to change')
    parser.add_argument('--scale3_flip_max_prob', type=float, default=0.25,
                        help='scale 3 source-dominant mode: flip source bit only if target p <= this')
    # C: correspondence-aligned source bias (two-pass)
    parser.add_argument('--match_lambda', type=float, default=0.0,
                        help='in-pass content-matched source blend: bias on the matched source bit (0 = off)')
    parser.add_argument('--match_scales', type=str, default='4-6', help='1-based scale bands of the matched blend')
    parser.add_argument('--match_layer', type=int, default=15, help='block whose hidden state is matched (0-based)')
    parser.add_argument('--match_sim_lo', type=float, default=0.5, help='match cosine with weight 0')
    parser.add_argument('--match_sim_hi', type=float, default=0.8, help='match cosine with weight 1')
    parser.add_argument('--corr_from', type=str, default='',
                        help='first-pass run dir (same records); its refine_edited.png / refine_mask_obj.png give the '
                             'new pose, matched to the source with DINOv2. Empty = off')
    parser.add_argument('--corr_lambda', type=float, default=0.0, help='logit bias on the matched source bit')
    parser.add_argument('--corr_scales', type=str, default='3-6', help='1-based scale bands of the bias')
    parser.add_argument('--corr_lambda_s3', type=float, default=-1.0,
                        help='lambda at the free scale 3 step only (< 0 = corr_lambda); ~50 = copy the matched bits')
    parser.add_argument('--corr_s3_gate', type=str, default='none', choices=['none', 'bit', 'token'],
                        help='scale 3: scale the bias by clamp((p_target(matched bit) - lo) / (hi - lo)) per bit/token')
    parser.add_argument('--corr_s3_gate_lo', type=float, default=0.2)
    parser.add_argument('--corr_s3_gate_hi', type=float, default=0.4)
    parser.add_argument('--corr_sim_lo', type=float, default=0.55, help='match sim with weight 0')
    parser.add_argument('--corr_sim_hi', type=float, default=0.75, help='match sim with weight 1')
    parser.add_argument('--corr_dino_size', type=int, default=448, help='DINOv2 input side (448 -> 32x32 patches)')
    # AREdit-style adaptive mask (edit1 experiment)
    parser.add_argument('--aredit_mask', type=int, default=0, choices=[0, 1],
                        help='ARedit cue: p_src(source_bit)-p_tgt(source_bit) > tau drives the mask in the AREdit window')
    parser.add_argument('--aredit_start_scale', type=int, default=3,
                        help='first zero-based AREdit scale (3 = 6x6, one-based scale 4)')
    parser.add_argument('--aredit_end_scale', type=int, default=5,
                        help='last zero-based AREdit scale, inclusive (5 = 12x12, one-based scale 6)')
    parser.add_argument('--aredit_bit_thresh', type=float, default=0.2,
                        help='tau on p_src(source_bit) - p_tgt(source_bit)')
    parser.add_argument('--aredit_init_coverage', type=float, default=0.0,
                        help='deprecated: coverage floor removed (must stay 0 in edit1)')
    parser.add_argument('--aredit_reassembly', type=int, default=1, choices=[0, 1],
                        help='ARedit bit reassembly gated to target mask T: keep source bit when drop <= tau')
    parser.add_argument('--aredit_rule', type=str, default='src', choices=['src', 'uncond', 'cfg'],
                        help="drop compared: 'src' p_S-p_E (raw), 'uncond' p_U-p_E (same edited prefix), "
                             "'cfg' p_S-p_cfg (sampled distribution)")
    # S: retain
    parser.add_argument('--retain_mode', type=str, default='soft', choices=['soft', 'hard'])
    parser.add_argument('--retain_start_scale', type=int, default=8)
    parser.add_argument('--retain_start_layer_frac', type=float, default=0.45, help='first retain block / depth')
    parser.add_argument('--retain_layer_bands', type=str, default='',
                        help='optional inclusive layer/block bands 0..31 overriding start layer, e.g. 3-13,23-26')
    parser.add_argument('--retain_scale_bands', type=str, default='',
                        help='optional inclusive 1-based scale bands overriding start scale, e.g. 6-8,11-13')
    parser.add_argument('--retain_src_min_scale', type=int, default=8)
    parser.add_argument('--refine_obj_scale', type=int, default=-1,
                        help='refine: target (new-object) map only from refined scales >= this (-1 = every one)')
    parser.add_argument('--retain_src_logit', type=float, default=0.0,
                        help='soft retain: logit bonus on the source keys (1.39 = each source key weighted x4)')
    parser.add_argument('--retain_src_rope', type=int, default=1, choices=[0, 1],
                        help='soft retain: 0 = query-to-source-key logits without RoPE (content matching)')
    parser.add_argument('--retain_src_pos', type=str, default='same', choices=['same', 'bbox'],
                        help="soft retain: 'bbox' rotates source keys at positions mapped bbox(M_0) -> bbox(T)")
    parser.add_argument('--retain_src_exclude', type=float, default=0.0,
                        help='soft retain: hide source keys within this distance (fraction of image side) of the query')
    parser.add_argument('--retain_rows', type=str, default='eu', choices=['eu', 'e'],
                        help="rows that retain: 'eu' (E and U) or 'e' (E only: CFG amplifies identity)")
    parser.add_argument('--retain_bg_kv', type=int, default=0, choices=[0, 1],
                        help='while retain is active, queries outside M attend to the source background K/V')
    parser.add_argument('--prompt_mask', type=int, default=0, choices=[0, 1],
                        help='per-token prompt for row E: target on the new object, null elsewhere (soft)')
    parser.add_argument('--prompt_mask_start', type=int, default=0,
                        help='prompt_mask acts from this scale; before it the target prompt is on every token')
    parser.add_argument('--vacate_bg_kv', type=int, default=0, choices=[0, 1],
                        help='tokens in M but outside the new object attend to the source background K/V')
    parser.add_argument('--vacate_mode', type=str, default='soft', choices=['soft', 'hard'])
    parser.add_argument('--vacate_thresh', type=float, default=0.5)
    parser.add_argument('--q_fg_thresh', type=float, default=0.0)
    parser.add_argument('--k_obj_thresh', type=float, default=0.5)
    parser.add_argument('--k_bg_thresh', type=float, default=0.0)
    return parser


def finish_args(args):
    args.cfg = _floats(args.cfg)
    args.src_bias = _floats(args.src_bias)
    args.refine_beta = _floats(args.refine_beta)
    args.retain_layer_bands_t = parse_bands(args.retain_layer_bands, one_based=False)
    args.retain_scale_bands_t = parse_bands(args.retain_scale_bands, one_based=True)
    args.corr_scales_t = parse_bands(args.corr_scales, one_based=True) or [(2, 5)]
    args.match_scales_t = parse_bands(args.match_scales, one_based=True) or [(3, 5)]
    args.refine_ca_pairs = None
    if args.refine_ca_select:
        with open(args.refine_ca_select) as f:
            args.refine_ca_pairs = [tuple(int(v) for v in p) for p in json.load(f)['pairs']]
    return args


def parse_args():
    return finish_args(build_parser().parse_args())


def edit_config(args, depth: int, refine: bool, retain: bool, src_bias) -> EditConfig:
    """EditConfig from the command line (blocks given as fractions of depth are resolved here)."""
    return EditConfig(
        cfg=args.cfg, tau=args.tau, top_k=args.top_k, top_p=args.top_p, seed=args.seed,
        route=bool(args.route),
        blend_bg=bool(args.blend_bg), keep_scales=args.keep_scales,
        blend_start_scale=args.blend_start_scale,
        src_bias=src_bias,
        refine=refine, refine_start_scale=args.refine_start_scale,
        refine_end_scale=args.refine_end_scale,
        refine_layer_start=int(round(args.refine_layer_start_frac * depth)),
        refine_layer_end=int(round(args.refine_layer_end_frac * depth)),
        refine_alpha=args.refine_alpha, refine_beta=args.refine_beta,
        refine_quantile=args.refine_quantile, refine_thresh=args.refine_thresh,
        refine_bound=args.refine_bound,
        refine_observe_start=args.refine_observe_start, refine_apply_start=args.refine_apply_start,
        refine_prior=args.refine_prior, refine_obj_scale=args.refine_obj_scale, refine_ca_mode=args.refine_ca_mode,
        refine_ca_select=args.refine_ca_pairs, loose_region=args.loose_region,
        loose_free_last_keep=bool(args.loose_free_last_keep),
        scale3_keep_source=bool(args.scale3_keep_source),
        scale3_change_budget=args.scale3_change_budget,
        scale3_flip_max_prob=args.scale3_flip_max_prob,
        match_lambda=args.match_lambda, match_scales=args.match_scales_t, match_layer=args.match_layer,
        match_sim_lo=args.match_sim_lo, match_sim_hi=args.match_sim_hi,
        corr_lambda=args.corr_lambda if args.corr_from else 0.0, corr_scales=args.corr_scales_t,
        corr_lambda_s3=args.corr_lambda_s3 if args.corr_from else -1.0,
        corr_sim_lo=args.corr_sim_lo, corr_sim_hi=args.corr_sim_hi, corr_s3_gate=args.corr_s3_gate,
        corr_s3_gate_lo=args.corr_s3_gate_lo, corr_s3_gate_hi=args.corr_s3_gate_hi,
        aredit_mask=bool(args.aredit_mask) and refine,
        aredit_start_scale=args.aredit_start_scale,
        aredit_end_scale=args.aredit_end_scale,
        aredit_bit_thresh=args.aredit_bit_thresh,
        aredit_init_coverage=args.aredit_init_coverage,
        aredit_reassembly=bool(args.aredit_reassembly),
        aredit_rule=args.aredit_rule,
        retain_object=retain, retain_mode=args.retain_mode, retain_start_scale=args.retain_start_scale,
        retain_start_layer=int(round(args.retain_start_layer_frac * depth)),
        retain_layer_bands=args.retain_layer_bands_t,
        retain_scale_bands=args.retain_scale_bands_t,
        retain_src_min_scale=args.retain_src_min_scale, retain_src_logit=args.retain_src_logit,
        retain_src_rope=bool(args.retain_src_rope),
        retain_src_pos=args.retain_src_pos, retain_src_exclude=args.retain_src_exclude,
        retain_rows=args.retain_rows,
        retain_bg_kv=bool(args.retain_bg_kv),
        prompt_mask=bool(args.prompt_mask), prompt_mask_start=args.prompt_mask_start,
        vacate_bg_kv=bool(args.vacate_bg_kv),
        vacate_thresh=args.vacate_thresh, vacate_mode=args.vacate_mode,
        q_fg_thresh=args.q_fg_thresh, k_obj_thresh=args.k_obj_thresh, k_bg_thresh=args.k_bg_thresh,
    )


# ---------------------------------------------------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------------------------------------------------
def save_png(path, arr):
    Image.fromarray(arr).save(path)


def mask_png(mask: np.ndarray) -> np.ndarray:
    return ((mask > 0.5).astype(np.uint8) * 255)


def mask_overlay(src: np.ndarray, mask: np.ndarray, color=(255, 0, 0)) -> np.ndarray:
    m = np.array(Image.fromarray(mask_png(mask)).resize((src.shape[1], src.shape[0]), Image.NEAREST)) > 127
    out = src.astype(np.float32).copy()
    out[m] = 0.5 * out[m] + 0.5 * np.array(color, dtype=np.float32)
    return out.clip(0, 255).astype(np.uint8)


def hstack(images, pad=4):
    h = max(im.shape[0] for im in images)
    w = sum(im.shape[1] for im in images) + pad * (len(images) - 1)
    grid = np.full((h, w, 3), 255, dtype=np.uint8)
    x = 0
    for im in images:
        grid[:im.shape[0], x:x + im.shape[1]] = im
        x += im.shape[1] + pad
    return grid


def vstack(images, pad=4):
    w = max(im.shape[1] for im in images)
    h = sum(im.shape[0] for im in images) + pad * (len(images) - 1)
    grid = np.full((h, w, 3), 255, dtype=np.uint8)
    y = 0
    for im in images:
        grid[y:y + im.shape[0], :im.shape[1]] = im
        y += im.shape[0] + pad
    return grid


def heat(a: np.ndarray, size: int, label: str) -> np.ndarray:
    """[h, w] float -> labelled size x size RGB tile (values scaled to [0, 1] by max)."""
    a = np.asarray(a, dtype=np.float32)
    a = a / max(float(a.max()), 1e-8)
    g = (a.clip(0, 1) * 255).astype(np.uint8)
    rgb = np.stack([g, (0.6 * g).astype(np.uint8), 255 - g], -1)        # blue (low) -> orange (high)
    im = Image.fromarray(rgb).resize((size, size), Image.NEAREST)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 7 * len(label) + 4, 12], fill=(0, 0, 0))
    d.text((2, 0), label, fill=(255, 255, 255))
    return np.array(im)


def save_maps(prefix, out, scale_schedule, size=160):
    rows = []
    ref = out['refine']
    for j, si in enumerate(ref['scales']):
        _, h, w = scale_schedule[si]
        tag = f's{si} {h}x{w}'
        rows.append(hstack([heat(ref['C'][j], size, f'{tag} C (CA)'), heat(ref['D'][j], size, 'D (contrast)'),
                            heat(ref['E'][j], size, 'E'), heat(ref['R'][j], size, f'R thr={ref["thresh"][j]:.2f}'),
                            heat(ref['M'][j], size, 'M after')]))
    if out['blend']:
        k0 = len(scale_schedule) - len(out['blend'])
        tiles = [heat(m, size // 2 + 16, f'm{k0 + i}') for i, m in enumerate(out['blend'])]
        per_row = 7
        for i in range(0, len(tiles), per_row):
            rows.append(hstack(tiles[i:i + per_row]))
    if rows:
        save_png(prefix + '_maps.png', vstack(rows))
    arrays = {f'blend_{i}': m for i, m in enumerate(out['blend'])}
    for key in ('C', 'D', 'E', 'R', 'M'):
        for j, si in enumerate(ref['scales']):
            arrays[f'{key}_s{si}'] = ref[key][j]
    arrays['mask_pred'] = out['mask'].astype(np.float32)
    arrays['mask_input'] = out['mask0'].astype(np.float32)
    np.savez_compressed(prefix + '_maps.npz', **arrays)


def save_trajectory(prefix, source_path, edited_path, mask_arr, idx, variant, prompt,
                    vae, tgt_h, tgt_w, vae_scale_schedule, device, tile=150):
    """Render source vs edited scale trajectories (re-encoded with Infinity VAE) for one record."""
    from render_trajectory import encode_image, partial_images, compose_trajectory_sheet
    src_bits = encode_image(vae, source_path, tgt_h, tgt_w, vae_scale_schedule, device)
    tgt_bits = encode_image(vae, edited_path, tgt_h, tgt_w, vae_scale_schedule, device)
    source_scales = partial_images(vae, src_bits, vae_scale_schedule)
    target_scales = partial_images(vae, tgt_bits, vae_scale_schedule)
    title = f'IMBA{idx:03d} | {variant} result re-encoded with Infinity VAE'
    sheet = compose_trajectory_sheet(source_scales, target_scales, mask_arr, title, prompt, tile=tile)
    out_path = prefix + '_trajectory.png'
    sheet.save(out_path)
    print(f'  saved {out_path} ({sheet.width}x{sheet.height})', flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def main():
    args = parse_args()
    device = 'cuda'
    os.makedirs(args.out_dir, exist_ok=True)

    with open(osp.join(args.data_root, args.data_file)) as f:
        records = json.load(f)
    # Select records first, then apply start/limit: --limit counts matching records, not rows of data.json.
    if args.indices.strip():
        todo = [(int(i), records[int(i)]) for i in args.indices.split(',') if i.strip()]
    else:
        todo = select_records(records, names=args.names, retain_filter=args.retain_filter,
                              object_filter=args.object_filter, sample_mix=args.sample_mix,
                              per_image=args.per_image, start=args.start, limit=args.limit)
    variants = [('refine' if v.strip() == 'expand' else v.strip()) for v in args.variants.split(',') if v.strip()]
    assert all(v in ('fixed', 'refine') for v in variants), variants

    text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    infinity = load_transformer(vae, args)
    depth = len(infinity.unregistered_blocks)
    retain_start_layer = int(round(args.retain_start_layer_frac * depth))
    refine_layers = (int(round(args.refine_layer_start_frac * depth)), int(round(args.refine_layer_end_frac * depth)))
    print(f'[edit] depth={depth} retain_start_layer={retain_start_layer} refine_layers={refine_layers} '
          f'variants={variants} records={len(todo)} '
          f'(retain_filter={args.retain_filter or "any"}, object_filter={args.object_filter or "any"}, '
          f'sample_mix={args.sample_mix or "none"})')
    print(f'[edit] selected indices: {[i for i, _ in todo]}', flush=True)
    with open(osp.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    log_path = osp.join(args.out_dir, 'results.jsonl')
    for todo_pos, (idx, rec) in enumerate(todo, 1):
        stem = osp.splitext(rec['img_name'])[0]
        mask_stem = rec.get('alter_mask') or stem
        kind = rec.get('object', 'foreground')
        retain = bool(rec.get('retain_object'))
        prompt = rec['target_text']
        rec_dir = osp.join(args.out_dir, f'{idx:03d}_{stem}')
        os.makedirs(rec_dir, exist_ok=True)
        print(f'[{todo_pos}/{len(todo)}] index={idx} {rec["img_name"]} | {kind} | retain={retain} | mask={mask_stem} | {prompt}')

        try:
            # ---- resolution: nearest Infinity aspect template
            pil_img = Image.open(osp.join(args.data_root, 'images', rec['img_name'])).convert('RGB')
            w0, h0 = pil_img.size
            h_div_w_template = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - h0 / w0))]
            tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w_template][args.pn]['pixel']
            scale_schedule = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[h_div_w_template][args.pn]['scales']]
            if args.apply_spatial_patchify:
                vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
            else:
                vae_scale_schedule = scale_schedule

            # ---- mask M_0 (same crop as the image; CPAM's inversion for background edits and dilation)
            mask_np = load_cpam_mask(osp.join(args.data_root, 'masks', f'{mask_stem}.png'))
            if kind == 'background':
                mask_np = ~mask_np
            mask_np = transform_mask(mask_np, tgt_h, tgt_w)
            mask_t = torch.from_numpy(mask_np).to(device)
            mask_t = dilate_mask(mask_t, 0.001 if kind == 'background' else args.mask_dilate)

            obj_ids = find_object_token_ids(text_tokenizer, prompt, rec.get('object_prompt'), mode=args.refine_ca_tokens)
            src_bias = args.src_bias if (retain or not args.src_bias_retain_only) else [0.0]

            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                inp = transform(pil_img, tgt_h, tgt_w).unsqueeze(0).to(device)
                src_bits = vae.encode(inp, scale_schedule=vae_scale_schedule)[3]
                src_np = ((inp[0] + 1) / 2).permute(1, 2, 0).mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
                if not osp.exists(osp.join(rec_dir, 'source.png')):
                    save_png(osp.join(rec_dir, 'source.png'), src_np)
                    save_png(osp.join(rec_dir, 'mask_input.png'), mask_png(mask_t.float().cpu().numpy()))

                text_cond = encode_prompt(text_tokenizer, text_encoder, prompt)

                for variant in variants:
                    refine = variant == 'refine'
                    if refine and kind == 'background':
                        print('  skip refine (background edit)')
                        continue
                    prefix = osp.join(rec_dir, variant)
                    if osp.exists(prefix + '_edited.png') and not args.overwrite:
                        if (args.trajectory and not osp.exists(prefix + '_trajectory.png')
                                and osp.exists(osp.join(rec_dir, 'source.png'))):
                            save_trajectory(prefix, osp.join(rec_dir, 'source.png'), prefix + '_edited.png',
                                            mask_png(mask_t.float().cpu().numpy()), idx, variant, prompt,
                                            vae, tgt_h, tgt_w, vae_scale_schedule, device)
                        print(f'  skip {prefix}_edited.png')
                        continue
                    cfg = edit_config(args, depth, refine, retain, src_bias)
                    corr, corr_stats = None, None
                    if cfg.corr_lambda > 0 or cfg.corr_lambda_s3 > 0:
                        corr, corr_stats = first_pass_correspondence(
                            osp.join(args.corr_from, f'{idx:03d}_{stem}'), variant, src_np, mask_t, args.corr_dino_size)
                    out = cpam_edit(infinity, vae, scale_schedule, src_bits, text_cond, mask_t, cfg, obj_token_ids=obj_ids,
                                    corr=corr)

                    save_png(prefix + '_edited.png', out['edited'])
                    save_png(prefix + '_mask_pred.png', mask_png(out['mask']))
                    if out.get('obj') is not None:                       # target (new-object) map, last refined scale
                        save_png(prefix + '_mask_obj.png', mask_png(out['obj']))
                    if not osp.exists(osp.join(rec_dir, 'recon.png')):
                        save_png(osp.join(rec_dir, 'recon.png'), out['recon'])
                    save_png(prefix + '_grid.png', hstack([
                        src_np, out['recon'], mask_overlay(src_np, out['mask0']),
                        mask_overlay(src_np, out['mask'], color=(0, 200, 0)), out['edited']]))
                    save_maps(prefix, out, scale_schedule)
                    if args.trajectory:
                        save_trajectory(prefix, osp.join(rec_dir, 'source.png'), prefix + '_edited.png',
                                        mask_png(out['mask0']), idx, variant, prompt, vae,
                                        tgt_h, tgt_w, vae_scale_schedule, device)

                    # how much the edit changed the image: mean |edited - source| (0-255) inside / outside M
                    m_px = np.array(Image.fromarray(mask_png(out['mask'])).resize(
                        (src_np.shape[1], src_np.shape[0]), Image.NEAREST)) > 127
                    diff = np.abs(out['edited'].astype(np.float32) - src_np.astype(np.float32)).mean(-1)
                    change_in = float(diff[m_px].mean()) if m_px.any() else 0.0
                    change_out = float(diff[~m_px].mean()) if (~m_px).any() else 0.0
                    rdiff = np.abs(out['recon'].astype(np.float32) - src_np.astype(np.float32)).mean(-1)
                    recon_in = float(rdiff[m_px].mean()) if m_px.any() else 0.0
                    area0 = float((out['mask0'] > 0.5).mean())
                    area = float((out['mask'] > 0.5).mean())
                    with open(log_path, 'a') as f:
                        f.write(json.dumps(dict(
                            idx=idx, img_name=rec['img_name'], mask=mask_stem, kind=kind, retain_object=retain,
                            target_text=prompt, object_prompt=rec.get('object_prompt'), variant=variant,
                            obj_token_ids=obj_ids, h_div_w_template=float(h_div_w_template), pixel=[tgt_h, tgt_w],
                            mask_area_input=area0, mask_area_pred=area,
                            change_in=change_in, change_out=change_out, recon_err_in=recon_in,
                            refine_thresh=out['refine']['thresh'], src_bias=src_bias,
                            retain_layer_bands=args.retain_layer_bands,
                            retain_scale_bands=args.retain_scale_bands,
                            match=out.get('match') or None,
                            corr=dict(stats=corr_stats, scales=out.get('corr')) if corr is not None else None,
                            edited=prefix + '_edited.png', mask_pred=prefix + '_mask_pred.png',
                        )) + '\n')
                    print(f'  saved {prefix}_edited.png  (mask area {area0:.3f} -> {area:.3f}; '
                          f'change in/out {change_in:.1f}/{change_out:.1f}, recon err in {recon_in:.1f})')
        except Exception:
            traceback.print_exc()
            print(f'  FAILED record {idx} ({rec["img_name"]})')
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
