"""Scout soft target masks for foreground, retained-object IMBA cases.

This is a mask-only diagnostic. A loose, no-retention edit proposes a target
draft. A SAMControl-inspired fusion of object-token attention and frozen VAE
feature matching proposes the soft target mask. This is not the trained
SAMControl model. It does not alter CAMP editing or require a source caption.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scout_mask_helpers import (fuse_soft_target_mask, propose_target_mask,
                                square_dilate, vision_object_match)


def _vae_feature_grid(vae, bits, schedule):
    """Sum quantized residual codes on the final grid, as Infinity does."""
    import torch.nn.functional as F

    features = None
    for labels in bits:
        codes = vae.quantizer.lfq.indices_to_codes(labels, label_type='bit_label')
        resized = F.interpolate(codes, size=schedule[-1],
                                mode=vae.quantizer.z_interplote_up).float()
        features = resized if features is None else features + resized
    return features[0, :, 0].permute(1, 2, 0).cpu().numpy()


def selected_records(dataset: Path, requested: list[int] | None, start: int,
                     limit: int | None) -> list[tuple[int, dict]]:
    records = json.loads((dataset / 'data.json').read_text())
    if requested is not None and any(i < 0 or i >= len(records) for i in requested):
        raise ValueError(f'Case index must lie in 0..{len(records) - 1}')
    indices = sorted(set(requested)) if requested is not None else range(start, len(records))
    chosen = [(i, records[i]) for i in indices
              if records[i].get('object') == 'foreground' and records[i].get('retain_object') is True]
    if requested is not None and len(chosen) != len(set(requested)):
        raise ValueError('Every --index must be foreground with retain_object=true')
    return chosen[:limit]


def _font(size: int):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _overlay(image: Image.Image, mask: Image.Image, color: str) -> Image.Image:
    image = image.convert('RGB')
    alpha = mask.convert('L').point(lambda x: round(x * 0.5))
    return Image.composite(Image.new('RGB', image.size, color), image, alpha)


def save_review(source: Image.Image, draft: Image.Image, source_mask: Image.Image,
                token: Image.Image, vision: Image.Image, soft: Image.Image,
                target_mask: Image.Image, prompt: str,
                object_prompt: str, output: Path) -> None:
    tile = 256
    panels = [source, _overlay(source, source_mask, '#ff453a'), draft, token,
              vision, soft, target_mask, _overlay(draft, target_mask, '#00cf70')]
    titles = ['Source', 'Source mask', 'Scout draft', 'Token A',
              'Vision B', 'Soft M', 'Binary preview', 'Draft + preview']
    panel_width, header, footer = tile, 36, 96
    canvas = Image.new('RGB', (tile * len(panels), tile + header + footer), 'white')
    draw = ImageDraw.Draw(canvas)
    font, small = _font(18), _font(15)
    for i, (panel, title) in enumerate(zip(panels, titles)):
        draw.text((i * tile + 6, 8), title, font=small, fill='black')
        canvas.paste(panel.resize((tile, tile), Image.Resampling.NEAREST),
                     (i * tile, header))
    draw.text((8, header + tile + 8), f'Target: {prompt}'[:150], font=font, fill='black')
    draw.text((8, header + tile + 43), f'Object phrase: {object_prompt}'[:150],
              font=small, fill='#333333')
    canvas.save(output)


def save_gallery(rows: list[dict], output: Path) -> None:
    cards = []
    for row in rows:
        case = html.escape(row['directory'])
        prompt = html.escape(row['target_prompt'])
        phrase = html.escape(row['object_prompt'])
        warnings = []
        if row['token_diagnostics']['low_confidence']:
            warnings.append('weak token map')
        if row['vision_diagnostics']['low_confidence'] and row['mask_method'] == 'soft-fusion':
            warnings.append('weak vision match')
        warning = (' · ' + ', '.join(warnings)) if warnings else ''
        cards.append(f'<article><a href="{case}/review.png"><img loading="lazy" '
                     f'src="{case}/review.png" alt="case {row["index"]} review"></a>'
                     f'<p><b>{row["index"]:03d}</b> · {prompt} · phrase: {phrase}{warning}</p></article>')
    page = ('<!doctype html><meta charset="utf-8"><title>IMBA scout target masks</title>'
            '<style>body{font:16px system-ui;margin:24px;background:#f5f5f5}'
            'article{background:white;padding:12px;margin:16px 0;border-radius:8px}'
            'img{width:100%;height:auto}p{margin:8px 0 0}</style>'
            '<h1>IMBA foreground · retain_object=true · scout masks</h1>'
            '<p>A is target-token attention, B is frozen-VAE source-object matching, '
            'and M is the soft fused mask. Green is only a binary preview; red is '
            'the given source mask. These are candidates, not ground-truth silhouettes.</p>'
            + '\n'.join(cards))
    (output / 'index.html').write_text(page, encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/final_dataset_IMBA')
    parser.add_argument('--index', type=int, action='append', help='Repeat to select specific IMBA record indices')
    parser.add_argument('--start', type=int, default=0, help='First dataset index in an all-case run')
    parser.add_argument('--limit', type=int, default=None, help='Maximum number of selected cases')
    parser.add_argument('--list', action='store_true', help='List matching cases without CUDA or weights')
    parser.add_argument('--resume', action='store_true',
                        help='Reuse completed cases with matching scout settings')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/imba_retain_scout_masks')
    parser.add_argument('--model-path', type=Path, default=ROOT / 'weights/infinity_2b_reg.pth')
    parser.add_argument('--vae-path', type=Path, default=ROOT / 'weights/infinity_vae_d32reg.pth')
    parser.add_argument('--t5-path', type=Path, default=ROOT / 'weights/flan-t5-xl')
    parser.add_argument('--scout-expansion', type=float, default=0.6,
                        help='Canvas dilation as a fraction of source-object equivalent width')
    parser.add_argument('--layer-start', type=int, default=4, help='First CA layer, zero-based')
    parser.add_argument('--layer-end', type=int, default=13, help='Exclusive CA layer end')
    parser.add_argument('--mask-method', choices=('soft-fusion', 'attention'),
                        default='soft-fusion', help='Soft fusion, or the prior attention-only control')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='Token weight in M=alpha*A+(1-alpha)*B when both maps are confident')
    parser.add_argument('--min-area-ratio', type=float, default=0.5)
    parser.add_argument('--max-area-ratio', type=float, default=2.5)
    parser.add_argument('--top-p', type=float, default=0.97)
    parser.add_argument('--top-k', type=int, default=900)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0,
                        help='Same seed for every case; recorded in each metadata.json')
    args = parser.parse_args()
    if args.start < 0 or args.limit is not None and args.limit < 1:
        parser.error('--start must be nonnegative and --limit positive')
    try:
        cases = selected_records(args.dataset, args.index, args.start, args.limit)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if not cases:
        parser.error('No foreground, retain_object=true records selected')
    if args.list:
        for index, record in cases:
            print(f'{index:03d} {record["img_name"]} | {record["target_text"]} '
                  f'| object_prompt={record.get("object_prompt")}')
        print(f'{len(cases)} cases')
        return
    if not 0 <= args.layer_start < args.layer_end <= 32:
        parser.error('Layer interval must lie inside [0, 32]')
    if args.scout_expansion < 0 or args.temperature <= 0 or args.top_p <= 0 or args.top_p > 1:
        parser.error('Scout expansion, temperature, or top-p is invalid')
    if not 0 < args.min_area_ratio <= args.max_area_ratio:
        parser.error('Expected 0 < min-area-ratio <= max-area-ratio')
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha must lie in [0, 1]')
    for path in (args.model_path, args.vae_path, args.t5_path):
        if not path.exists():
            parser.error(f'Missing model file/directory: {path}')

    import torch
    import torch.nn.functional as F
    from infinity.models.cross_attention_mask import source_conditioned_attention
    from infinity.models.levar import edit_image, load_imba_record, load_image_and_mask
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
    from scripts.edit_imba import MODEL_CONFIGS, object_token_indices
    from tools.run_infinity import encode_prompt, load_infinity, load_tokenizer, load_visual_tokenizer

    if not torch.cuda.is_available():
        parser.error('Infinity-2B scout requires CUDA and FlashAttention')
    schedule = [(1, h, w) for _, h, w in dynamic_resolution_h_w[1.0]['1M']['scales']]
    vae_args = argparse.Namespace(vae_type=32, vae_path=str(args.vae_path), apply_spatial_patchify=0)
    tokenizer, text_encoder = load_tokenizer(t5_path=str(args.t5_path))
    vae = load_visual_tokenizer(vae_args).eval()
    model = load_infinity(
        rope2d_each_sa_layer=1, rope2d_normalized_by_hw=2,
        use_scale_schedule_embedding=0, pn='1M', use_bit_label=1,
        add_lvl_embeding_only_first_block=1, model_path=str(args.model_path),
        scale_schedule=None, vae=vae, device='cuda', model_kwargs=MODEL_CONFIGS['infinity_2b'],
        text_channels=2048, apply_spatial_patchify=0, use_flex_attn=False, bf16=True,
    ).eval()
    height = schedule[-1][1] * vae.args.patch_size
    width = schedule[-1][2] * vae.args.patch_size
    null_text = encode_prompt(tokenizer, text_encoder, '')
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for index, _ in cases:
        record = load_imba_record(args.dataset, index)
        if record.object_prompt.strip().lower() not in record.prompt.lower():
            raise ValueError(f'Case {index}: object_prompt is absent from target_text')
        case_dir = args.output / f'{index:03d}_{record.image.stem}'
        metadata_path = case_dir / 'metadata.json'
        required = ('source.png', 'source_mask.png', 'scout_canvas.png',
                    'scout_draft.png', 'target_attention.png', 'vision_match.png',
                    'soft_target_mask_grid.png', 'soft_target_mask.png',
                    'target_mask_grid.png', 'target_mask.png', 'review.png', 'maps.npz')
        if args.resume and metadata_path.is_file() and all((case_dir / name).is_file() for name in required):
            previous = json.loads(metadata_path.read_text())
            same_settings = (previous.get('target_prompt') == record.prompt
                             and previous.get('object_prompt') == record.object_prompt
                             and previous.get('seed') == args.seed
                             and previous.get('scout_expansion') == args.scout_expansion
                             and previous.get('layer_interval') == [args.layer_start, args.layer_end]
                             and previous.get('mask_method') == args.mask_method
                             and previous.get('alpha') == args.alpha
                             and previous.get('min_area_ratio') == args.min_area_ratio
                             and previous.get('max_area_ratio') == args.max_area_ratio
                             and previous.get('top_k') == args.top_k
                             and previous.get('top_p') == args.top_p
                             and previous.get('temperature') == args.temperature)
            if same_settings:
                summary.append(previous)
                print(f'[{index:03d}] reused {case_dir}', flush=True)
                continue
        image, source_mask = load_image_and_mask(record, height, width, torch.device('cuda'))
        source = Image.open(record.image).convert('RGB')
        from infinity.models.levar import _cover_crop
        source = _cover_crop(source, height, width, is_mask=False)
        canvas_array = square_dilate(source_mask[0, 0].cpu().numpy(), args.scout_expansion)
        scout_canvas = torch.from_numpy(canvas_array.copy())[None, None].to('cuda', dtype=torch.float32)
        target_text = encode_prompt(tokenizer, text_encoder, record.prompt)
        phrase_indices = object_token_indices(tokenizer, record.prompt, record.object_prompt)
        if not phrase_indices:
            raise ValueError(f'Case {index}: empty target object token span')
        print(f'[{index:03d}] Drafting {record.prompt}', flush=True)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            draft_tensor, draft_bits = edit_image(
                model, vae, image, scout_canvas, schedule, null_text, target_text,
                retain_object=False, object_type='foreground',
                object_token_indices=phrase_indices,
                target_mask_scale=0.0, target_mask_envelope=0.0,
                mask_mode='camp', camp_lambda=0.0, camp_prior_floor=0.0,
                identity_scales=1, retain_weight=0.0,
                top_k=args.top_k, top_p=args.top_p, temperature=args.temperature,
                seed=args.seed,
            )
            maps = source_conditioned_attention(
                model, vae, draft_bits, target_text, schedule,
                range(args.layer_start, args.layer_end))
            if args.mask_method == 'soft-fusion':
                _, _, _, source_bits, _, _ = vae.encode(image, scale_schedule=schedule)
                source_features = _vae_feature_grid(vae, source_bits, schedule)
                draft_features = _vae_feature_grid(vae, draft_bits, schedule)
                del source_bits
        if max(phrase_indices) >= maps.shape[0]:
            raise ValueError(f'Case {index}: T5 phrase tokens exceed captured CA maps')
        attention = maps[phrase_indices].sum(0).numpy()
        grid_size = attention.shape
        source_coverage = F.adaptive_avg_pool2d(source_mask, grid_size)[0, 0].cpu().numpy()
        canvas_coverage = F.adaptive_avg_pool2d(scout_canvas, grid_size)[0, 0].cpu().numpy()
        score, attention_proposal, attention_details = propose_target_mask(
            attention, source_coverage, canvas_coverage,
            min_area_ratio=args.min_area_ratio, max_area_ratio=args.max_area_ratio)
        if args.mask_method == 'soft-fusion':
            vision, vision_details = vision_object_match(
                source_features, draft_features, source_coverage, canvas_coverage)
            soft, proposal, diagnostics = fuse_soft_target_mask(
                score, vision, canvas_coverage,
                token_confident=not attention_details['low_confidence'],
                vision_confident=not vision_details['low_confidence'], alpha=args.alpha)
        else:
            vision = np.zeros_like(score)
            vision_details = {'low_confidence': True, 'separation': None}
            soft, proposal, diagnostics = score, attention_proposal, attention_details
        draft = Image.fromarray((draft_tensor[0].float().add(1).div(2).clamp(0, 1)
                                 .permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), 'RGB')
        mask_image = Image.fromarray((proposal * 255).astype(np.uint8), 'L')
        score_image = Image.fromarray((score * 255).astype(np.uint8), 'L')
        vision_image = Image.fromarray((vision * 255).astype(np.uint8), 'L')
        soft_image = Image.fromarray((soft * 255).astype(np.uint8), 'L')
        source_mask_image = Image.fromarray((source_mask[0, 0].cpu().numpy() * 255).astype(np.uint8), 'L')
        canvas_image = Image.fromarray((scout_canvas[0, 0].cpu().numpy() * 255).astype(np.uint8), 'L')
        case_dir.mkdir(parents=True, exist_ok=True)
        source.save(case_dir / 'source.png')
        draft.save(case_dir / 'scout_draft.png')
        source_mask_image.save(case_dir / 'source_mask.png')
        canvas_image.save(case_dir / 'scout_canvas.png')
        mask_image.save(case_dir / 'target_mask_grid.png')
        soft_image.save(case_dir / 'soft_target_mask_grid.png')
        mask_full = mask_image.resize((width, height), Image.Resampling.NEAREST)
        mask_full.save(case_dir / 'target_mask.png')
        score_full = score_image.resize((width, height), Image.Resampling.BILINEAR)
        score_full.save(case_dir / 'target_attention.png')
        vision_full = vision_image.resize((width, height), Image.Resampling.BILINEAR)
        vision_full.save(case_dir / 'vision_match.png')
        soft_full = soft_image.resize((width, height), Image.Resampling.BILINEAR)
        soft_full.save(case_dir / 'soft_target_mask.png')
        save_review(source, draft, source_mask_image, score_full, vision_full,
                    soft_full, mask_full,
                    record.prompt, record.object_prompt, case_dir / 'review.png')
        np.savez_compressed(case_dir / 'maps.npz', attention=attention, score=score,
                            vision=vision, soft_target_mask=soft,
                            target_mask=proposal, source_coverage=source_coverage,
                            canvas_coverage=canvas_coverage)
        metadata = dict(index=index, directory=case_dir.name, source_image=record.image.name,
                        source_mask=record.mask.name, target_prompt=record.prompt,
                        object_prompt=record.object_prompt, phrase_token_indices=phrase_indices,
                        grid=list(grid_size), image_size=[width, height], seed=args.seed,
                        scout_expansion=args.scout_expansion,
                        layer_interval=[args.layer_start, args.layer_end],
                        mask_method=args.mask_method, alpha=args.alpha,
                        min_area_ratio=args.min_area_ratio, max_area_ratio=args.max_area_ratio,
                        top_k=args.top_k, top_p=args.top_p, temperature=args.temperature,
                        token_diagnostics=attention_details,
                        vision_diagnostics=vision_details,
                        mask_diagnostics=diagnostics,
                        interpretation=('SAMControl-inspired soft mask on a scout draft; '
                                        'target_mask.png is a binary preview, not ground truth'
                                        if args.mask_method == 'soft-fusion' else
                                        'Legacy attention-only area-bounded mask, not ground truth'))
        (case_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        summary.append(metadata)
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        save_gallery(summary, args.output)
        print(f'  saved {case_dir / "review.png"} | mask cells={diagnostics["selected_cells"]}'
              f' | low_confidence={diagnostics["low_confidence"]}', flush=True)
        del image, source_mask, scout_canvas, draft_tensor, draft_bits, maps
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    save_gallery(summary, args.output)
    print(f'Saved {len(summary)} cases and {args.output / "index.html"}')


if __name__ == '__main__':
    main()
