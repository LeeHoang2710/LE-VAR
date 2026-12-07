"""Figure-style, mask-only cross-attention probe on ten retained IMBA foreground edits.

List cases without loading models:
    python scripts/probe_imba_infinity_attention.py --list
Run on a CUDA GPU after scripts/setup_vastai.sh:
    python scripts/probe_imba_infinity_attention.py --output results/imba_mln_masks_1m
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def selected_cases(dataset, manifest, requested):
    records = json.loads((dataset / 'data.json').read_text())
    cases = json.loads(manifest.read_text())
    if len(cases) != 10 or len({case['index'] for case in cases}) != 10:
        raise ValueError('Manifest must contain exactly ten distinct IMBA records')
    chosen = []
    for case in cases:
        index = case['index']
        record = records[index]
        if record['object'] != 'foreground' or record['retain_object'] is not True:
            raise ValueError(f'IMBA case {index} is not foreground + retain_object=true')
        if not case['source_prompt'].strip() or not record['target_text'].strip():
            raise ValueError(f'IMBA case {index} has an empty prompt')
        if not (dataset / 'images' / record['img_name']).is_file():
            raise FileNotFoundError(dataset / 'images' / record['img_name'])
        if requested is None or index in requested:
            chosen.append((index, case['source_prompt'], record))
    if requested is not None and len(chosen) != len(set(requested)):
        raise ValueError('Requested case index is absent from the ten-case manifest')
    return chosen


def normalized_image(values, size, *, nearest=False, normalize=True):
    import numpy as np
    from PIL import Image
    array = values.detach().float().cpu().numpy()
    array = np.nan_to_num(array)
    peak = float(array.max())
    if normalize and peak > 0:
        array = array / peak
    image = Image.fromarray((array.clip(0, 1) * 255).astype(np.uint8), 'L')
    return image.resize(size, Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)


def heatmap(gray):
    import numpy as np
    from PIL import Image
    x = np.asarray(gray).astype(np.float32) / 255
    rgb = np.stack((np.clip(3 * x, 0, 1), np.clip(3 * x - 1, 0, 1),
                    np.clip(3 * x - 2, 0, 1)), axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8), 'RGB')


def save_token_maps(maps, tokens, output):
    """Small per-token attention panels, with a shared scale within this prompt."""
    from PIL import Image, ImageDraw, ImageFont
    if not tokens:
        raise ValueError('No non-special prompt tokens')
    tile, label_height, columns = 160, 30, 5
    rows = (len(tokens) + columns - 1) // columns
    canvas = Image.new('RGB', (columns * tile, rows * (tile + label_height)), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 15)
    except OSError:
        font = ImageFont.load_default()
    shared_peak = maps.max().clamp(min=1e-8)
    for i, token in enumerate(tokens):
        x, y = (i % columns) * tile, (i // columns) * (tile + label_height)
        panel = heatmap(normalized_image(maps[i] / shared_peak, (tile, tile), normalize=False))
        canvas.paste(panel, (x, y + label_height))
        draw.text((x + 5, y + 6), f'{i}: {token[:18]}', fill='black', font=font)
    canvas.save(output)


def save_figure(source, source_map, target_map, difference, mask, source_prompt, target_prompt,
                quantile, path):
    from PIL import Image, ImageDraw, ImageFont
    width, height = source.size
    a = heatmap(normalized_image(source_map, source.size))
    b = heatmap(normalized_image(target_map, source.size))
    d = heatmap(normalized_image(difference, source.size))
    m = normalized_image(mask, source.size, nearest=True)
    overlay = Image.blend(source, Image.merge('RGB', (m, Image.new('L', source.size),
                                                      Image.new('L', source.size))), 0.45)
    panels = [source, a, b, d, m.convert('RGB'), overlay]
    labels = ['Original', 'Source attention', 'Target attention', 'Difference D', 'Mask M', 'Mask overlay']
    tile = min(350, width)
    title_height = 90
    canvas = Image.new('RGB', (3 * tile, title_height + 2 * (tile + 27)), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 17)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 5), f'Source: {source_prompt}', fill='black', font=font)
    draw.text((8, 32), f'Target: {target_prompt}', fill='black', font=font)
    draw.text((8, 59), f'Infinity-2B 1M | same source bits, two text conditions | q={quantile:g}',
              fill='black', font=font)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        x, y = (i % 3) * tile, title_height + (i // 3) * (tile + 27)
        canvas.paste(panel.resize((tile, tile), Image.Resampling.LANCZOS), (x, y + 27))
        draw.text((x + 7, y + 5), label, fill='black', font=font)
    canvas.save(path)
    return a, b, d, m, overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/final_dataset_IMBA')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'scripts/imba_mln_mask_cases.json')
    parser.add_argument('--case-index', type=int, action='append', help='Repeat to select a subset of the ten cases')
    parser.add_argument('--list', action='store_true', help='Print selected cases without CUDA or model weights')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/imba_mln_masks_1m')
    parser.add_argument('--model-path', type=Path, default=ROOT / 'weights/infinity_2b_reg.pth')
    parser.add_argument('--vae-path', type=Path, default=ROOT / 'weights/infinity_vae_d32reg.pth')
    parser.add_argument('--t5-path', type=Path, default=ROOT / 'weights/flan-t5-xl')
    parser.add_argument('--quantile', type=float, default=0.65)
    parser.add_argument('--layer-start', type=int, default=3, help='First included zero-based layer')
    parser.add_argument('--layer-end', type=int, default=27, help='Exclusive layer end')
    parser.add_argument('--query-chunk', type=int, default=256)
    args = parser.parse_args()
    cases = selected_cases(args.dataset, args.manifest, args.case_index)
    if args.list:
        for index, source_prompt, record in cases:
            print(f'{index:3d} {record["img_name"]}: {source_prompt} -> {record["target_text"]}')
        return
    if not 0 < args.quantile < 1 or args.query_chunk < 1:
        parser.error('--quantile must be in (0,1) and --query-chunk must be positive')
    if not 0 <= args.layer_start < args.layer_end <= 32:
        parser.error('Layer interval must be within [0,32] and nonempty')
    import numpy as np
    import torch
    from PIL import Image
    from infinity.models.cross_attention_mask import difference_mask, source_conditioned_attention
    from infinity.models.levar import _cover_crop
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
    from scripts.edit_imba import MODEL_CONFIGS
    from tools.run_infinity import encode_prompt, load_infinity, load_tokenizer, load_visual_tokenizer

    if not torch.cuda.is_available():
        parser.error('Infinity-2B inference requires a CUDA GPU and FlashAttention')
    for path in (args.model_path, args.vae_path):
        if not path.is_file():
            parser.error(f'Missing checkpoint: {path}')
    if not args.t5_path.is_dir():
        parser.error(f'Missing T5 directory: {args.t5_path}')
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
    image_height = schedule[-1][1] * vae.args.patch_size
    image_width = schedule[-1][2] * vae.args.patch_size
    if (image_height, image_width) != (1024, 1024):
        raise ValueError(f'Expected 1024x1024 output, got {image_width}x{image_height}')
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    special_ids = set(tokenizer.all_special_ids)
    for index, source_prompt, record in cases:
        target_prompt = record['target_text']
        print(f'[{index}] {source_prompt} -> {target_prompt}', flush=True)
        image_path = args.dataset / 'images' / record['img_name']
        source_image = _cover_crop(Image.open(image_path).convert('RGB'), image_height,
                                  image_width, is_mask=False)
        image = (torch.from_numpy(np.asarray(source_image).copy()).permute(2, 0, 1)
                 .float().div_(127.5).sub_(1).unsqueeze(0).cuda())
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            _, _, _, source_bits, _, _ = vae.encode(image, scale_schedule=schedule)
            src_text = encode_prompt(tokenizer, text_encoder, source_prompt)
            tgt_text = encode_prompt(tokenizer, text_encoder, target_prompt)
            layers = range(args.layer_start, args.layer_end)
            src_maps = source_conditioned_attention(model, vae, source_bits, src_text,
                                                    schedule, layers, args.query_chunk)
            tgt_maps = source_conditioned_attention(model, vae, source_bits, tgt_text,
                                                    schedule, layers, args.query_chunk)
        src_ids_all = tokenizer(source_prompt, truncation=True, max_length=512).input_ids
        tgt_ids_all = tokenizer(target_prompt, truncation=True, max_length=512).input_ids
        if len(src_ids_all) != src_maps.shape[0] or len(tgt_ids_all) != tgt_maps.shape[0]:
            raise ValueError(f'Case {index}: T5 token counts differ from encoded conditions')
        src_keep = [i for i, token in enumerate(src_ids_all) if token not in special_ids]
        tgt_keep = [i for i, token in enumerate(tgt_ids_all) if token not in special_ids]
        src_maps, tgt_maps = src_maps[src_keep], tgt_maps[tgt_keep]
        src_ids = [src_ids_all[i] for i in src_keep]
        tgt_ids = [tgt_ids_all[i] for i in tgt_keep]
        delta, mask, changed = difference_mask(src_maps, tgt_maps, src_ids, tgt_ids,
                                               args.quantile)
        source_changed = sorted({i for i, _ in changed if i is not None})
        target_changed = sorted({j for _, j in changed if j is not None})
        src_view = src_maps[source_changed].sum(0) if source_changed else torch.zeros_like(delta)
        tgt_view = tgt_maps[target_changed].sum(0) if target_changed else torch.zeros_like(delta)
        case_dir = args.output / f'{index:03d}_{image_path.stem}'
        case_dir.mkdir(parents=True, exist_ok=True)
        source_image.save(case_dir / 'original.png')
        a, b, d, m, overlay = save_figure(source_image, src_view, tgt_view, delta, mask,
                                           source_prompt, target_prompt, args.quantile,
                                           case_dir / 'figure.png')
        for name, panel in [('source_attention', a), ('target_attention', b),
                            ('difference', d), ('mask', m), ('overlay', overlay)]:
            panel.save(case_dir / f'{name}.png')
        Image.fromarray((mask.numpy() * 255).astype(np.uint8), 'L').save(case_dir / 'mask_grid.png')
        np.savez_compressed(case_dir / 'attention_maps.npz', source=src_maps.numpy(),
                            target=tgt_maps.numpy(), difference=delta.numpy(), mask=mask.numpy())
        source_tokens = tokenizer.convert_ids_to_tokens(src_ids)
        target_tokens = tokenizer.convert_ids_to_tokens(tgt_ids)
        save_token_maps(src_maps, source_tokens, case_dir / 'source_tokens.png')
        save_token_maps(tgt_maps, target_tokens, case_dir / 'target_tokens.png')
        metadata = dict(index=index, image=str(image_path), source_prompt=source_prompt,
                        target_prompt=target_prompt, object='foreground', retain_object=True,
                        resolution=[image_width, image_height], grid=list(mask.shape),
                        quantile=args.quantile, layers=[args.layer_start, args.layer_end],
                        source_tokens=source_tokens, target_tokens=target_tokens,
                        changed_token_pairs=changed, selected_fraction=float(mask.mean()))
        (case_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        summary.append(metadata)
        print(f'  saved {case_dir / "figure.png"}', flush=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
