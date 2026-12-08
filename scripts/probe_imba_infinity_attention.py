"""Figure-style, mask-only cross-attention probe on ten retained IMBA foreground edits.

List cases without loading models:
    python scripts/probe_imba_infinity_attention.py --list
Run on a CUDA GPU after scripts/setup_vastai.sh:
    python scripts/probe_imba_infinity_attention.py --output results/imba_mln_masks_1m
"""

import argparse
import csv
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


def selected_pie_cases(manifest, requested):
    import hashlib
    cases = json.loads(manifest.read_text())
    if len(cases) != 10 or len({case['id'] for case in cases}) != 10:
        raise ValueError('PIE manifest must contain ten distinct records')
    chosen = []
    for case in cases:
        image = (manifest.parent / case['image']).resolve()
        if not image.is_file() or hashlib.sha256(image.read_bytes()).hexdigest() != case['sha256']:
            raise ValueError(f'PIE image missing or checksum mismatch: {image}')
        if requested is None or int(case['id']) in requested:
            chosen.append((case['id'], case['source'], case['target'], image))
    if requested is not None and len(chosen) != len(set(requested)):
        raise ValueError('Requested PIE case ID is absent from the manifest')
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


def save_layer_grid(layer_maps, title, output):
    """Figure-6-style grayscale grid, with one shared intensity scale for all layers."""
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    count = layer_maps.shape[0]
    columns, tile, label_height, header = 8, 128, 24, 52
    rows = (count + columns - 1) // columns
    canvas = Image.new('RGB', (columns * tile, header + rows * (tile + label_height)), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 15)
    except OSError:
        font = ImageFont.load_default()
    vmax = float(torch.quantile(layer_maps.flatten().float(), 0.995))
    vmax = max(vmax, 1e-12)
    draw.text((8, 6), title, fill='black', font=font)
    draw.text((8, 29), f'All {count} layers | one grayscale scale | 99.5th-percentile white={vmax:.5g}',
              fill='black', font=font)
    for layer in range(count):
        x, y = (layer % columns) * tile, header + (layer // columns) * (tile + label_height)
        values = (layer_maps[layer].float().numpy() / vmax).clip(0, 1)
        panel = Image.fromarray((values * 255).astype(np.uint8), 'L')
        canvas.paste(panel.resize((tile, tile), Image.Resampling.NEAREST).convert('RGB'),
                     (x, y + label_height))
        draw.text((x + 5, y + 3), f'Layer {layer:02d}', fill='black', font=font)
    canvas.save(output)


def save_layer_ablation(case_dir, source_layers, target_layers, source_ids, target_ids,
                        source_mask, quantile, repeat_layers=None,
                        mask_method='t5-word', source_tokens=None, target_tokens=None):
    """Save every block and assess localization against the source mask only."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from infinity.models.cross_attention_mask import (aligned_token_pairs, difference_map,
        switti_position_difference, t5_word_difference)

    if source_layers.shape[0] != 32 or target_layers.shape[0] != 32:
        raise ValueError('Infinity-2B layer ablation expects 32 blocks')
    _, changed = aligned_token_pairs(source_ids, target_ids)
    source_changed = sorted({i for i, _ in changed if i is not None})
    target_changed = sorted({j for _, j in changed if j is not None})
    grid = source_layers.shape[-2:]
    source_fg = None
    if source_mask is not None:
        source_fg = F.adaptive_avg_pool2d(source_mask.float(), grid)[0, 0] > 0.5
        if not source_fg.any() or source_fg.all():
            raise ValueError('Source mask has no usable foreground/background at the VAR grid')
        source_fg = source_fg.cpu()
        from PIL import Image
        Image.fromarray((source_fg.numpy() * 255).astype(np.uint8), 'L').save(
            case_dir / 'source_mask_grid_reference.png')

    source_changed_maps = source_layers[:, source_changed].sum(dim=1)
    target_changed_maps = target_layers[:, target_changed].sum(dim=1)
    all_differences, changed_differences = [], []
    for layer in range(32):
        if mask_method == 't5-word':
            all_differences.append(t5_word_difference(
                source_layers[layer], target_layers[layer], source_tokens,
                target_tokens, quantile, normalize=False)[0])
        elif mask_method == 'switti-position':
            all_differences.append(switti_position_difference(
                source_layers[layer], target_layers[layer], source_tokens,
                quantile, normalize=False)[0])
        else:
            all_differences.append(difference_map(source_layers[layer], target_layers[layer],
                                                  source_ids, target_ids)[0])
        changed_differences.append(difference_map(source_layers[layer], target_layers[layer],
                                                  source_ids, target_ids, changed_only=True)[0])
    all_differences = torch.stack(all_differences)
    changed_differences = torch.stack(changed_differences)
    for name, maps, title in [
        ('source_changed_layers.png', source_changed_maps, 'Source prompt: changed-token attention'),
        ('target_changed_layers.png', target_changed_maps, 'Target prompt: changed-token attention'),
        ('difference_all_layers.png', all_differences,
         f'Absolute difference: {mask_method} mask method'),
        ('difference_changed_layers.png', changed_differences,
         'Absolute difference: changed tokens only'),
    ]:
        save_layer_grid(maps, title, case_dir / name)

    def score(values):
        inside, outside = values[source_fg].mean(), values[~source_fg].mean()
        selected = values > torch.quantile(values.flatten(), quantile)
        precision = (selected & source_fg).sum().float() / selected.sum().clamp(min=1)
        return float(inside), float(outside), float(inside / outside.clamp(min=1e-12)), float(precision)

    rows = []
    if source_fg is not None:
        for layer in range(32):
            a = score(all_differences[layer])
            c = score(changed_differences[layer])
            rows.append(dict(layer=layer, source_fg_fraction=float(source_fg.float().mean()),
                             all_inside=a[0], all_outside=a[1], all_fg_bg_ratio=a[2],
                             all_precision_at_quantile=a[3],
                             changed_inside=c[0], changed_outside=c[1],
                             changed_fg_bg_ratio=c[2], changed_precision_at_quantile=c[3]))
        with (case_dir / 'layer_metrics.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    arrays = dict(source_by_layer=source_layers.numpy(), target_by_layer=target_layers.numpy(),
                  difference_all_by_layer=all_differences.numpy(),
                  difference_changed_by_layer=changed_differences.numpy())
    if repeat_layers is not None:
        if repeat_layers.shape != source_layers.shape:
            raise ValueError('Same-prompt control has a different attention shape')
        control = (source_layers - repeat_layers).abs().mean(dim=1)
        save_layer_grid(control, 'Control: source prompt replayed twice',
                        case_dir / 'same_prompt_control_layers.png')
        arrays['same_prompt_control_by_layer'] = control.numpy()
        if rows:
            for layer in range(32):
                rows[layer]['same_prompt_mean_abs'] = float(control[layer].mean())
            with (case_dir / 'layer_metrics.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            with (case_dir / 'same_prompt_control.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['layer', 'same_prompt_mean_abs'])
                writer.writerows((layer, float(control[layer].mean())) for layer in range(32))
    np.savez_compressed(case_dir / 'layer_attention_maps.npz', **arrays)


def save_head_ablation(case_dir, source_heads, target_heads, source_ids, target_ids,
                       source_tokens, target_tokens, quantile, mask_method):
    """Save each layer's 16 per-head difference maps without choosing a head."""
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from infinity.models.cross_attention_mask import (difference_map,
        switti_position_difference, t5_word_difference)

    if source_heads.shape[:2] != (32, 16) or target_heads.shape[:2] != (32, 16):
        raise ValueError('Infinity-2B head ablation expects 32 layers and 16 heads')
    differences = []
    for layer in range(32):
        row = []
        for head in range(16):
            src, tgt = source_heads[layer, head], target_heads[layer, head]
            if mask_method == 't5-word':
                delta = t5_word_difference(src, tgt, source_tokens, target_tokens,
                                           quantile, normalize=False)[0]
            elif mask_method == 'switti-position':
                delta = switti_position_difference(src, tgt, source_tokens,
                                                   quantile, normalize=False)[0]
            else:
                delta = difference_map(src, tgt, source_ids, target_ids)[0]
            row.append(delta)
        differences.append(torch.stack(row))
    differences = torch.stack(differences).numpy()  # [layer, head, grid_h, grid_w]
    np.savez_compressed(case_dir / 'head_difference_maps.npz', difference=differences)
    white = max(float(np.quantile(differences, 0.995)), 1e-12)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 14)
    except OSError:
        font = ImageFont.load_default()
    tile, label_height, columns = 112, 23, 4
    for layer in range(32):
        canvas = Image.new('RGB', (columns * tile, 4 * (tile + label_height) + 28), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((5, 5), f'Layer {layer:02d} | all heads | shared white={white:.4g}',
                  fill='black', font=font)
        for head in range(16):
            x = (head % columns) * tile
            y = 28 + (head // columns) * (tile + label_height)
            values = np.clip(differences[layer, head] / white, 0, 1)
            panel = Image.fromarray((values * 255).astype(np.uint8), 'L')
            canvas.paste(panel.resize((tile, tile), Image.Resampling.NEAREST).convert('RGB'),
                         (x, y + label_height))
            draw.text((x + 4, y + 2), f'Head {head:02d}', fill='black', font=font)
        canvas.save(case_dir / f'head_difference_layer_{layer:02d}.png')
    with (case_dir / 'head_difference_stats.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['layer', 'head', 'mean_difference', 'spatial_std'])
        for layer in range(32):
            for head in range(16):
                values = differences[layer, head]
                writer.writerow([layer, head, float(values.mean()), float(values.std())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets/final_dataset_IMBA')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'scripts/imba_mln_mask_cases.json')
    parser.add_argument('--case-index', type=int, action='append', help='Repeat to select a subset of the ten cases')
    parser.add_argument('--pie-manifest', type=Path,
                        help='Run ten PIE-Bench image/prompt pairs instead of the IMBA manifest')
    parser.add_argument('--list', action='store_true', help='Print selected cases without CUDA or model weights')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/imba_mln_masks_1m')
    parser.add_argument('--model-path', type=Path, default=ROOT / 'weights/infinity_2b_reg.pth')
    parser.add_argument('--vae-path', type=Path, default=ROOT / 'weights/infinity_vae_d32reg.pth')
    parser.add_argument('--t5-path', type=Path, default=ROOT / 'weights/flan-t5-xl')
    parser.add_argument('--quantile', type=float, default=0.80)
    parser.add_argument('--mask-method', choices=('t5-word', 'switti-position', 'aligned'),
                        default='t5-word',
                        help='T5 word alignment (default), raw Switti positions, or T5 ID alignment')
    parser.add_argument('--layer-start', type=int, default=3, help='First included zero-based layer')
    parser.add_argument('--layer-end', type=int, default=27, help='Exclusive layer end')
    parser.add_argument('--query-chunk', type=int, default=256)
    parser.add_argument('--layer-ablation', action='store_true',
                        help='Save Figure-6-style maps and diagnostics for all 32 Infinity layers')
    parser.add_argument('--head-ablation', action='store_true',
                        help='With --layer-ablation, save 16 heads separately for each of 32 layers')
    parser.add_argument('--same-prompt-control', action='store_true',
                        help='With --layer-ablation, replay the source prompt twice as a control')
    args = parser.parse_args()
    pie = args.pie_manifest is not None
    cases = (selected_pie_cases(args.pie_manifest, args.case_index) if pie else
             selected_cases(args.dataset, args.manifest, args.case_index))
    if args.list:
        for case in cases:
            if pie:
                index, source_prompt, target_prompt, image_path = case
                print(f'{index} {image_path.name}: {source_prompt} -> {target_prompt}')
            else:
                index, source_prompt, record = case
                print(f'{index:3d} {record["img_name"]}: {source_prompt} -> {record["target_text"]}')
        return
    if not 0 < args.quantile < 1 or args.query_chunk < 1:
        parser.error('--quantile must be in (0,1) and --query-chunk must be positive')
    if not 0 <= args.layer_start < args.layer_end <= 32:
        parser.error('Layer interval must be within [0,32] and nonempty')
    if args.same_prompt_control and not args.layer_ablation:
        parser.error('--same-prompt-control requires --layer-ablation')
    if args.head_ablation and not args.layer_ablation:
        parser.error('--head-ablation requires --layer-ablation')
    import numpy as np
    import torch
    from PIL import Image
    from infinity.models.cross_attention_mask import (difference_mask,
        source_conditioned_attention, switti_position_difference, t5_word_difference)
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
    for case in cases:
        if pie:
            index, source_prompt, target_prompt, image_path = case
            record = None
        else:
            index, source_prompt, record = case
            target_prompt = record['target_text']
            image_path = args.dataset / 'images' / record['img_name']
        print(f'[{index}] {source_prompt} -> {target_prompt}', flush=True)
        source_image = _cover_crop(Image.open(image_path).convert('RGB'), image_height,
                                  image_width, is_mask=False)
        image = (torch.from_numpy(np.asarray(source_image).copy()).permute(2, 0, 1)
                 .float().div_(127.5).sub_(1).unsqueeze(0).cuda())
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            _, _, _, source_bits, _, _ = vae.encode(image, scale_schedule=schedule)
            src_text = encode_prompt(tokenizer, text_encoder, source_prompt)
            tgt_text = encode_prompt(tokenizer, text_encoder, target_prompt)
            layers = range(32) if args.layer_ablation else range(args.layer_start, args.layer_end)
            src_result = source_conditioned_attention(model, vae, source_bits, src_text,
                                                      schedule, layers, args.query_chunk,
                                                      return_layers=args.layer_ablation,
                                                      return_heads=args.head_ablation)
            tgt_result = source_conditioned_attention(model, vae, source_bits, tgt_text,
                                                      schedule, layers, args.query_chunk,
                                                      return_layers=args.layer_ablation,
                                                      return_heads=args.head_ablation)
            repeat_result = (source_conditioned_attention(model, vae, source_bits, src_text,
                                                          schedule, layers, args.query_chunk,
                                                          return_layers=True)
                             if args.same_prompt_control else None)
        if args.layer_ablation:
            if args.head_ablation:
                src_layers, src_heads = src_result
                tgt_layers, tgt_heads = tgt_result
            else:
                src_layers, tgt_layers = src_result, tgt_result
            src_maps = src_layers[args.layer_start:args.layer_end].mean(dim=0)
            tgt_maps = tgt_layers[args.layer_start:args.layer_end].mean(dim=0)
        else:
            src_maps, tgt_maps = src_result, tgt_result
        src_ids_all = tokenizer(source_prompt, truncation=True, max_length=512).input_ids
        tgt_ids_all = tokenizer(target_prompt, truncation=True, max_length=512).input_ids
        if len(src_ids_all) != src_maps.shape[0] or len(tgt_ids_all) != tgt_maps.shape[0]:
            raise ValueError(f'Case {index}: T5 token counts differ from encoded conditions')
        src_keep = [i for i, token in enumerate(src_ids_all) if token not in special_ids]
        tgt_keep = [i for i, token in enumerate(tgt_ids_all) if token not in special_ids]
        src_maps, tgt_maps = src_maps[src_keep], tgt_maps[tgt_keep]
        if args.layer_ablation:
            src_layers, tgt_layers = src_layers[:, src_keep], tgt_layers[:, tgt_keep]
            if args.head_ablation:
                src_heads, tgt_heads = src_heads[:, :, src_keep], tgt_heads[:, :, tgt_keep]
            if repeat_result is not None:
                repeat_result = repeat_result[:, src_keep]
        src_ids = [src_ids_all[i] for i in src_keep]
        tgt_ids = [tgt_ids_all[i] for i in tgt_keep]
        source_tokens = tokenizer.convert_ids_to_tokens(src_ids)
        target_tokens = tokenizer.convert_ids_to_tokens(tgt_ids)
        word_changed = None
        if args.mask_method == 't5-word':
            (delta, mask, selected_source, selected_target,
             source_labels, target_labels, word_changed) = t5_word_difference(
                src_maps, tgt_maps, source_tokens, target_tokens, args.quantile)
            selected_positions = None
            _, _, changed = difference_mask(src_maps, tgt_maps, src_ids, tgt_ids,
                                            args.quantile)
        elif args.mask_method == 'switti-position':
            delta, mask, selected_positions, selected_source, selected_target = (
                switti_position_difference(src_maps, tgt_maps, source_tokens, args.quantile))
            source_labels = [source_tokens[i] for i in selected_positions]
            target_labels = [target_tokens[i] if i < len(target_tokens) else '?'
                             for i in selected_positions]
            _, _, changed = difference_mask(src_maps, tgt_maps, src_ids, tgt_ids,
                                            args.quantile)
        else:
            delta, mask, changed = difference_mask(src_maps, tgt_maps, src_ids, tgt_ids,
                                                   args.quantile)
            selected_positions = selected_source = selected_target = None
            source_labels = target_labels = None
        source_changed = sorted({i for i, _ in changed if i is not None})
        target_changed = sorted({j for _, j in changed if j is not None})
        src_view = src_maps[source_changed].sum(0) if source_changed else torch.zeros_like(delta)
        tgt_view = tgt_maps[target_changed].sum(0) if target_changed else torch.zeros_like(delta)
        case_dir = args.output / (f'{index}_{image_path.stem}' if pie else
                                  f'{index:03d}_{image_path.stem}')
        case_dir.mkdir(parents=True, exist_ok=True)
        if args.layer_ablation:
            source_mask = None
            if not pie:
                mask_stem = record.get('alter_mask') or image_path.stem
                mask_path = args.dataset / 'masks' / f'{mask_stem}.png'
                mask_image = _cover_crop(Image.open(mask_path).convert('L'), image_height,
                                         image_width, is_mask=True)
                source_mask = torch.from_numpy((np.asarray(mask_image) > 0).copy())[None, None]
            save_layer_ablation(case_dir, src_layers, tgt_layers, src_ids, tgt_ids,
                                source_mask, args.quantile, repeat_result,
                                args.mask_method, source_tokens, target_tokens)
            if args.head_ablation:
                save_head_ablation(case_dir, src_heads, tgt_heads, src_ids, tgt_ids,
                                   source_tokens, target_tokens, args.quantile,
                                   args.mask_method)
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
        if args.mask_method in ('t5-word', 'switti-position'):
            from experiments.mln_figure5.run import render as render_switti
            render_switti(source_image, selected_target.numpy(), selected_source.numpy(),
                          delta.numpy(), mask.numpy(),
                          source_labels, target_labels, source_prompt, target_prompt,
                          case_dir / 'figure_switti_style.png',
                          caption=f'Infinity {args.mask_method}; attention shared scale; D display p99.5',
                          image_label='PIE-Bench source' if pie else 'IMBA source',
                          difference_white=max(float(np.quantile(delta.numpy(), 0.995)), 1e-12))
        save_token_maps(src_maps, source_tokens, case_dir / 'source_tokens.png')
        save_token_maps(tgt_maps, target_tokens, case_dir / 'target_tokens.png')
        metadata = dict(index=index, image=str(image_path), source_prompt=source_prompt,
                        target_prompt=target_prompt,
                        object='foreground' if not pie else None,
                        retain_object=True if not pie else None,
                        resolution=[image_width, image_height], grid=list(mask.shape),
                        quantile=args.quantile, layers=[args.layer_start, args.layer_end],
                        mask_method=args.mask_method, dataset='PIE-Bench' if pie else 'IMBA',
                        source_selected_positions=selected_positions,
                        source_word_labels=source_labels, target_word_labels=target_labels,
                        changed_word_pairs=word_changed,
                        source_tokens=source_tokens, target_tokens=target_tokens,
                        changed_token_pairs=changed, selected_fraction=float(mask.mean()))
        if args.layer_ablation:
            metadata['layer_ablation'] = True
            metadata['same_prompt_control'] = args.same_prompt_control
            metadata['head_ablation'] = args.head_ablation
        (case_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        from scripts.render_attention_figure5 import render_case
        render_case(case_dir)
        summary.append(metadata)
        print(f'  saved {case_dir / "figure.png"}', flush=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
