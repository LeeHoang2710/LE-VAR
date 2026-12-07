"""Render MLN Figure-5-style per-token attention rows from an existing probe run.

No CUDA or model weights are needed. Example:
    python scripts/render_attention_figure5.py --input results
"""

import argparse
import json
from pathlib import Path


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _display_map(values, tile, *, binary=False):
    """Contrast only the visualization; never modify the saved raw attention."""
    import numpy as np
    from PIL import Image
    values = np.asarray(values, dtype=np.float32)
    if binary:
        scaled = values.clip(0, 1)
    else:
        low, high = np.quantile(values, [0.10, 0.99])
        scaled = np.clip((values - low) / max(float(high - low), 1e-12), 0, 1)
    image = Image.fromarray((scaled * 255).astype(np.uint8), 'L')
    return image.resize((tile, tile), Image.Resampling.NEAREST)


def _token_row(maps, tokens, changed, tile, label_height):
    from PIL import Image, ImageDraw
    if maps.shape[0] != len(tokens):
        raise ValueError('Token labels and attention maps differ in length')
    canvas = Image.new('RGB', (max(1, len(tokens)) * tile, tile + label_height), 'white')
    draw = ImageDraw.Draw(canvas)
    font = _font(14)
    for index, (values, token) in enumerate(zip(maps, tokens)):
        x = index * tile
        panel = _display_map(values, tile).convert('RGB')
        canvas.paste(panel, (x, label_height))
        label = token.replace('▁', '_').replace('</w>', '')
        draw.text((x + 4, 4), f'{index}: {label[:13]}', fill='black', font=font)
        if index in changed:
            draw.rectangle((x, label_height, x + tile - 1, label_height + tile - 1),
                           outline='#d53b2a', width=3)
    return canvas


def _changed_phrase_diagnostic(case_dir, source, source_maps, target_maps,
                               source_tokens, target_tokens, changed):
    """Compare raw attention for the replaced phrase without shared tokens."""
    import numpy as np
    from PIL import Image, ImageDraw

    source_indices = sorted({i for i, _ in changed if i is not None})
    target_indices = sorted({j for _, j in changed if j is not None})
    shape = source_maps.shape[-2:]
    source_phrase = (source_maps[source_indices].mean(axis=0) if source_indices
                     else np.zeros(shape, dtype=np.float32))
    target_phrase = (target_maps[target_indices].mean(axis=0) if target_indices
                     else np.zeros(shape, dtype=np.float32))
    absolute = np.abs(target_phrase - source_phrase)
    signed = target_phrase - source_phrase
    shared_white = max(float(np.quantile(np.stack([source_phrase, target_phrase]), 0.99)),
                       1e-12)
    difference_white = max(float(np.quantile(absolute, 0.99)), 1e-12)
    baseline = max(float(np.mean((source_phrase + target_phrase) / 2)), 1e-12)
    cosine = float(np.sum(source_phrase * target_phrase) /
                   max(float(np.linalg.norm(source_phrase) * np.linalg.norm(target_phrase)),
                       1e-12))
    metrics = {
        'source_changed_tokens': [source_tokens[i] for i in source_indices],
        'target_changed_tokens': [target_tokens[j] for j in target_indices],
        'mean_absolute_difference': float(absolute.mean()),
        'relative_mean_absolute_difference': float(absolute.mean() / baseline),
        'cosine_similarity': cosine,
        'source_target_shared_white': shared_white,
        'absolute_difference_white': difference_white,
        'note': 'Changed-token phrase means on the same source image; no target image was generated.',
    }
    (case_dir / 'changed_phrase_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')

    tile, top, footer = 220, 83, 47
    canvas = Image.new('RGB', (5 * tile, top + tile + footer), 'white')
    draw = ImageDraw.Draw(canvas)
    font = _font(15)
    draw.text((8, 5), 'Changed phrase only | source and target attention share one brightness scale',
              fill='black', font=font)
    draw.text((8, 28), f'Source: {" ".join(metrics["source_changed_tokens"])}   '
              f'Target: {" ".join(metrics["target_changed_tokens"])}',
              fill='black', font=font)
    draw.text((8, 52), f'Relative mean absolute difference: '
              f'{metrics["relative_mean_absolute_difference"]:.4f}   '
              f'cosine similarity: {cosine:.4f}', fill='black', font=font)
    labels = ['Original', 'Source phrase', 'Target phrase', '|Target - Source|',
              'Signed: brighter = target']
    panels = [source.resize((tile, tile), Image.Resampling.LANCZOS),
              _display_map(source_phrase / shared_white, tile, binary=True).convert('RGB'),
              _display_map(target_phrase / shared_white, tile, binary=True).convert('RGB'),
              _display_map(absolute / difference_white, tile, binary=True).convert('RGB')]
    signed_rgb = np.zeros((*shape, 3), dtype=np.uint8)
    signed_rgb[..., 0] = (np.clip(signed / difference_white, 0, 1) * 255).astype(np.uint8)
    signed_rgb[..., 2] = (np.clip(-signed / difference_white, 0, 1) * 255).astype(np.uint8)
    panels.append(Image.fromarray(signed_rgb, 'RGB').resize((tile, tile), Image.Resampling.NEAREST))
    for index, (label, panel) in enumerate(zip(labels, panels)):
        x = index * tile
        draw.text((x + 5, top - 23), label, fill='black', font=font)
        canvas.paste(panel, (x, top))
    draw.text((8, top + tile + 8),
              'Red = more target attention; blue = more source attention. Difference has its own scale.',
              fill='black', font=font)
    canvas.save(case_dir / 'changed_phrase_difference.png')


def render_case(case_dir: Path, quantile=None):
    """Save source and target strips and one Figure-5-style overview."""
    import numpy as np
    from PIL import Image, ImageDraw
    case_dir = Path(case_dir)
    metadata = json.loads((case_dir / 'metadata.json').read_text())
    with np.load(case_dir / 'attention_maps.npz') as arrays:
        source_maps = arrays['source']
        target_maps = arrays['target']
        difference = arrays['difference']
        mask = arrays['mask']
    source = Image.open(case_dir / 'original.png').convert('RGB')
    suffix = ''
    if quantile is not None:
        if not 0 < quantile < 1:
            raise ValueError('quantile must lie in (0, 1)')
        mask = (difference > np.quantile(difference.flatten(), quantile)).astype(np.float32)
        suffix = f'_q{quantile:.2f}'.replace('.', '')
        Image.fromarray((mask * 255).astype(np.uint8), 'L').save(
            case_dir / f'mask_grid{suffix}.png')
        Image.fromarray((mask * 255).astype(np.uint8), 'L').resize(
            source.size, Image.Resampling.NEAREST).save(case_dir / f'mask{suffix}.png')
    source_tokens = metadata['source_tokens']
    target_tokens = metadata['target_tokens']
    changed = metadata['changed_token_pairs']
    source_changed = {i for i, _ in changed if i is not None}
    target_changed = {j for _, j in changed if j is not None}
    tile, label_height, header, left = 112, 25, 93, 238
    source_row = _token_row(source_maps, source_tokens, source_changed, tile, label_height)
    target_row = _token_row(target_maps, target_tokens, target_changed, tile, label_height)
    source_row.save(case_dir / 'source_prompt_attention_strip.png')
    target_row.save(case_dir / 'target_prompt_attention_strip.png')
    _changed_phrase_diagnostic(case_dir, source, source_maps, target_maps,
                               source_tokens, target_tokens, changed)

    row_height = tile + label_height
    tokens_width = max(source_row.width, target_row.width)
    right = 2 * tile + 12
    width = left + tokens_width + right + 24
    height = header + 2 * row_height + 35
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    font = _font(15)
    draw.text((8, 6), f'Source: {metadata["source_prompt"]}', fill='black', font=font)
    draw.text((8, 31), f'Target: {metadata["target_prompt"]}', fill='black', font=font)
    draw.text((8, 56), 'Same source image in both passes. Per-token display contrast: spatial p10–p99.',
              fill='black', font=font)
    canvas.paste(source.resize((220, 220), Image.Resampling.LANCZOS), (8, header + 20))
    draw.text((8, header), 'Original', fill='black', font=font)
    canvas.paste(source_row, (left, header))
    canvas.paste(target_row, (left, header + row_height))
    draw.text((left + 4, header - 20), 'Source-prompt tokens', fill='black', font=font)
    draw.text((left + 4, header + row_height - 20), 'Target-prompt tokens',
              fill='black', font=font)
    dx = left + tokens_width + 8
    draw.text((dx, header - 20), 'Difference D', fill='black', font=font)
    mask_label = f'Mask M (q={quantile:g})' if quantile is not None else 'Mask M'
    draw.text((dx + tile + 6, header - 20), mask_label, fill='black', font=font)
    canvas.paste(_display_map(difference, tile).convert('RGB'), (dx, header + label_height))
    canvas.paste(_display_map(mask, tile, binary=True).convert('RGB'),
                 (dx + tile + 6, header + label_height))
    draw.text((8, height - 24), 'Red border = changed T5 token. Brightness is for display; raw maps are in attention_maps.npz.',
              fill='black', font=font)
    output = case_dir / f'figure5_attention{suffix}.png'
    canvas.save(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results'),
                        help='A case directory or any parent of saved cases (default: results)')
    parser.add_argument('--quantile', type=float,
                        help='Rethreshold saved difference maps and write separately named mask/figure files')
    args = parser.parse_args()
    cases = ([args.input] if (args.input / 'attention_maps.npz').is_file()
             else sorted(path.parent for path in args.input.rglob('attention_maps.npz'))
             if args.input.is_dir() else [])
    if not cases:
        parser.error(f'No attention_maps.npz found under {args.input}. '
                     'Check the probe --output directory, or run '
                     'bash scripts/run_imba_mln_masks_1m.sh --case-index 0 first.')
    if args.quantile is not None and not 0 < args.quantile < 1:
        parser.error('--quantile must lie in (0, 1)')
    for case in cases:
        print(f'Saved {render_case(case, args.quantile)}')


if __name__ == '__main__':
    main()
