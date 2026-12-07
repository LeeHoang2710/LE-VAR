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


def render_case(case_dir: Path):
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
    draw.text((dx + tile + 6, header - 20), 'Mask M', fill='black', font=font)
    canvas.paste(_display_map(difference, tile).convert('RGB'), (dx, header + label_height))
    canvas.paste(_display_map(mask, tile, binary=True).convert('RGB'),
                 (dx + tile + 6, header + label_height))
    draw.text((8, height - 24), 'Red border = changed T5 token. Brightness is for display; raw maps are in attention_maps.npz.',
              fill='black', font=font)
    output = case_dir / 'figure5_attention.png'
    canvas.save(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results'),
                        help='A case directory or any parent of saved cases (default: results)')
    args = parser.parse_args()
    cases = ([args.input] if (args.input / 'attention_maps.npz').is_file()
             else sorted(path.parent for path in args.input.rglob('attention_maps.npz'))
             if args.input.is_dir() else [])
    if not cases:
        parser.error(f'No attention_maps.npz found under {args.input}. '
                     'Check the probe --output directory, or run '
                     'bash scripts/run_imba_mln_masks_1m.sh --case-index 0 first.')
    for case in cases:
        print(f'Saved {render_case(case)}')


if __name__ == '__main__':
    main()
