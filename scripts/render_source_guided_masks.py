"""Compare raw attention masks with a clean source-object edit canvas.

Uses saved attention_maps.npz; no Infinity weights or GPU are needed.
Example: python scripts/render_source_guided_masks.py --input results
"""

import argparse
import json
import math
from pathlib import Path


def _cover_crop(image, height, width):
    from PIL import Image
    old_width, old_height = image.size
    if old_width / old_height <= width / height:
        resized_width = width
        resized_height = int(width / (old_width / old_height))
    else:
        resized_height = height
        resized_width = int((old_width / old_height) * height)
    image = image.resize((resized_width, resized_height), Image.Resampling.NEAREST)
    left = (resized_width - width) // 2
    top = (resized_height - height) // 2
    return image.crop((left, top, left + width, top + height))


def render_case(case_dir, dataset, quantile=0.80, margin=0.02):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    case_dir = Path(case_dir)
    metadata = json.loads((case_dir / 'metadata.json').read_text())
    records = json.loads((dataset / 'data.json').read_text())
    record = records[metadata['index']]
    if record['object'] != 'foreground':
        raise ValueError(f'{case_dir}: source-guided foreground mask requires object=foreground')
    stem = record.get('alter_mask') or Path(record['img_name']).stem
    mask_path = dataset / 'masks' / f'{stem}.png'
    original = Image.open(case_dir / 'original.png').convert('RGB')
    with np.load(case_dir / 'attention_maps.npz') as saved:
        difference = np.asarray(saved['difference'], dtype=np.float32)
    height, width = difference.shape
    source_mask = _cover_crop(Image.open(mask_path).convert('L'),
                              original.height, original.width)
    source_binary = Image.fromarray((np.asarray(source_mask) > 0).astype(np.uint8) * 255, 'L')
    source_grid = np.asarray(source_binary.resize((width, height), Image.Resampling.BOX)) > 127
    radius = math.ceil(margin * min(original.size))
    edit_canvas = (source_binary.filter(ImageFilter.MaxFilter(2 * radius + 1))
                   if radius else source_binary)
    source_image = Image.fromarray((source_grid * 255).astype(np.uint8), 'L')
    envelope = np.asarray(edit_canvas.resize((width, height), Image.Resampling.BOX)) > 127
    raw = difference > np.quantile(difference.flatten(), quantile)

    suffix = f'_q{quantile:.2f}_m{margin:.2f}'.replace('.', '')
    for name, values in [('source_mask_grid', source_grid), ('envelope_grid', envelope),
                         ('raw_mask_grid', raw), ('edit_canvas_grid', envelope)]:
        Image.fromarray((values * 255).astype(np.uint8), 'L').save(
            case_dir / f'{name}{suffix}.png')
    edit_canvas.save(case_dir / f'edit_canvas{suffix}.png')
    red = Image.new('RGB', original.size, '#ef4434')
    overlay = Image.composite(Image.blend(original, red, 0.4), original, edit_canvas)
    overlay.save(case_dir / f'edit_canvas_overlay{suffix}.png')

    tile, label = 220, 28
    canvas = Image.new('RGB', (5 * tile, tile + label + 50), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 15)
    except OSError:
        font = ImageFont.load_default()
    draw.text((5, 4), f'Source edit canvas | q={quantile:g} raw diagnostic, margin={margin:g} of image width',
              fill='black', font=font)
    for i, (name, panel) in enumerate([
        ('Original', original),
        ('Source object', source_image),
        ('Raw difference mask', Image.fromarray((raw * 255).astype(np.uint8), 'L')),
        ('Clean edit canvas', edit_canvas),
        ('Canvas overlay', overlay),
    ]):
        x = i * tile
        draw.text((x + 5, 29), name, fill='black', font=font)
        canvas.paste(panel.convert('RGB').resize((tile, tile), Image.Resampling.NEAREST),
                     (x, label + 22))
    canvas.save(case_dir / f'edit_canvas_comparison{suffix}.png')
    stats = {
        'quantile': quantile, 'margin': margin,
        'source_fraction': float(source_grid.mean()),
        'raw_fraction': float(raw.mean()),
        'raw_outside_envelope_fraction': float((raw & ~envelope).sum() / max(raw.sum(), 1)),
        'edit_canvas_fraction': float(envelope.mean()),
        'description': 'Clean dilation of the supplied source object. Raw attention is diagnostic only. This is an edit canvas, not a predicted target silhouette.',
    }
    (case_dir / f'edit_canvas_metrics{suffix}.json').write_text(json.dumps(stats, indent=2) + '\n')
    return case_dir / f'edit_canvas_comparison{suffix}.png'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results'))
    parser.add_argument('--dataset', type=Path, default=Path('datasets/final_dataset_IMBA'))
    parser.add_argument('--quantile', type=float, default=0.80)
    parser.add_argument('--margin', type=float, default=0.02,
                        help='Source-object dilation as a fraction of image width')
    args = parser.parse_args()
    if not 0 < args.quantile < 1 or not 0 <= args.margin <= 0.5:
        parser.error('quantile must be in (0,1), margin must be in [0,0.5]')
    cases = ([args.input] if (args.input / 'attention_maps.npz').is_file()
             else sorted(path.parent for path in args.input.rglob('attention_maps.npz'))
             if args.input.is_dir() else [])
    if not cases:
        parser.error(f'No attention_maps.npz found under {args.input}')
    for case in cases:
        print(f'Saved {render_case(case, args.dataset, args.quantile, args.margin)}')


if __name__ == '__main__':
    main()
