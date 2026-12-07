"""Render aligned T5 word attention and its difference mask."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _gray(values, size, white):
    scaled = np.clip(np.asarray(values, dtype=np.float32) / max(white, 1e-12), 0, 1)
    return Image.fromarray((scaled * 255).astype(np.uint8), 'L').resize(
        (size, size), Image.Resampling.NEAREST).convert('RGB')


def render_word_figure(image, source_maps, target_maps, difference, mask,
                       source_labels, target_labels, source_prompt, target_prompt,
                       output, quantile=0.80):
    """Use one brightness scale for both prompts; give D its own display scale."""
    tile, left, header, row_height = 150, 240, 110, 190
    count = max(len(source_maps), len(target_maps))
    canvas = Image.new('RGB', (left + (count + 2) * tile + 16,
                               header + 2 * row_height + 20), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 6), f'Source: {source_prompt}', fill='black', font=font)
    draw.text((8, 34), f'Target: {target_prompt}', fill='black', font=font)
    draw.text((8, 62), f'Infinity T5 words | shared attention scale | D display p99.5 | q={quantile:g}',
              fill='black', font=font)
    canvas.paste(image.resize((220, 220), Image.Resampling.LANCZOS), (8, header + 45))
    draw.text((8, header + 18), 'Source image', fill='black', font=font)
    attention_white = max(float(np.quantile(np.concatenate(
        [source_maps.ravel(), target_maps.ravel()]), 0.995)), 1e-12)
    for row, (maps, labels, title) in enumerate([
        (source_maps, source_labels, 'Source attention'),
        (target_maps, target_labels, 'Target attention'),
    ]):
        y = header + row * row_height
        draw.text((left, y), title, fill='black', font=font)
        for index, values in enumerate(maps):
            x = left + index * tile
            draw.text((x + 4, y + 25), labels[index][:18], fill='black', font=font)
            canvas.paste(_gray(values, tile, attention_white), (x, y + 48))
    dx = left + count * tile
    draw.text((dx + 4, header), 'Difference D', fill='black', font=font)
    difference_white = max(float(np.quantile(difference, 0.995)), 1e-12)
    canvas.paste(_gray(difference, tile, difference_white), (dx, header + 48))
    draw.text((dx + tile + 4, header), 'Mask M', fill='black', font=font)
    canvas.paste(_gray(mask, tile, 1.0), (dx + tile, header + 48))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
