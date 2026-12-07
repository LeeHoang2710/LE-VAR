"""Reproduce MLN Figure 5's mask with the pinned official Switti implementation.

The two attention passes and thresholding call MLN.edit_mask unchanged. This
script only captures intermediate maps and renders them for inspection.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / 'third_party/mln'
SOURCE_IMAGE = Path(__file__).resolve().parent / 'data/pie_000000000087.jpg'
SOURCE_SHA256 = 'c4a4c872fd704df781592bca884d1154cb23a788296fe33f0f3e322a67d5adf7'
UPSTREAM_COMMIT = '3824c2121f20ddf68ce0292f2f53a09872bc0a06'


def preflight(image_path, expected_sha256=None):
    if not (UPSTREAM / 'methods/mln.py').is_file():
        raise RuntimeError('MLN submodule missing: git submodule update --init third_party/mln')
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    expected = expected_sha256 or (SOURCE_SHA256 if image_path == SOURCE_IMAGE else None)
    if expected is not None and digest != expected:
        raise ValueError(f'Source image checksum mismatch for {image_path}: {digest}')
    upstream_commit = subprocess.check_output(
        ['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if upstream_commit != UPSTREAM_COMMIT:
        raise ValueError(f'MLN checkout is {upstream_commit}, expected {UPSTREAM_COMMIT}')
    return dict(image=str(image_path), sha256=digest, mln_commit=upstream_commit)


def _gray(values, tile, white):
    import numpy as np
    from PIL import Image
    scaled = np.clip(np.asarray(values, dtype=np.float32) / max(white, 1e-12), 0, 1)
    return Image.fromarray((scaled * 255).astype(np.uint8), 'L').resize(
        (tile, tile), Image.Resampling.NEAREST).convert('RGB')


def render(image, target_maps, source_maps, difference, mask, source_labels,
           target_labels, source_prompt, target_prompt, output,
           caption='Official MLN / Switti mask; both attention rows use one grayscale scale',
           image_label='PIE-Bench source', difference_white=1.0):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    tile, original_width, header, row_height = 150, 240, 110, 190
    columns = max(len(source_maps), len(target_maps))
    width = original_width + (columns + 2) * tile + 16
    height = header + 2 * row_height + 20
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((8, 6), f'Source: {source_prompt}', fill='black', font=font)
    draw.text((8, 34), f'Target: {target_prompt}', fill='black', font=font)
    draw.text((8, 62), caption, fill='black', font=font)
    canvas.paste(image.resize((220, 220), Image.Resampling.LANCZOS), (8, header + 45))
    draw.text((8, header + 18), image_label, fill='black', font=font)
    common_white = max(float(np.quantile(np.concatenate(
        [source_maps.ravel(), target_maps.ravel()]), 0.995)), 1e-12)
    for row, (maps, labels, name) in enumerate([
        (source_maps, source_labels, 'Source attention'),
        (target_maps, target_labels, 'Target attention'),
    ]):
        y = header + row * row_height
        draw.text((original_width, y), name, fill='black', font=font)
        for index, values in enumerate(maps):
            x = original_width + index * tile
            draw.text((x + 4, y + 25), labels[index][:18], fill='black', font=font)
            canvas.paste(_gray(values, tile, common_white), (x, y + 48))
    x = original_width + columns * tile
    draw.text((x + 4, header), 'Difference D', fill='black', font=font)
    canvas.paste(_gray(difference, tile, difference_white), (x, header + 48))
    x += tile
    draw.text((x + 4, header), 'Mask M', fill='black', font=font)
    canvas.paste(_gray(mask, tile, 1.0), (x, header + 48))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def run(args, editor=None):
    if sys.platform == 'darwin':
        raise RuntimeError('Official MLN requires CUDA; run this experiment on a Linux CUDA GPU.')
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('PyTorch missing; run experiments/mln_figure5/setup_switti.sh first.') from exc
    if not torch.cuda.is_available():
        raise RuntimeError('Official MLN hardcodes CUDA; run this experiment on a CUDA GPU.')
    import cv2
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(UPSTREAM))
    from methods.mln import MLN
    from methods.switti_backbone import STOPWORDS

    info = preflight(args.input, getattr(args, 'expected_sha256', None))
    bgr = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Cannot read {args.input}')
    height, width = bgr.shape[:2]
    side = min(height, width)
    bgr = bgr[(height - side) // 2:(height - side) // 2 + side,
              (width - side) // 2:(width - side) // 2 + side]
    interp = cv2.INTER_CUBIC if args.resolution > side else cv2.INTER_AREA
    rgb = cv2.cvtColor(cv2.resize(bgr, (args.resolution, args.resolution),
                                   interpolation=interp), cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).float().permute(2, 0, 1)[None] / 127.5 - 1
    if editor is None:
        editor = MLN(args.resolution)
    switti = editor.s
    c_target = switti.encode_prompt(args.target, args.source)
    c_source = switti.encode_prompt(args.source, args.target)
    switti._encode(args.source)
    source_words = switti.words
    if source_words is None:
        raise ValueError('Source prompt did not produce a word list for MLN')
    target_words = switti.clip[0].tokenizer.convert_ids_to_tokens(
        switti.clip[0].tokenizer([args.target])['input_ids'][0])
    selected_positions = [i for i, word in enumerate(source_words[1:])
                          if word not in STOPWORDS]
    source_labels = [source_words[i + 1] for i in selected_positions]
    target_labels = [target_words[i + 1] if i + 1 < len(target_words) else '?'
                     for i in selected_positions]
    captured = []
    original_word_attention = switti.word_attention

    def capture(*capture_args):
        value = original_word_attention(*capture_args)
        captured.append(value.detach().float().cpu().numpy())
        return value

    try:
        switti.word_attention = capture
        with torch.inference_mode():
            mask = editor.edit_mask(image.to('cuda', switti.dtype), c_source,
                                    c_target, args.source)
    finally:
        switti.word_attention = original_word_attention
    if len(captured) != 2:
        raise RuntimeError(f'Expected two attention passes; captured {len(captured)}')
    target_maps, source_maps = (item[:, 0] for item in captured)
    count = max(len(target_maps), len(source_maps))
    def pad(values):
        if len(values) == count:
            return values
        return np.concatenate([values, np.zeros((count - len(values), *values.shape[1:]),
                                                 dtype=values.dtype)], axis=0)
    raw_delta = np.abs(pad(source_maps) - pad(target_maps))
    raw_delta /= max(float(raw_delta.max()), 1e-12)
    difference = raw_delta.mean(axis=0)
    difference /= max(float(difference.max()), 1e-12)
    mask_array = mask.detach().float().cpu().numpy()[0, 0]
    predicted = (difference > np.quantile(difference, editor.p['q'])).astype(np.float32)
    mismatch_fraction = float(np.mean(predicted != mask_array))
    if mismatch_fraction > 0.001:
        raise RuntimeError('Captured-map threshold does not match official MLN.edit_mask '
                           f'(mismatch fraction {mismatch_fraction:.5g})')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'attention_maps.npz', source=source_maps,
                        target=target_maps, difference=difference, mask=mask_array)
    Image.fromarray((mask_array * 255).astype(np.uint8), 'L').save(output / 'mask_grid.png')
    render(Image.fromarray(rgb), target_maps, source_maps, difference, mask_array,
           source_labels, target_labels, args.source, args.target, output / 'figure5.png')
    info.update(resolution=args.resolution, source_prompt=args.source,
                target_prompt=args.target, source_words=source_labels,
                target_words=target_labels, q=editor.p['q'],
                selected_fraction=float(mask_array.mean()),
                captured_mask_mismatch_fraction=mismatch_fraction)
    (output / 'metadata.json').write_text(json.dumps(info, indent=2) + '\n')
    print(f'Saved {output / "figure5.png"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=SOURCE_IMAGE)
    parser.add_argument('--source', default='A jockey riding on a horse')
    parser.add_argument('--target', default='A jockey riding on a dragon')
    parser.add_argument('--resolution', type=int, choices=(512, 1024), default=512)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/mln_figure5')
    parser.add_argument('--check', action='store_true', help='Check data and pinned MLN code without loading weights')
    args = parser.parse_args()
    info = preflight(args.input)
    if args.check:
        print(json.dumps(info, indent=2))
        return
    run(args)


if __name__ == '__main__':
    main()
