"""Run LE-VAR on records already included in datasets/final_dataset_IMBA."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image, ImageDraw, ImageFont

from infinity.models.levar import edit_image, load_image_and_mask, load_imba_record
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
from tools.run_infinity import encode_prompt, load_infinity, load_tokenizer, load_visual_tokenizer


MODEL_CONFIGS = {
    'infinity_2b': dict(depth=32, embed_dim=2048, num_heads=16, drop_path_rate=0.1, mlp_ratio=4, block_chunks=8),
    'infinity_layer12': dict(depth=12, embed_dim=768, num_heads=8, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4),
    'infinity_layer16': dict(depth=16, embed_dim=1152, num_heads=12, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4),
    'infinity_layer24': dict(depth=24, embed_dim=1536, num_heads=16, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4),
    'infinity_layer32': dict(depth=32, embed_dim=2080, num_heads=20, drop_path_rate=0.1, mlp_ratio=4, block_chunks=4),
}


def _wrap_text(draw, text, font, max_width):
    lines = []
    line = ''
    for word in text.split():
        candidate = f'{line} {word}'.strip()
        if line and draw.textbbox((0, 0), candidate, font=font)[2] > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line] if line else ['']


def save_comparison(source: Image.Image, edited: Image.Image, target_prompt: str, output: Path):
    """Export the original image, target prompt, and edited image in one PNG."""
    if source.size != edited.size:
        raise ValueError('Source and edited images must have the same size')
    width, height = edited.size
    margin = max(16, width // 40)
    gap = margin
    font_size = max(18, min(32, width // 28))
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', font_size)
    except OSError:
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()
    canvas_width = width * 2 + gap + margin * 2
    measure = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    lines = _wrap_text(measure, f'Target prompt: {target_prompt}', font, canvas_width - margin * 2)
    line_height = measure.textbbox((0, 0), 'Ag', font=font)[3] + max(6, font_size // 5)
    header_height = margin * 3 + line_height * (len(lines) + 1)
    canvas = Image.new('RGB', (canvas_width, header_height + height + margin), '#f5f5f5')
    draw = ImageDraw.Draw(canvas)
    for line_number, line in enumerate(lines):
        draw.text((margin, margin + line_number * line_height), line, font=font, fill='#161616')
    heading_y = margin * 2 + len(lines) * line_height
    draw.text((margin, heading_y), 'Original', font=font, fill='#454545')
    draw.text((margin + width + gap, heading_y), 'Edited', font=font, fill='#454545')
    canvas.paste(source.convert('RGB'), (margin, header_height))
    canvas.paste(edited.convert('RGB'), (margin + width + gap, header_height))
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description='Localized Infinity editing of an IMBA benchmark record')
    parser.add_argument('--dataset', type=Path, default=Path('datasets/final_dataset_IMBA'))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--index', type=int, help='Zero-based data.json record index (0 through 103)')
    selection.add_argument('--all', action='store_true', help='Run a range of records from data.json')
    parser.add_argument('--output', type=Path, required=True, help='PNG path for one index; directory when using --all')
    parser.add_argument('--start', type=int, default=0, help='First zero-based record index for --all')
    parser.add_argument('--limit', type=int, default=None, help='Number of records to run with --all')
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--vae-path', type=Path, required=True)
    parser.add_argument('--t5-path', type=Path, required=True)
    parser.add_argument('--model-type', choices=MODEL_CONFIGS, default='infinity_2b')
    parser.add_argument('--pn', choices=['0.06M', '0.25M', '0.60M', '1M'], default='1M')
    parser.add_argument('--ratio', type=float, default=1.0, help='Infinity h/w schedule key')
    parser.add_argument('--vae-type', type=int, default=32)
    parser.add_argument('--patchify', action='store_true')
    parser.add_argument('--expansion', type=float, default=0.05, help='Fraction of token grid width to expand the edit zone')
    parser.add_argument('--top-p', type=float, default=0.97)
    parser.add_argument('--top-k', type=int, default=900)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--first-scale', choices=['source', 'edit'], default='edit',
                        help="Use prompt-driven R1' (edit) or source R1 at the global first scale")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('Infinity inference requires a CUDA GPU and FlashAttention')
    if args.temperature <= 0 or args.expansion < 0:
        parser.error('temperature must be positive and expansion nonnegative')

    if args.limit is not None and (not args.all or args.limit <= 0):
        parser.error('--limit requires --all and a positive number')
    if args.start and not args.all:
        parser.error('--start requires --all')
    num_records = len(json.loads((args.dataset / 'data.json').read_text()))
    if args.index is not None and not 0 <= args.index < num_records:
        parser.error(f'--index must be between 0 and {num_records - 1}')
    if not 0 <= args.start < num_records:
        parser.error(f'--start must be between 0 and {num_records - 1}')
    schedule = dynamic_resolution_h_w[args.ratio][args.pn]['scales']
    schedule = [(1, height, width) for _, height, width in schedule]
    vae_args = argparse.Namespace(vae_type=args.vae_type, vae_path=str(args.vae_path), apply_spatial_patchify=int(args.patchify))
    tokenizer, text_encoder = load_tokenizer(t5_path=str(args.t5_path))
    vae = load_visual_tokenizer(vae_args).eval()
    model = load_infinity(
        rope2d_each_sa_layer=1, rope2d_normalized_by_hw=2,
        use_scale_schedule_embedding=0, pn=args.pn, use_bit_label=1,
        add_lvl_embeding_only_first_block=1, model_path=str(args.model_path),
        scale_schedule=None, vae=vae, device='cuda', model_kwargs=MODEL_CONFIGS[args.model_type],
        text_channels=2048, apply_spatial_patchify=int(args.patchify), use_flex_attn=False, bf16=True,
    ).eval()
    patch = vae.args.patch_size
    spatial_factor = 2 if args.patchify else 1
    final_h = schedule[-1][1] * patch * spatial_factor
    final_w = schedule[-1][2] * patch * spatial_factor
    null_text = encode_prompt(tokenizer, text_encoder, '')
    from torchvision.transforms.functional import to_pil_image
    indices = range(args.start, min(num_records, args.start + (args.limit or num_records))) if args.all else [args.index]
    for index in indices:
        record = load_imba_record(args.dataset, index)
        image, mask = load_image_and_mask(record, final_h, final_w, torch.device('cuda'))
        edit_text = encode_prompt(tokenizer, text_encoder, record.prompt)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            result, _ = edit_image(
                model, vae, image, mask, schedule, null_text, edit_text,
                retain_object=record.retain_object, expansion=args.expansion,
                top_k=args.top_k, top_p=args.top_p, temperature=args.temperature, seed=args.seed + index,
                first_scale=args.first_scale,
            )
        output = args.output / f'{index:03d}_{record.image.stem}.png' if args.all else args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        pixels = result[0].float().add(1).div(2).clamp(0, 1)
        edited_image = to_pil_image(pixels.cpu())
        source_pixels = image[0].float().add(1).div(2).clamp(0, 1)
        source_image = to_pil_image(source_pixels.cpu())
        save_comparison(source_image, edited_image, record.prompt, output)
        print(f'Saved {output} | Target prompt: {record.prompt}')


if __name__ == '__main__':
    main()
