"""Encode official CPAM SD1.5 or SDXL pairs into Infinity's 13 VAE scales."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=('sd15', 'sdxl'), default='sd15')
    parser.add_argument('--cpam-output', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=None,
                        help='Defaults to <cpam-output>/reencoded')
    parser.add_argument('--dataset', type=Path, default=Path('datasets/final_dataset_IMBA'))
    parser.add_argument('--vae-path', type=Path,
                        default=Path('weights/infinity_vae_d32reg.pth'))
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--chunk-size', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.cpam_output is None:
        args.cpam_output = Path(f'results/official_cpam_{args.version}_imba')
    if args.output is None:
        args.output = args.cpam_output / 'reencoded'

    records_path = args.dataset / 'data.json'
    if not records_path.is_file():
        parser.error(f'Missing IMBA data: {records_path}')
    records = json.loads(records_path.read_text())
    if args.start < 0 or args.start >= len(records):
        parser.error('--start is outside the dataset')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.chunk_size <= 0:
        parser.error('--chunk-size must be positive')
    indices = list(range(args.start, min(len(records), args.start + (args.limit or len(records)))))
    print(f'Infinity VAE 1M: {len(indices)} CPAM pairs, 13 scales each', flush=True)
    if args.dry_run:
        print('Indices:', indices)
        return
    if not args.vae_path.is_file():
        parser.error(f'Missing Infinity VAE weights: {args.vae_path}')

    import numpy as np
    import torch
    from PIL import Image
    from infinity.models.bsq_vae.vae import vae_model
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
    from reencode_scale_trajectory import save_reencoded_scales

    if not torch.cuda.is_available():
        parser.error('Infinity VAE 1M re-encoding requires a CUDA GPU')
    schedule = [(1, h, w) for _, h, w in dynamic_resolution_h_w[1.0]['1M']['scales']]
    image_size = schedule[-1][1] * 16
    if len(schedule) != 13 or image_size != 1024:
        raise RuntimeError('Expected the square Infinity 1M schedule with 13 scales')
    vae = vae_model(str(args.vae_path), 'dynamic', 32, 2 ** 32,
                    patch_size=16, encoder_ch_mult=[1, 2, 4, 4, 4],
                    decoder_ch_mult=[1, 2, 4, 4, 4], test_mode=True).to('cuda').eval()

    def load_pair_image(path: Path):
        with Image.open(path) as opened:
            image = opened.convert('RGB')
        expected_size = (1024, 1024) if args.version == 'sdxl' else (512, 512)
        if image.size != expected_size:
            raise ValueError(f'Expected a {expected_size} CPAM image at {path}, got {image.size}')
        # SDXL already matches Infinity's 1M canvas; only SD1.5 needs upsampling.
        if image.size != (image_size, image_size):
            image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
        return pixels.float().div(127.5).sub(1).unsqueeze(0).to('cuda')

    def load_given_mask(path: Path):
        with Image.open(path) as opened:
            pixels = np.asarray(opened)
        # Match CPAM's read_mask channel choice before showing the user mask.
        if pixels.ndim == 3:
            pixels = pixels[..., 1 if pixels.shape[-1] > 3 else 0]
        binary = Image.fromarray((pixels > 0).astype(np.uint8) * 255)
        return binary.resize((image_size, image_size), Image.Resampling.NEAREST)

    for chunk_start in range(0, len(indices), args.chunk_size):
        chunk = indices[chunk_start:chunk_start + args.chunk_size]
        print(f'Re-encode chunk {chunk_start // args.chunk_size + 1}: '
              f'cases {chunk[0]}–{chunk[-1]}', flush=True)
        for index in chunk:
            stem = Path(records[index]['img_name']).stem
            case_name = f'{index:03d}_{stem}'
            cpam_dir = args.cpam_output / 'cases' / case_name
            source_path = cpam_dir / f'source_{args.version}.png'
            target_path = cpam_dir / f'target_{args.version}.png'
            cpam_marker = cpam_dir / 'cpam_complete.json'
            output_dir = args.output / case_name
            marker = output_dir / 'reencode_complete.json'
            if args.resume and marker.is_file() and (output_dir / 'reencoded_scales.png').is_file():
                print(f'  [{index + 1}/{len(records)}] skipped', flush=True)
                continue
            for path in (source_path, target_path, cpam_marker):
                if not path.is_file():
                    raise FileNotFoundError(f'Case {index}: missing CPAM output {path}')
            cpam_metadata = json.loads(cpam_marker.read_text())
            if cpam_metadata.get('cpam_version') != args.version:
                raise ValueError(f'Case {index}: CPAM version mismatch in {cpam_marker}')
            mask_stem = records[index].get('alter_mask') or stem
            mask_path = args.dataset / 'masks' / f'{mask_stem}.png'
            if not mask_path.is_file():
                raise FileNotFoundError(f'Case {index}: missing given mask {mask_path}')
            source, target = load_pair_image(source_path), load_pair_image(target_path)
            given_mask = load_given_mask(mask_path)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                save_reencoded_scales(
                    vae, source, target, schedule, output_dir,
                    prompt=records[index]['target_text'], given_mask=given_mask,
                    case_label=f'IMBA {index:03d}',
                    method_label='CPAM-SDXL' if args.version == 'sdxl' else 'CPAM-SD1.5',
                )
            tmp = marker.with_suffix('.json.tmp')
            tmp.write_text(json.dumps({
                'index': index, 'cpam_source': str(source_path),
                'cpam_target': str(target_path),
                'given_mask': str(mask_path), 'prompt': records[index]['target_text'],
                'cpam_version': args.version,
                'preprocessing': ('Both 512x512 CPAM images resized bicubic to 1024x1024'
                                  if args.version == 'sd15' else 'Both 1024x1024 images used directly'),
                'vae_checkpoint': str(args.vae_path),
                'sheet': str(output_dir / 'reencoded_scales.png'),
            }, indent=2))
            tmp.replace(marker)
            print(f'  [{index + 1}/{len(records)}] saved '
                  f'{output_dir / "reencoded_scales.png"}', flush=True)


if __name__ == '__main__':
    main()
