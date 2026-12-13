"""Run the official CPAM SD1.5 or SDXL editor on IMBA, saving raw pairs.

Chunks of eight are a progress/resume unit. Each case runs sequentially because
the released CPAM attention controller does not support image batch size eight.
"""

import argparse
import gc
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpam-root', type=Path, default=Path('../CPAM'))
    parser.add_argument('--version', choices=('sd15', 'sdxl'), default='sd15')
    parser.add_argument('--dataset', type=Path, default=Path('datasets/final_dataset_IMBA'))
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--model-path', default=None,
                        help='Diffusers checkpoint; default is official CPAM setting')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--chunk-size', type=int, default=8)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--debug-grid', action='store_true',
                        help='Also save the official expanded/fixed/mask comparison grid')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(f'results/official_cpam_{args.version}_imba')

    cpam_root = args.cpam_root.resolve()
    if not (cpam_root / 'cpam_script' / 'pipeline.py').is_file():
        parser.error(f'Missing official CPAM checkout: {cpam_root}')
    records_path = args.dataset / 'data.json'
    if not records_path.is_file():
        parser.error(f'Missing IMBA data: {records_path}')
    records = json.loads(records_path.read_text())
    if args.start < 0 or args.start >= len(records):
        parser.error('--start is outside the dataset')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')
    if args.chunk_size <= 0 or args.steps <= 0:
        parser.error('--chunk-size and --steps must be positive')
    indices = list(range(args.start, min(len(records), args.start + (args.limit or len(records)))))
    for index in indices:
        record = records[index]
        stem = record.get('alter_mask') or Path(record['img_name']).stem
        image_path = args.dataset / 'images' / record['img_name']
        mask_path = args.dataset / 'masks' / f'{stem}.png'
        if not image_path.is_file() or not mask_path.is_file():
            parser.error(f'Case {index} is missing {image_path} or {mask_path}')
    print(f'Official CPAM {args.version}: {len(indices)} cases in chunks of {args.chunk_size}; '
          'GPU image batch size = 1', flush=True)
    if args.dry_run:
        print('Indices:', indices)
        return

    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_pil_image

    if not torch.cuda.is_available():
        parser.error(f'Official CPAM {args.version} requires a CUDA GPU')
    sys.path.insert(0, str(cpam_root))
    from cpam_script import CPAMConfig, CPAMEditor

    class AuditedCPAMEditor(CPAMEditor):
        def _save_result(self, images_expand, images_fixed, source_mask,
                         target_mask, editor_expand, output_path, save_grid):
            super()._save_result(images_expand, images_fixed, source_mask,
                                 target_mask, editor_expand, output_path, save_grid)
            if args.debug_grid and not save_grid:
                grid_path = Path(output_path).with_name('cpam_debug_grid.png')
                super()._save_result(images_expand, images_fixed, source_mask,
                                     target_mask, editor_expand, grid_path, True)

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / 'run_settings.json'
    settings = {
        'cpam_root': str(cpam_root), 'dataset': str(args.dataset.resolve()),
        'model_path': args.model_path, 'steps': args.steps, 'seed': args.seed,
        'version': args.version, 'guidance_scale': 7.5, 'mask_scale': 0.1,
        'meaning_of_chunk_size': 'progress and resume grouping; cases execute sequentially',
    }
    if args.version == 'sdxl':
        settings['dtype'] = 'float16'
    if manifest.is_file() and json.loads(manifest.read_text()) != settings:
        parser.error(f'{manifest} has different model or edit settings')
    manifest.write_text(json.dumps(settings, indent=2))
    editor = AuditedCPAMEditor(CPAMConfig(
        version=args.version, model_path=args.model_path, device='cuda',
        dtype='float16' if args.version == 'sdxl' else 'float32',
        steps=args.steps, guidance_scale=7.5, mask_scale=0.1,
    ))
    for chunk_start in range(0, len(indices), args.chunk_size):
        chunk = indices[chunk_start:chunk_start + args.chunk_size]
        print(f'Chunk {chunk_start // args.chunk_size + 1}: cases {chunk[0]}–{chunk[-1]}',
              flush=True)
        for index in chunk:
            record = records[index]
            image_path = args.dataset / 'images' / record['img_name']
            mask_stem = record.get('alter_mask') or Path(record['img_name']).stem
            mask_path = args.dataset / 'masks' / f'{mask_stem}.png'
            case_dir = args.output / 'cases' / f'{index:03d}_{Path(record["img_name"]).stem}'
            source_path = case_dir / f'source_{args.version}.png'
            target_path = case_dir / f'target_{args.version}.png'
            grid_path = case_dir / 'cpam_debug_grid.png'
            marker = case_dir / 'cpam_complete.json'
            if (args.resume and marker.is_file() and source_path.is_file()
                    and target_path.is_file() and (not args.debug_grid or grid_path.is_file())):
                print(f'  [{index + 1}/{len(records)}] skipped', flush=True)
                continue
            case_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(args.seed + index)
            if args.version == 'sd15':
                source_tensor = editor._prepare_source_image(image_path)
                source_pixels = source_tensor[0].detach().float().add(1).div(2).clamp(0, 1)
                to_pil_image(source_pixels.cpu()).save(source_path)
                del source_pixels, source_tensor
            else:
                # Match CPAM's SDXL preprocessing exactly (PIL RGB resize).
                editor._prepare_source_image(image_path).save(source_path)
            old_step, old_layer = editor.config.step_query, editor.config.layer_query
            editor.config.step_query = 3 if record.get('retain_object') else 100
            editor.config.layer_query = (54 if args.version == 'sdxl' else 7) if record.get('retain_object') else 100
            try:
                # Follow the released per-record editing path, with the raw
                # edited image saved instead of the debug grid.
                editor.edit_image(image_path, mask_path, record['target_text'],
                                  target_path, object_type=record.get('object', 'object'),
                                  save_grid=False)
            finally:
                editor.config.step_query, editor.config.layer_query = old_step, old_layer
            with Image.open(target_path) as target_image:
                expected_size = (1024, 1024) if args.version == 'sdxl' else (512, 512)
                if target_image.size != expected_size:
                    raise RuntimeError(f'CPAM target has unexpected size: {target_image.size}')
            metadata = {
                'index': index, 'image': str(image_path), 'mask': str(mask_path),
                'prompt': record['target_text'], 'object': record.get('object'),
                'retain_object': bool(record.get('retain_object')),
                'source': str(source_path), 'target': str(target_path),
                'cpam_version': args.version, 'seed': args.seed + index,
            }
            if args.debug_grid:
                metadata['debug_grid'] = str(grid_path)
            tmp = marker.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(metadata, indent=2))
            tmp.replace(marker)
            print(f'  [{index + 1}/{len(records)}] saved {target_path}', flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
