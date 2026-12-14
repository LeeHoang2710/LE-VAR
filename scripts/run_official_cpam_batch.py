"""Run released CPAM-SDXL on multiple IMBA images in one GPU forward pass.

The released attention controller expects one image with three SDXL branches
(reference, unconditional, conditional). This runner gives each image its own
unchanged CPAM controller and streams attention one image at a time inside a
batched UNet pass. No extra process or second model copy is started.
"""

import argparse
import gc
import json
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpam-root', type=Path, default=Path('../CPAM'))
    parser.add_argument('--dataset', type=Path, default=Path('datasets/final_dataset_IMBA'))
    parser.add_argument('--output', type=Path, default=Path('results/official_cpam_sdxl_imba_batch'))
    parser.add_argument('--model-path', default=None)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--guidance-scale', type=float, default=7.5)
    parser.add_argument('--mask-scale', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=None,
                        help='Optional seed per fixed batch; upstream dataset mode has no seed')
    parser.add_argument('--debug-grid', action='store_true',
                        help='Save the expanded/fixed/mask grid for each case')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args()


def case_paths(output, index, record):
    case_dir = output / 'cases' / f'{index:03d}_{Path(record["img_name"]).stem}'
    return case_dir, case_dir / 'source_sdxl.png', case_dir / 'target_sdxl.png', case_dir / 'cpam_complete.json'


def complete(output, index, record, debug_grid):
    case_dir, source, target, marker = case_paths(output, index, record)
    return all(p.is_file() for p in (source, target, marker)) and (
        not debug_grid or (case_dir / 'cpam_debug_grid.png').is_file()
    )


class PerCaseAttention:
    """Select one original CPAM controller for a sliced attention call."""

    def __init__(self, controllers):
        self.controllers = controllers
        self.active_case = None
        self._num_att_layers = -1

    @property
    def num_att_layers(self):
        return self._num_att_layers

    @num_att_layers.setter
    def num_att_layers(self, count):
        self._num_att_layers = count
        for controller in self.controllers:
            controller.num_att_layers = count

    def __call__(self, *args, **kwargs):
        if self.active_case is None:
            raise RuntimeError('Attention case was not selected')
        return self.controllers[self.active_case](*args, **kwargs)


def branch_indices(case, batch_size, branches):
    """CPAM branch-major rows for one case: [ref, uncond, cond]."""
    return [branch * batch_size + case for branch in range(branches)]


def register_batched_attention(model, controllers, branches):
    """Install official CPAM attention, then stream its calls per image.

    UNet still receives B inversion images or 3B editing branches together.
    Only each attention matrix is computed for one image at a time, reducing
    peak memory and preserving the original controller's one-image semantics.
    """
    import torch
    from cpam_script.attention import register_attention_editor_diffusers

    batch_size = len(controllers)
    adapter = PerCaseAttention(controllers)
    register_attention_editor_diffusers(model, adapter)
    expected_rows = branches * batch_size
    device = next(model.unet.parameters()).device
    case_rows = [torch.tensor(branch_indices(case, batch_size, branches),
                              device=device, dtype=torch.long)
                 for case in range(batch_size)]

    for module in model.unet.modules():
        if module.__class__.__name__ != 'Attention':
            continue
        official_forward = module.forward

        def sliced_forward(x, encoder_hidden_states=None, attention_mask=None,
                           context=None, mask=None, _forward=official_forward):
            if x.shape[0] != expected_rows:
                raise RuntimeError(f'Expected {expected_rows} attention rows; got {x.shape[0]}')

            def select(value, rows):
                if value is None or not isinstance(value, torch.Tensor):
                    return value
                if value.shape[0] == expected_rows:
                    return value.index_select(0, rows)
                if value.shape[0] == 1:
                    return value
                raise RuntimeError(f'Unsupported CPAM attention input batch: {value.shape}')

            outputs = []
            for case, rows in enumerate(case_rows):
                adapter.active_case = case
                outputs.append(_forward(
                    x.index_select(0, rows),
                    encoder_hidden_states=select(encoder_hidden_states, rows),
                    attention_mask=select(attention_mask, rows),
                    context=select(context, rows), mask=select(mask, rows),
                ))
            adapter.active_case = None
            return torch.stack(outputs, dim=1).reshape(expected_rows, *outputs[0].shape[1:])

        module.forward = sliced_forward
    return adapter


def run_batch(editor, batch, args, batch_start):
    import torch
    from cpam_script.attention import (
        AttentionBase, CPAMSelfAttentionControlMask,
        CPAMSelfAttentionControlMaskExpand, expand_mask,
        get_ref_object_token_ids,
    )
    from cpam_script.image_utils import read_mask

    if args.seed is not None:
        torch.manual_seed(args.seed + batch_start)

    sources = []
    masks = []
    prompts = []
    for _, record in batch:
        stem = record.get('alter_mask') or Path(record['img_name']).stem
        image_path = args.dataset / 'images' / record['img_name']
        mask_path = args.dataset / 'masks' / f'{stem}.png'
        sources.append(editor._prepare_source_image(image_path))
        source_mask = read_mask(mask_path, editor.config.resolved_device)
        if record.get('object') == 'background':
            source_mask = 1.0 - source_mask
            target_mask = expand_mask(source_mask, 0.001)
        else:
            target_mask = expand_mask(source_mask, editor.config.mask_scale)
        masks.append((source_mask.half(), target_mask.half()))
        prompts.append(record['target_text'])

    # The upstream inversion accepts a batch of PIL images, but its prompt
    # must also be a list so the text embedding batch matches the image batch.
    register_batched_attention(editor.model,
                               [AttentionBase(args.steps) for _ in batch], branches=1)
    start_code, intermediates = editor.model.invert(
        sources, prompt=[''] * len(batch), guidance_scale=1,
        num_inference_steps=args.steps,
    )
    if start_code.shape[0] != len(batch):
        raise RuntimeError('CPAM inversion returned the wrong batch size')

    def generate(expand):
        controllers = []
        for (_, record), (source_mask, target_mask), prompt in zip(batch, masks, prompts):
            start_step = 3 if record.get('retain_object') else 100
            start_layer = 54 if record.get('retain_object') else 100
            common = dict(start_step=start_step, start_layer=start_layer,
                          mask_s=source_mask, mask_t=target_mask,
                          total_steps=args.steps, version='sdxl')
            if expand:
                controllers.append(CPAMSelfAttentionControlMaskExpand(
                    **common,
                    ref_token_ids_object=get_ref_object_token_ids(
                        editor.model, prompt, prompt),
                    thres_hold=editor.config.threshold_value,
                    step_change_mask=editor.config.step_change_mask,
                ))
            else:
                controllers.append(CPAMSelfAttentionControlMask(**common))
        register_batched_attention(editor.model, controllers, branches=3)
        result = editor.model.custom_call(
            prompt=prompts, latents=start_code, ref_intermediates=intermediates,
            guidance_scale=editor.config.guidance_scale,
            num_inference_steps=args.steps,
        )
        images = result.images
        if len(images) != len(batch):
            raise RuntimeError('CPAM edit returned the wrong batch size')
        return images, controllers

    expanded, controllers = generate(expand=True)
    # Released CPAM runs both paths; keep the fixed-mask path for parity and
    # for the optional official debug grid.
    fixed, _ = generate(expand=False)

    for slot, (index, record) in enumerate(batch):
        case_dir, source_path, target_path, marker = case_paths(args.output, index, record)
        case_dir.mkdir(parents=True, exist_ok=True)
        sources[slot].save(source_path)
        expanded[slot].save(target_path)
        if args.debug_grid:
            # The upstream save routine expects a one-image pipeline output.
            editor._save_result(
                ([expanded[slot]],), ([fixed[slot]],), *masks[slot],
                controllers[slot], case_dir / 'cpam_debug_grid.png', True,
            )
        metadata = {
            'index': index,
            'image': str(args.dataset / 'images' / record['img_name']),
            'mask': str(args.dataset / 'masks' / f'{record.get("alter_mask") or Path(record["img_name"]).stem}.png'),
            'prompt': record['target_text'], 'object': record.get('object'),
            'retain_object': bool(record.get('retain_object')),
            'source': str(source_path), 'target': str(target_path),
            'cpam_version': 'sdxl', 'batch_size': len(batch),
            'batch_start': batch_start, 'seed': None if args.seed is None else args.seed + batch_start,
        }
        tmp = marker.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(metadata, indent=2))
        tmp.replace(marker)
        print(f'  [{index + 1}] saved {target_path}', flush=True)


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit('--batch-size must be positive')
    if args.start < 0 or args.steps <= 0 or (args.limit is not None and args.limit <= 0):
        raise SystemExit('Invalid --start, --limit, or --steps')
    cpam_root = args.cpam_root.resolve()
    if not (cpam_root / 'cpam_script' / 'pipeline.py').is_file():
        raise SystemExit(f'Missing official CPAM checkout: {cpam_root}')
    records_path = args.dataset / 'data.json'
    if not records_path.is_file():
        raise SystemExit(f'Missing IMBA dataset: {records_path}')
    records = json.loads(records_path.read_text())
    if args.start >= len(records):
        raise SystemExit('--start is outside the dataset')
    stop = min(len(records), args.start + args.limit) if args.limit else len(records)
    indices = list(range(args.start, stop))
    for index in indices:
        record = records[index]
        stem = record.get('alter_mask') or Path(record['img_name']).stem
        for path in (args.dataset / 'images' / record['img_name'],
                     args.dataset / 'masks' / f'{stem}.png'):
            if not path.is_file():
                raise SystemExit(f'Missing CPAM input: {path}')
    print(f'CPAM-SDXL: {len(indices)} cases; one model, GPU batch up to {args.batch_size}',
          flush=True)
    if args.dry_run:
        print('Batches:', [indices[i:i + args.batch_size]
                           for i in range(0, len(indices), args.batch_size)])
        return

    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CPAM-SDXL requires a CUDA GPU')
    sys.path.insert(0, str(cpam_root))
    from cpam_script import CPAMConfig, CPAMEditor

    args.output.mkdir(parents=True, exist_ok=True)
    settings = {
        'cpam_root': str(cpam_root), 'dataset': str(args.dataset.resolve()),
        'model_path': args.model_path, 'version': 'sdxl', 'dtype': 'float16',
        'steps': args.steps, 'guidance_scale': args.guidance_scale,
        'mask_scale': args.mask_scale, 'batch_size': args.batch_size,
        'seed': args.seed, 'attention': 'per-case official CPAM, streamed inside one batched UNet',
    }
    manifest = args.output / 'run_settings.json'
    if manifest.is_file() and json.loads(manifest.read_text()) != settings:
        raise SystemExit(f'{manifest} has different settings')
    manifest.write_text(json.dumps(settings, indent=2))
    editor = CPAMEditor(CPAMConfig(
        version='sdxl', model_path=args.model_path, device='cuda', dtype='float16',
        steps=args.steps, guidance_scale=args.guidance_scale,
        mask_scale=args.mask_scale,
    ))

    for offset in range(0, len(indices), args.batch_size):
        chunk = indices[offset:offset + args.batch_size]
        if args.resume and all(complete(args.output, i, records[i], args.debug_grid)
                               for i in chunk):
            print(f'Batch {chunk[0]}–{chunk[-1]} already complete', flush=True)
            continue
        batch = [(i, records[i]) for i in chunk]
        print(f'Batch {chunk[0]}–{chunk[-1]} (GPU image batch {len(batch)})', flush=True)
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.inference_mode():
                run_batch(editor, batch, args, chunk[0])
        except torch.cuda.OutOfMemoryError as exc:
            raise SystemExit(
                f'GPU ran out of memory at batch {chunk[0]}–{chunk[-1]}. '
                'Reduce --batch-size; the runner will not silently fall back to single images.'
            ) from exc
        print(f'  peak CUDA allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB',
              flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
