"""Compare LE-VAR cross-attention block/head subsets with one model load.

The candidates change only the maps used to build A_k. They do not prune
attention heads from Infinity's forward pass.
"""

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@dataclass(frozen=True)
class Variant:
    name: str
    blocks: tuple[int, ...]
    heads: tuple[int, ...] | None


DEFAULT_VARIANTS = (
    'baseline:28-31', 'early:0-7', 'middle_1:8-15',
    'middle_2:16-23', 'late:24-31',
)


def parse_variant(spec: str, depth: int = 32, num_heads: int = 16) -> Variant:
    parts = spec.split(':')
    if len(parts) not in (2, 3) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', parts[0]):
        raise ValueError(f'Expected NAME:START-END[:HEAD,HEAD,...], got {spec!r}')
    match = re.fullmatch(r'(\d+)(?:-(\d+))?', parts[1])
    if match is None:
        raise ValueError(f'Invalid block range in {spec!r}')
    start, end = int(match[1]), int(match[2] or match[1])
    if start > end or end >= depth:
        raise ValueError(f'Block range must be within 0..{depth - 1}: {spec!r}')
    heads = None
    if len(parts) == 3 and parts[2] != 'all':
        if not re.fullmatch(r'\d+(,\d+)*', parts[2]):
            raise ValueError(f'Invalid head list in {spec!r}')
        heads = tuple(int(value) for value in parts[2].split(','))
        if len(set(heads)) != len(heads) or any(head >= num_heads for head in heads):
            raise ValueError(f'Heads must be distinct and within 0..{num_heads - 1}: {spec!r}')
    return Variant(parts[0], tuple(range(start, end + 1)), heads)


def binary_f1(prediction, reference):
    import numpy as np

    predicted = np.asarray(prediction) > 0.5
    expected = np.asarray(reference) > 0.5
    true_positive = int((predicted & expected).sum())
    denominator = int(predicted.sum() + expected.sum())
    return 2 * true_positive / denominator if denominator else 1.0


def load_annotation(folder: Path | None, index: int, role: str, height: int, width: int):
    if folder is None:
        return None
    path = folder / f'{index:03d}_{role}.png'
    if not path.is_file():
        return None
    import numpy as np
    from PIL import Image

    image = Image.open(path).convert('L')
    old_width, old_height = image.size
    if old_width / old_height <= width / height:
        resized_width, resized_height = width, int(width / (old_width / old_height))
    else:
        resized_width, resized_height = int((old_width / old_height) * height), height
    image = image.resize((resized_width, resized_height), Image.Resampling.NEAREST)
    left, top = (resized_width - width) // 2, (resized_height - height) // 2
    return np.asarray(image.crop((left, top, left + width, top + height))) > 0


class Diagnostics:
    def __init__(self, output: Path, first_adaptive_index: int):
        self.output = output
        self.first_adaptive_index = first_adaptive_index
        self.steps = []
        self.final_target = None
        self.final_clear = None
        self.all_write_union = None
        self.late_write_union = None

    def __call__(self, *, scale_index, attention, disagreement,
                 disagreement_reliable, confidence, target, clear, write_region,
                 actual_write_region, block_attention, disagreement_p95=None,
                 selected_token_positions=(), coarse_canvas_active=False,
                 source_object_weight=0.0, source_bit_replay_fraction=0.0,
                 source_bit_replay_coverage=0.0, source_bit_replay_map=None,
                 source_delta_flip_fraction=0.0, source_delta_flip_map=None,
                 source_retain_gate_mean=0.0, source_retain_gate_max=0.0):
        import numpy as np
        import torch.nn.functional as F
        from PIL import Image

        if scale_index < self.first_adaptive_index:
            return
        target_cpu = target[0, 0].detach().float().cpu().numpy() > 0.5
        clear_cpu = clear[0, 0].detach().float().cpu().numpy() > 0.5
        write_cpu = actual_write_region[0, 0].detach().float().cpu().numpy() > 0.5
        self.final_target, self.final_clear = target_cpu, clear_cpu
        self.all_write_union = (write_cpu if self.all_write_union is None
                                else self.all_write_union | write_cpu)
        if scale_index >= 4:
            self.late_write_union = (write_cpu if self.late_write_union is None
                                     else self.late_write_union | write_cpu)
        self.steps.append({
            'scale': scale_index + 1,
            'target_fraction': float(target_cpu.mean()),
            'clear_fraction': float(clear_cpu.mean()),
            'write_fraction': float(write_cpu.mean()),
            'planned_write_fraction': float(write_region.mean().item()),
            'disagreement_reliable': bool(disagreement_reliable),
            'disagreement_p95': disagreement_p95,
            'selected_token_positions': list(selected_token_positions),
            'coarse_canvas_active': bool(coarse_canvas_active),
            'source_object_weight': float(source_object_weight),
            'source_retain_gate_mean': float(source_retain_gate_mean),
            'source_retain_gate_max': float(source_retain_gate_max),
            'source_bit_replay_fraction': float(source_bit_replay_fraction),
            'source_bit_replay_coverage': float(source_bit_replay_coverage),
            'source_delta_flip_fraction': float(source_delta_flip_fraction),
            'mean_confidence': float(confidence.mean().item()),
        })
        rgb = np.zeros((*target_cpu.shape, 3), dtype=np.uint8)
        rgb[target_cpu] = (235, 78, 56)
        rgb[clear_cpu] = (50, 120, 245)
        Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST).save(
            self.output / f'mask_scale_{scale_index + 1:02d}.png')
        Image.fromarray(write_cpu.astype(np.uint8) * 255).resize(
            (256, 256), Image.Resampling.NEAREST).save(
                self.output / f'write_scale_{scale_index + 1:02d}.png')
        if source_bit_replay_map is not None:
            replay_pixels = source_bit_replay_map[0, 0].detach().float().cpu().numpy()
            Image.fromarray((replay_pixels * 255).astype(np.uint8)).resize(
                (256, 256), Image.Resampling.NEAREST).save(
                self.output / f'source_bit_replay_scale_{scale_index + 1:02d}.png')
        if source_delta_flip_map is not None:
            flip_pixels = source_delta_flip_map[0, 0].detach().float().cpu().numpy()
            Image.fromarray((flip_pixels * 255).astype(np.uint8)).resize(
                (256, 256), Image.Resampling.NEAREST).save(
                self.output / f'source_delta_flip_scale_{scale_index + 1:02d}.png')
        if attention is not None:
            maps = {'attention_raw': attention}
            if disagreement is not None:
                maps['disagreement_normalized'] = disagreement
            small = {name: F.adaptive_avg_pool2d(value.float(), (128, 128))[0, 0]
                     .detach().cpu().numpy().astype(np.float16)
                     for name, value in maps.items()}
            np.savez_compressed(self.output / f'probe_scale_{scale_index + 1:02d}.npz', **small)
        if block_attention is not None:
            from probe_imba_infinity_attention import save_layer_grid

            maps = block_attention.detach().float().cpu()
            np.savez_compressed(
                self.output / f'attention_blocks_scale_{scale_index + 1:02d}.npz',
                attention_by_block=maps.numpy().astype(np.float16),
            )
            save_layer_grid(
                maps, f'LE-VAR target-probe attention | scale {scale_index + 1}',
                self.output / f'attention_blocks_scale_{scale_index + 1:02d}.png',
            )

    def save_final_masks(self):
        import numpy as np
        from PIL import Image

        if self.final_target is None:
            raise ValueError('No adaptive scales were recorded')
        for name, values in (
            ('target_final', self.final_target),
            ('clear_final', self.final_clear),
            ('all_write_union', self.all_write_union),
            ('late_write_union', self.late_write_union),
        ):
            Image.fromarray(np.asarray(values, dtype=np.uint8) * 255).save(
                self.output / f'{name}.png')


def score_diagnostics(diagnostics: Diagnostics, annotations: dict, write_mask=None):
    import numpy as np

    target, clear, keep = (annotations.get(role) for role in ('target', 'clear', 'keep'))
    scores = {
        'target_f1': None if target is None else binary_f1(diagnostics.final_target, target),
        'clear_f1': None if clear is None else binary_f1(diagnostics.final_clear, clear),
        'keep_write_fraction': None,
    }
    if keep is not None and keep.any():
        write_mask = diagnostics.late_write_union if write_mask is None else write_mask
        scores['keep_write_fraction'] = float((write_mask & keep).sum() / keep.sum())
    return scores


def write_reports(output: Path, rows: list[dict], variants: list[Variant]):
    fields = ('variant', 'index', 'seed', 'retain_object', 'target_f1',
              'clear_f1', 'keep_write_fraction', 'target_fraction',
              'clear_fraction', 'late_write_fraction', 'comparison')
    with (output / 'runs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)
    summary = []
    for variant in variants:
        selected = [row for row in rows if row['variant'] == variant.name]
        result = {'variant': variant.name, 'runs': len(selected)}
        for metric in ('target_f1', 'clear_f1', 'keep_write_fraction'):
            values = [row[metric] for row in selected if row[metric] is not None]
            result[metric] = statistics.mean(values) if values else None
            result[f'{metric}_n'] = len(values)
        summary.append(result)
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    baselines = {(row['index'], row['seed']): row for row in rows
                 if row['variant'] == 'baseline'}
    with (output / 'paired_deltas.csv').open('w', newline='') as stream:
        metrics = ('target_f1', 'clear_f1', 'keep_write_fraction')
        writer = csv.DictWriter(stream, fieldnames=('variant', 'index', 'seed')
                                + tuple(f'delta_{metric}' for metric in metrics))
        writer.writeheader()
        for row in rows:
            baseline = baselines.get((row['index'], row['seed']))
            if baseline is None or row['variant'] == 'baseline':
                continue
            delta = {f'delta_{metric}': (row[metric] - baseline[metric]
                                           if row[metric] is not None and baseline[metric] is not None
                                           else None)
                     for metric in metrics}
            writer.writerow({'variant': row['variant'], 'index': row['index'],
                             'seed': row['seed'], **delta})
    review_path = output / 'review_template.csv'
    if not review_path.exists():
        with review_path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('index', 'seed', 'variant', 'prompt_success_1to5',
                             'old_content_removed_1to5', 'identity_1to5',
                             'preservation_1to5', 'artifact_free_1to5', 'notes'))
            for row in rows:
                writer.writerow((row['index'], row['seed'], row['variant'], '', '', '', '', '', ''))


def save_review_sheet(output: Path, source, index: int, seed: int, variants: list[Variant]):
    from PIL import Image, ImageDraw, ImageOps

    tile, label = 320, 34
    items = [('Source', source)]
    for variant in variants:
        image = output / variant.name / f'{index:03d}_seed{seed}' / 'edited.png'
        items.append((variant.name, Image.open(image).convert('RGB')))
    columns = min(3, len(items))
    rows = (len(items) + columns - 1) // columns
    canvas = Image.new('RGB', (columns * tile, rows * (tile + label)), 'white')
    draw = ImageDraw.Draw(canvas)
    for position, (name, image) in enumerate(items):
        x, y = (position % columns) * tile, (position // columns) * (tile + label)
        draw.text((x + 8, y + 8), name, fill='black')
        thumb = ImageOps.contain(image, (tile, tile))
        canvas.paste(thumb, (x + (tile - thumb.width) // 2,
                             y + label + (tile - thumb.height) // 2))
    canvas.save(output / f'review_{index:03d}_seed{seed}.png')


def rescore_saved(output: Path, annotation_dir: Path):
    import numpy as np
    from PIL import Image

    manifest = output / 'experiment.json'
    if not manifest.is_file():
        raise ValueError(f'Missing experiment manifest: {manifest}')
    if not annotation_dir.is_dir():
        raise ValueError(f'Missing annotation directory: {annotation_dir}')
    plan = json.loads(manifest.read_text())
    variants = [Variant(item['name'], tuple(item['blocks']),
                        None if item['heads'] is None else tuple(item['heads']))
                for item in plan['variants']]
    rows = []
    for index in plan['indices']:
        for seed in plan['seeds']:
            for variant in variants:
                run_dir = output / variant.name / f'{index:03d}_seed{seed}'
                metrics_path = run_dir / 'metrics.json'
                if not metrics_path.is_file():
                    raise ValueError(f'Missing completed run: {metrics_path}')
                masks = {}
                for name in ('target_final', 'clear_final', 'late_write_union'):
                    path = run_dir / f'{name}.png'
                    if not path.is_file():
                        raise ValueError(f'Missing diagnostic mask: {path}')
                    masks[name] = np.asarray(Image.open(path).convert('L')) > 0
                height, width = masks['target_final'].shape
                annotations = {role: load_annotation(annotation_dir, index, role, height, width)
                               for role in ('target', 'clear', 'keep')}
                diagnostics = Diagnostics(run_dir, 0)
                diagnostics.final_target = masks['target_final']
                diagnostics.final_clear = masks['clear_final']
                diagnostics.late_write_union = masks['late_write_union']
                row = json.loads(metrics_path.read_text())
                row.update(score_diagnostics(diagnostics, annotations))
                metrics_path.write_text(json.dumps(row, indent=2))
                rows.append(row)
    write_reports(output, rows, variants)
    print(f'Rescored {len(rows)} runs in {output / "summary.csv"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', action='append', default=None,
                        help='Repeat NAME:START-END[:HEAD,HEAD]; ranges are zero-based and inclusive')
    parser.add_argument('--indices', type=int, nargs='+', default=[13, 24, 38, 48, 1, 9, 17, 40])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--dataset', type=Path, default=Path('datasets/final_dataset_IMBA'))
    parser.add_argument('--annotation-dir', type=Path, default=None,
                        help='Optional 013_target.png, 013_clear.png, 013_keep.png masks')
    parser.add_argument('--edit-canvas-dir', type=Path, default=None,
                        help='Optional per-case allowed canvas named 013.png')
    parser.add_argument('--output', type=Path, default=Path('results/levar_attention_ablation'))
    parser.add_argument('--model-path', type=Path, default=Path('weights/infinity_2b_reg.pth'))
    parser.add_argument('--vae-path', type=Path, default=Path('weights/infinity_vae_d32reg.pth'))
    parser.add_argument('--t5-path', type=Path, default=Path('weights/flan-t5-xl'))
    parser.add_argument('--pn', choices=['0.06M', '0.25M', '0.60M', '1M'], default='1M')
    parser.add_argument('--ratio', type=float, default=1.0)
    parser.add_argument('--target-mask-envelope', type=float, default=0.75)
    parser.add_argument('--mask-refine-start-scale', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true', help='Validate the plan without loading models')
    parser.add_argument('--score-only', action='store_true',
                        help='Score saved masks with annotations without loading Infinity')
    args = parser.parse_args()
    if args.score_only:
        if args.annotation_dir is None:
            parser.error('--score-only requires --annotation-dir')
        try:
            rescore_saved(args.output, args.annotation_dir)
        except ValueError as error:
            parser.error(str(error))
        return
    try:
        variants = [parse_variant(spec) for spec in (args.variant or DEFAULT_VARIANTS)]
    except ValueError as error:
        parser.error(str(error))
    if len({variant.name for variant in variants}) != len(variants):
        parser.error('Variant names must be distinct')
    if (len(set(args.indices)) != len(args.indices) or len(set(args.seeds)) != len(args.seeds)
            or any(index < 0 for index in args.indices) or any(seed < 0 for seed in args.seeds)):
        parser.error('Indices and seeds must be distinct nonnegative integers')
    if args.target_mask_envelope < 0 or not 1 <= args.mask_refine_start_scale <= 12:
        parser.error('Expected nonnegative envelope and adaptive start scale 1..12')
    plan = {
        'variants': [vars(variant) for variant in variants], 'indices': args.indices,
        'seeds': args.seeds, 'dataset': str(args.dataset), 'pn': args.pn,
        'ratio': args.ratio, 'target_mask_envelope': args.target_mask_envelope,
        'mask_refine_start_scale': args.mask_refine_start_scale,
        'model_path': str(args.model_path), 'vae_path': str(args.vae_path),
        't5_path': str(args.t5_path),
        'edit_canvas_dir': None if args.edit_canvas_dir is None else str(args.edit_canvas_dir),
    }
    plan = json.loads(json.dumps(plan))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    import torch
    from torchvision.transforms.functional import to_pil_image
    from edit_imba import MODEL_CONFIGS, save_comparison, target_token_indices
    from infinity.models.levar import edit_image, load_binary_mask, load_image_and_mask, load_imba_record
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
    from tools.run_infinity import encode_prompt, load_infinity, load_tokenizer, load_visual_tokenizer

    if not torch.cuda.is_available():
        parser.error('This experiment requires CUDA and the Infinity-2B weights')
    for path in (args.model_path, args.vae_path, args.t5_path, args.dataset / 'data.json'):
        if not path.exists():
            parser.error(f'Missing {path}')
    if args.annotation_dir is not None and not args.annotation_dir.is_dir():
        parser.error(f'Missing annotation directory: {args.annotation_dir}')
    if args.edit_canvas_dir is not None and not args.edit_canvas_dir.is_dir():
        parser.error(f'Missing edit canvas directory: {args.edit_canvas_dir}')
    num_records = len(json.loads((args.dataset / 'data.json').read_text()))
    if any(index >= num_records for index in args.indices):
        parser.error(f'IMBA indices must be below {num_records}')
    for index in args.indices:
        record = load_imba_record(args.dataset, index)
        if record.object_type != 'foreground':
            parser.error(f'IMBA {index} is {record.object_type}; this experiment targets foreground edits')
        if args.edit_canvas_dir is not None:
            canvas_path = args.edit_canvas_dir / f'{index:03d}.png'
            if not canvas_path.is_file():
                parser.error(f'Missing edit canvas for case {index}: {canvas_path}')
    manifest = args.output / 'experiment.json'
    if args.output.is_dir() and any(args.output.iterdir()) and not manifest.is_file():
        parser.error('Output directory is not empty and has no experiment manifest')
    args.output.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        parser.error('Output already contains another plan; choose a new --output directory')
    manifest.write_text(json.dumps(plan, indent=2))

    schedule = [(1, h, w) for _, h, w in dynamic_resolution_h_w[args.ratio][args.pn]['scales']]
    if args.mask_refine_start_scale >= len(schedule):
        parser.error('Adaptive start scale exceeds this schedule')
    vae_args = argparse.Namespace(vae_type=32, vae_path=str(args.vae_path), apply_spatial_patchify=0)
    tokenizer, text_encoder = load_tokenizer(t5_path=str(args.t5_path))
    vae = load_visual_tokenizer(vae_args).eval()
    model = load_infinity(
        rope2d_each_sa_layer=1, rope2d_normalized_by_hw=2,
        use_scale_schedule_embedding=0, pn=args.pn, use_bit_label=1,
        add_lvl_embeding_only_first_block=1, model_path=str(args.model_path),
        scale_schedule=None, vae=vae, device='cuda', model_kwargs=MODEL_CONFIGS['infinity_2b'],
        text_channels=2048, apply_spatial_patchify=0, use_flex_attn=False, bf16=True,
    ).eval()
    final_h = schedule[-1][1] * vae.args.patch_size
    final_w = schedule[-1][2] * vae.args.patch_size
    null_text = encode_prompt(tokenizer, text_encoder, '')
    rows = []
    for index in args.indices:
        record = load_imba_record(args.dataset, index)
        image, given_mask = load_image_and_mask(record, final_h, final_w, torch.device('cuda'))
        source_pil = to_pil_image(image[0].float().add(1).div(2).clamp(0, 1).cpu())
        edit_text = encode_prompt(tokenizer, text_encoder, record.prompt)
        tokens = target_token_indices(tokenizer, record.prompt)
        annotations = {role: load_annotation(args.annotation_dir, index, role, final_h, final_w)
                       for role in ('target', 'clear', 'keep')}
        canvas_path = (args.edit_canvas_dir / f'{index:03d}.png'
                       if args.edit_canvas_dir is not None else None)
        edit_canvas = (load_binary_mask(canvas_path, final_h, final_w, torch.device('cuda'))
                       if canvas_path is not None else None)
        for seed in args.seeds:
            for variant in variants:
                run_dir = args.output / variant.name / f'{index:03d}_seed{seed}'
                metrics_path = run_dir / 'metrics.json'
                if (metrics_path.is_file() and (run_dir / 'edited.png').is_file()
                        and all((run_dir / f'{name}.png').is_file()
                                for name in ('target_final', 'clear_final', 'late_write_union'))):
                    rows.append(json.loads(metrics_path.read_text()))
                    print(f'Skipped completed {variant.name} case {index} seed {seed}', flush=True)
                    continue
                run_dir.mkdir(parents=True, exist_ok=True)
                diagnostics = Diagnostics(run_dir, args.mask_refine_start_scale)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    result, _ = edit_image(
                        model, vae, image, given_mask, schedule, null_text, edit_text,
                        retain_object=record.retain_object, object_type=record.object_type,
                        object_token_indices=tokens, edit_canvas=edit_canvas,
                        target_mask_envelope=args.target_mask_envelope,
                        mask_refine_start_scale=args.mask_refine_start_scale,
                        saliency_block_indices=variant.blocks,
                        saliency_head_indices=variant.heads,
                        diagnostic_callback=diagnostics, seed=seed + index,
                    )
                edited = to_pil_image(result[0].float().add(1).div(2).clamp(0, 1).cpu())
                edited.save(run_dir / 'edited.png')
                save_comparison(source_pil, edited, record.prompt, run_dir / 'comparison.png')
                diagnostics.save_final_masks()
                scores = score_diagnostics(diagnostics, annotations)
                row = {
                    'variant': variant.name, 'index': index, 'seed': seed,
                    'retain_object': record.retain_object, **scores,
                    'target_fraction': float(diagnostics.final_target.mean()),
                    'clear_fraction': float(diagnostics.final_clear.mean()),
                    'late_write_fraction': float(diagnostics.late_write_union.mean()),
                    'comparison': str(run_dir / 'comparison.png'),
                    'scale_steps': diagnostics.steps,
                }
                metrics_path.write_text(json.dumps(row, indent=2))
                rows.append(row)
                print(f'Saved {run_dir} | target F1={row["target_f1"]} | clear F1={row["clear_f1"]}', flush=True)
                del result
            save_review_sheet(args.output, source_pil, index, seed, variants)
    write_reports(args.output, rows, variants)
    print(f'Wrote {args.output / "summary.csv"} and {args.output / "review_template.csv"}')


if __name__ == '__main__':
    main()
