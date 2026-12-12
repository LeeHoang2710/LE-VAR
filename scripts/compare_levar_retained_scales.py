"""Compare a bounded early canvas and early source KV with blocks 4..12 fixed.

All variants copy source bits at scales 1-2 and use the same per-scale random draws.
"""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from compare_levar_attention import (Diagnostics, load_annotation,
                                     save_review_sheet, score_diagnostics,
                                     write_reports)


@dataclass(frozen=True)
class ScheduleVariant:
    name: str
    use_coarse_canvas: bool
    coarse_retain_weight: float | None = None
    source_bit_replay_threshold: float | None = None
    source_delta_min_log_odds: float | None = None
    source_delta_start_scale: int | None = None


VARIANTS = (
    ScheduleVariant('baseline', False),
    ScheduleVariant('coarse_canvas', True),
    ScheduleVariant('staged_source_kv', True, 0.10),
)
SALIENCY_BLOCKS = tuple(range(4, 13))


class TrajectoryRecorder:
    def __init__(self, run_dir: Path, source_dir: Path | None):
        self.run_dir = run_dir
        self.source_dir = source_dir

    def __call__(self, *, scale_index, edited_image, source_image):
        from torchvision.transforms.functional import to_pil_image

        def save(tensor, path):
            pixels = tensor[0].float().add(1).div(2).clamp(0, 1).cpu()
            to_pil_image(pixels).save(path)

        save(edited_image, self.run_dir / f'stage_{scale_index + 1:02d}.png')
        if source_image is not None:
            save(source_image, self.source_dir / f'stage_{scale_index + 1:02d}.png')


def save_trajectory_sheet(output: Path, index: int, seed: int,
                          variants: tuple[ScheduleVariant, ...], scales: int):
    from PIL import Image, ImageDraw, ImageOps

    tile = 144
    row_label = 150
    header = 30
    rows = [('source', output / 'source' / f'{index:03d}')]
    rows += [(v.name, output / v.name / f'{index:03d}_seed{seed}') for v in variants]
    sheet = Image.new('RGB', (row_label + scales * tile,
                              header + len(rows) * tile), 'white')
    draw = ImageDraw.Draw(sheet)
    for scale in range(1, scales + 1):
        draw.text((row_label + (scale - 1) * tile + 8, 8), f'scale {scale}', fill='black')
    for row_index, (name, directory) in enumerate(rows):
        y = header + row_index * tile
        draw.text((8, y + 12), name, fill='black')
        for scale in range(1, scales + 1):
            image = Image.open(directory / f'stage_{scale:02d}.png').convert('RGB')
            image = ImageOps.fit(image, (tile, tile), method=Image.Resampling.LANCZOS)
            sheet.paste(image, (row_label + (scale - 1) * tile, y))
    sheet.save(output / f'trajectory_{index:03d}_seed{seed}.png')


def save_schedule_report(output: Path, rows: list[dict]):
    fields = ('variant', 'index', 'seed', 'given_fraction', 'canvas_fraction',
              'target_fraction', 'target_outside_given_fraction',
              'all_write_fraction', 'coarse_end_write_fraction',
              'coarse_max_write_fraction', 'coarse_max_projection_excess',
              'mean_source_bit_replay_fraction',
              'mean_source_delta_flip_fraction',
              'comparison')
    with (output / 'schedule_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def main(*, variants=VARIANTS,
         default_output=Path('results/levar_retained_scale_corrected_b4_12'),
         match_probe_factory=None, match_probe_scales=(), match_probe_blocks=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--indices', type=int, nargs='+', default=[1, 9, 17, 40])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--dataset', type=Path, default=Path('datasets/final_dataset_IMBA'))
    parser.add_argument('--output', type=Path, default=default_output)
    parser.add_argument('--model-path', type=Path, default=Path('weights/infinity_2b_reg.pth'))
    parser.add_argument('--vae-path', type=Path, default=Path('weights/infinity_vae_d32reg.pth'))
    parser.add_argument('--t5-path', type=Path, default=Path('weights/flan-t5-xl'))
    parser.add_argument('--pn', choices=['0.06M', '0.25M', '0.60M', '1M'], default='1M')
    parser.add_argument('--ratio', type=float, default=1.0)
    parser.add_argument('--canvas-margin-fraction', type=float, default=0.15,
                        help='Dilation radius as a fraction of the shorter image side')
    parser.add_argument('--coarse-end-scale', type=int, default=7,
                        help='Last one-based scale written in the coarse canvas')
    parser.add_argument('--write-min-coverage', type=float, default=0.5,
                        help='Minimum mask area within a token cell before writing it')
    parser.add_argument('--annotation-dir', type=Path, default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    if len(set(args.indices)) != len(args.indices) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Indices and seeds must be distinct')
    if any(i < 0 for i in args.indices) or any(seed < 0 for seed in args.seeds):
        parser.error('Indices and seeds must be nonnegative')
    if not 0 < args.canvas_margin_fraction <= 0.5:
        parser.error('--canvas-margin-fraction must be in (0, 0.5]')
    if not 5 <= args.coarse_end_scale <= 12:
        parser.error('--coarse-end-scale must be between 5 and 12')
    if not 0 < args.write_min_coverage < 1:
        parser.error('--write-min-coverage must be in (0, 1)')
    records_path = args.dataset / 'data.json'
    if not records_path.is_file():
        parser.error(f'Missing {records_path}')
    records = json.loads(records_path.read_text())
    for index in args.indices:
        if index >= len(records) or records[index]['object'] != 'foreground' or not records[index]['retain_object']:
            parser.error(f'Index {index} must be a foreground retain_object=true record')

    plan = {
        'variants': [{key: value for key, value in asdict(v).items()
                      if key not in ('source_bit_replay_threshold',
                                     'source_delta_min_log_odds', 'source_delta_start_scale')
                      or value is not None}
                     for v in variants],
        'saliency_blocks': list(SALIENCY_BLOCKS),
        'saliency_heads': 'all',
        'indices': args.indices, 'seeds': args.seeds,
        'dataset': str(args.dataset), 'pn': args.pn, 'ratio': args.ratio,
        'canvas_margin_fraction': args.canvas_margin_fraction,
        'coarse_end_scale': args.coarse_end_scale,
        'write_min_coverage': args.write_min_coverage,
        'identity_scales': 2,
        'source_kv_start_scale': 5,
        'source_kv_weight': 0.3,
        'early_source_kv_scales': [3, 4],
        'reject_full_grid_write': True,
        'per_scale_seed': True,
        'annotation_dir': None if args.annotation_dir is None else str(args.annotation_dir),
        'model_path': str(args.model_path), 'vae_path': str(args.vae_path),
        't5_path': str(args.t5_path),
        'match_probe_scales': list(match_probe_scales),
        'match_probe_blocks': list(match_probe_blocks),
    }
    if any(v.source_bit_replay_threshold is not None for v in variants):
        plan['source_bit_replay_start_scale'] = 6
    delta_starts = {v.name: v.source_delta_start_scale or 3 for v in variants
                    if v.source_delta_min_log_odds is not None}
    if delta_starts:
        if len(set(delta_starts.values())) == 1:
            plan['source_delta_start_scale'] = next(iter(delta_starts.values()))
        else:
            plan['source_delta_start_scales'] = delta_starts
        plan['source_delta_min_target_probability'] = 0.6
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        print(f'{len(args.indices) * len(args.seeds) * len(variants)} edits planned')
        return

    import numpy as np
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_pil_image
    from edit_imba import MODEL_CONFIGS, save_comparison, target_token_indices
    from infinity.models.levar import (coarse_canvas_from_mask, edit_image,
                                       load_image_and_mask, load_imba_record)
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
    from tools.run_infinity import (encode_prompt, load_infinity, load_tokenizer,
                                    load_visual_tokenizer)

    if not torch.cuda.is_available():
        parser.error('This experiment requires CUDA and the Infinity-2B weights')
    for path in (args.model_path, args.vae_path, args.t5_path):
        if not path.exists():
            parser.error(f'Missing {path}')
    if args.annotation_dir is not None and not args.annotation_dir.is_dir():
        parser.error(f'Missing annotation directory: {args.annotation_dir}')
    schedule = [(1, h, w) for _, h, w in dynamic_resolution_h_w[args.ratio][args.pn]['scales']]
    if args.coarse_end_scale >= len(schedule):
        parser.error('Coarse canvas must end before the last scale')
    manifest = args.output / 'experiment.json'
    if args.output.is_dir() and any(args.output.iterdir()) and not manifest.is_file():
        parser.error('Output directory is not empty and has no experiment manifest')
    args.output.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        parser.error('Output already has a different experiment plan')
    manifest.write_text(json.dumps(plan, indent=2))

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
        canvas = coarse_canvas_from_mask(given_mask, args.canvas_margin_fraction)
        Image.fromarray((canvas[0, 0].cpu().numpy() * 255).astype(np.uint8)).save(
            args.output / f'canvas_{index:03d}.png')
        annotations = {role: load_annotation(args.annotation_dir, index, role, final_h, final_w)
                       for role in ('target', 'clear', 'keep')}
        for seed in args.seeds:
            source_dir = args.output / 'source' / f'{index:03d}'
            source_dir.mkdir(parents=True, exist_ok=True)
            for variant in variants:
                run_dir = args.output / variant.name / f'{index:03d}_seed{seed}'
                run_dir.mkdir(parents=True, exist_ok=True)
                metrics_path = run_dir / 'metrics.json'
                stage_paths = [run_dir / f'stage_{scale:02d}.png'
                               for scale in range(1, len(schedule) + 1)]
                source_paths = [source_dir / f'stage_{scale:02d}.png'
                                for scale in range(1, len(schedule) + 1)]
                needs_source = variant == variants[0] and not all(p.is_file() for p in source_paths)
                probe_done = (match_probe_factory is None
                              or (run_dir / 'match_probe_summary.json').is_file())
                if (metrics_path.is_file() and (run_dir / 'edited.png').is_file()
                        and (run_dir / 'comparison.png').is_file()
                        and all((run_dir / f'{name}.png').is_file()
                                for name in ('target_final', 'clear_final',
                                             'all_write_union', 'late_write_union'))
                        and all(p.is_file() for p in stage_paths) and probe_done
                        and not needs_source):
                    rows.append(json.loads(metrics_path.read_text()))
                    print(f'Skipped {variant.name} case {index} seed {seed}', flush=True)
                    continue
                diagnostics = Diagnostics(run_dir, 0)
                trajectory = TrajectoryRecorder(run_dir, source_dir if needs_source else None)
                match_probe = (match_probe_factory(run_dir) if match_probe_factory is not None
                               else None)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    result, _ = edit_image(
                        model, vae, image, given_mask, schedule, null_text, edit_text,
                        retain_object=True, object_type='foreground',
                        object_token_indices=tokens, identity_scales=2,
                        coarse_edit_canvas=(canvas if variant.use_coarse_canvas else None),
                        coarse_canvas_end_scale=args.coarse_end_scale,
                        coarse_retain_weight=variant.coarse_retain_weight,
                        coarse_retain_start_scale=3,
                        retain_start_scale=4, retain_weight=0.3,
                        saliency_block_indices=SALIENCY_BLOCKS,
                        diagnostic_callback=diagnostics,
                        trajectory_callback=trajectory,
                        source_trajectory=needs_source,
                        per_scale_seed=True, seed=index + seed,
                        write_min_coverage=args.write_min_coverage,
                        reject_full_grid_write=True,
                        source_bit_replay_threshold=variant.source_bit_replay_threshold,
                        source_bit_replay_start_scale=6,
                        source_delta_min_log_odds=variant.source_delta_min_log_odds,
                        source_delta_min_target_probability=0.6,
                        source_delta_start_scale=variant.source_delta_start_scale or 3,
                        match_probe_scales=match_probe_scales,
                        match_probe_blocks=match_probe_blocks,
                        match_probe_callback=match_probe,
                    )
                if match_probe is not None:
                    match_probe.finish()
                edited = to_pil_image(result[0].float().add(1).div(2).clamp(0, 1).cpu())
                edited.save(run_dir / 'edited.png')
                save_comparison(source_pil, edited, record.prompt, run_dir / 'comparison.png')
                diagnostics.save_final_masks()
                scores = score_diagnostics(diagnostics, annotations,
                                           write_mask=diagnostics.all_write_union)
                target_outside = diagnostics.final_target & ~given_mask[0, 0].bool().cpu().numpy()
                coarse_steps = [step for step in diagnostics.steps
                                if 3 <= step['scale'] <= args.coarse_end_scale]
                replay_steps = [step for step in diagnostics.steps if step['scale'] >= 6]
                delta_steps = [step for step in diagnostics.steps if step['scale'] >= 3]
                row = {
                    'variant': variant.name, 'index': index, 'seed': seed,
                    'retain_object': True, **scores,
                    'target_fraction': float(diagnostics.final_target.mean()),
                    'clear_fraction': float(diagnostics.final_clear.mean()),
                    'late_write_fraction': float(diagnostics.late_write_union.mean()),
                    'all_write_fraction': float(diagnostics.all_write_union.mean()),
                    'target_outside_given_fraction': float(target_outside.mean()),
                    'given_fraction': float(given_mask.mean().item()),
                    'canvas_fraction': float(canvas.mean().item()),
                    'coarse_end_write_fraction': next(
                        (step['write_fraction'] for step in diagnostics.steps
                         if step['scale'] == args.coarse_end_scale), None),
                    'coarse_max_write_fraction': max(
                        step['write_fraction'] for step in coarse_steps),
                    'coarse_max_projection_excess': max(
                        0.0, max(step['write_fraction'] - step['planned_write_fraction']
                                 for step in coarse_steps)),
                    'mean_source_bit_replay_fraction': sum(
                        step['source_bit_replay_fraction'] for step in replay_steps
                    ) / len(replay_steps),
                    'mean_source_delta_flip_fraction': sum(
                        step['source_delta_flip_fraction'] for step in delta_steps
                    ) / len(delta_steps),
                    'comparison': str(run_dir / 'comparison.png'),
                    'scale_steps': diagnostics.steps,
                }
                metrics_path.write_text(json.dumps(row, indent=2))
                rows.append(row)
                print(f'Finished {variant.name} case {index} seed {seed}', flush=True)
            save_review_sheet(args.output, source_pil, index, seed, variants)
            save_trajectory_sheet(args.output, index, seed, variants, len(schedule))
    write_reports(args.output, rows, variants)
    save_schedule_report(args.output, rows)
    print(f'Saved {len(rows)} runs to {args.output}')


if __name__ == '__main__':
    main()
