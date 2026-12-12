"""One-case, inference-only test of target object support and source feature matches.

The edit is exactly the existing target_all_scales pose-producing path. All
extra outputs are passive diagnostics; no sampled bits or attention are changed.
"""

import json
from pathlib import Path

from compare_levar_retained_scales import ScheduleVariant, main


class ObjectCorrespondenceProbe:
    def __init__(self, output: Path):
        self.output = output
        self.steps = []

    def __call__(self, *, scale_index, height, width, matches,
                 source_object_mask, target_change_mask, attention, write_region,
                 candidate_envelope):
        import numpy as np
        import torch.nn.functional as F
        from PIL import Image

        scale = scale_index + 1
        if attention is None:
            raise RuntimeError(f'No target cross-attention at scale {scale}')
        attention_grid = F.adaptive_avg_pool2d(attention.float(), (height, width))[
            0, 0].detach().cpu().numpy()
        envelope_grid = F.adaptive_avg_pool2d(candidate_envelope.float(), (height, width))[
            0, 0].detach().cpu().numpy() >= 0.5
        source_grid = source_object_mask[0].reshape(height, width).bool().cpu().numpy()
        change_grid = F.adaptive_avg_pool2d(target_change_mask.float(), (height, width))[
            0, 0].detach().cpu().numpy() >= 0.5
        write_grid = F.adaptive_avg_pool2d(write_region.float(), (height, width))[
            0, 0].detach().cpu().numpy() >= 0.5
        if not envelope_grid.any():
            raise RuntimeError(f'Empty target-object candidate envelope at scale {scale}')

        candidates = {}
        for percentile in (50, 70, 85):
            cutoff = np.percentile(attention_grid[envelope_grid], percentile)
            candidates[percentile] = envelope_grid & (attention_grid >= cutoff)

        payload = {
            'attention': attention_grid.astype(np.float16),
            'candidate_envelope': envelope_grid,
            'source_object': source_grid,
            'change_mask': change_grid,
            'write_region': write_grid,
        }
        step = {
            'scale': scale, 'grid': [height, width],
            'source_object_fraction': float(source_grid.mean()),
            'change_mask_fraction': float(change_grid.mean()),
            'envelope_fraction': float(envelope_grid.mean()),
            'attention_contrast': float((np.percentile(attention_grid[envelope_grid], 95)
                                         - np.percentile(attention_grid[envelope_grid], 5))
                                        / max(float(attention_grid[envelope_grid].mean()), 1e-6)),
            'candidates': {}, 'blocks': {},
        }
        for percentile, candidate in candidates.items():
            payload[f'candidate_p{percentile}'] = candidate
            step['candidates'][f'p{percentile}'] = {
                'fraction': float(candidate.mean()),
                'outside_source_fraction': float((candidate & ~source_grid).sum()
                                                 / max(candidate.sum(), 1)),
                'change_mask_recall': float((candidate & change_grid).sum()
                                            / max(change_grid.sum(), 1)),
            }
        for block, result in sorted(matches.items()):
            index = result['source_index'].numpy().reshape(height, width)
            # CUDA autocast can return bf16 from the similarity matmul; NumPy
            # cannot read bf16 tensors directly.
            object_similarity = result['object_similarity'].float().numpy().reshape(height, width)
            background_similarity = result['background_similarity'].float().numpy().reshape(height, width)
            margin = object_similarity - background_similarity
            yy, xx = np.indices((height, width))
            match_distance = np.sqrt(((index // width - yy) / height) ** 2
                                     + ((index % width - xx) / width) ** 2)
            if not np.all(source_grid.reshape(-1)[index]):
                raise RuntimeError(f'Block {block} matched a background key')
            prefix = f'block_{block:02d}'
            payload[f'{prefix}_source_index'] = index.astype(np.int32)
            payload[f'{prefix}_object_similarity'] = object_similarity.astype(np.float16)
            payload[f'{prefix}_background_similarity'] = background_similarity.astype(np.float16)
            step['blocks'][str(block)] = {
                'median_object_similarity_p70': float(np.median(object_similarity[candidates[70]])),
                'median_match_margin_p70': float(np.median(margin[candidates[70]])),
                'positive_margin_fraction_p70': float((margin[candidates[70]] > 0).mean()),
                'median_match_margin_outside_p70': (
                    float(np.median(margin[~candidates[70]]))
                    if (~candidates[70]).any() else None),
                'median_normalized_displacement_p70': float(np.median(match_distance[candidates[70]])),
                'near_diagonal_fraction_p70': float((match_distance[candidates[70]]
                                                    <= 1 / min(height, width)).mean()),
            }
            # Correspondence color: red = source x, green = source y.
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[..., 0] = (index % width * 255 / max(width - 1, 1)).astype(np.uint8)
            rgb[..., 1] = (index // width * 255 / max(height - 1, 1)).astype(np.uint8)
            rgb[~candidates[70]] = (rgb[~candidates[70]] * 0.25).astype(np.uint8)
            Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST).save(
                self.output / f'match_scale_{scale:02d}_{prefix}.png')
            signed = np.clip(margin / 0.2, -1, 1)
            margin_rgb = np.zeros((height, width, 3), dtype=np.uint8)
            margin_rgb[..., 0] = (np.maximum(-signed, 0) * 255).astype(np.uint8)
            margin_rgb[..., 1] = (np.maximum(signed, 0) * 255).astype(np.uint8)
            Image.fromarray(margin_rgb).resize((256, 256), Image.Resampling.NEAREST).save(
                self.output / f'margin_scale_{scale:02d}_{prefix}.png')

        np.savez_compressed(self.output / f'object_match_scale_{scale:02d}.npz', **payload)
        low, high = np.percentile(attention_grid[envelope_grid], (5, 95))
        normalized = np.clip((attention_grid - low) / max(high - low, 1e-6), 0, 1)
        overview = np.zeros((height, width * 7, 3), dtype=np.uint8)
        for col, mask in enumerate((source_grid, change_grid)):
            overview[:, col * width:(col + 1) * width] = np.repeat(
                (mask.astype(np.uint8) * 255)[..., None], 3, axis=-1)
        overview[:, 2 * width:3 * width] = np.repeat(
            (normalized * 255).astype(np.uint8)[..., None], 3, axis=-1)
        for col, mask in enumerate((envelope_grid, candidates[50], candidates[70], candidates[85]), 3):
            overview[:, col * width:(col + 1) * width] = np.repeat(
                (mask.astype(np.uint8) * 255)[..., None], 3, axis=-1)
        Image.fromarray(overview).resize((7 * 256, 256), Image.Resampling.NEAREST).save(
            self.output / f'object_candidates_scale_{scale:02d}.png')
        self.steps.append(step)

    def finish(self):
        if not self.steps:
            raise RuntimeError('No correspondence scales were recorded')
        (self.output / 'match_probe_summary.json').write_text(json.dumps({
            'interpretation': ('Candidates are attention-ranked regions inside the fixed canvas; '
                               'they are hypotheses, not verified target object masks. Green margin '
                               'means source-object keys outrank source-background keys. Source '
                               'coordinate colors should form coherent parts across adjacent target '
                               'cells; a high margin alone is not proof of correct alignment. '
                               'High near-diagonal fraction may reflect RoPE position bias.'),
            'steps': self.steps,
        }, indent=2))


if __name__ == '__main__':
    main(
        variants=(ScheduleVariant('target_all_scales', True, 0.10),),
        default_output=Path('results/levar_object_correspondence_dog'),
        match_probe_factory=ObjectCorrespondenceProbe,
        match_probe_scales=(5, 6, 7, 8),
        match_probe_blocks=(4, 8, 12),
    )
