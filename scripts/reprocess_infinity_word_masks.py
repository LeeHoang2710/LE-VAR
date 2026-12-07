"""Build T5-word difference masks from saved Infinity attention maps, without CUDA."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'infinity/models'))
from t5_word_alignment import aligned_word_pairs, content_word_spans

sys.path.insert(0, str(ROOT))
from experiments.mln_figure5.run import render


def process(case_dir, quantile):
    metadata = json.loads((case_dir / 'metadata.json').read_text())
    with np.load(case_dir / 'attention_maps.npz') as saved:
        source_maps = saved['source'].astype(np.float32)
        target_maps = saved['target'].astype(np.float32)
    source_tokens = metadata['source_tokens']
    target_tokens = metadata['target_tokens']
    if len(source_maps) != len(source_tokens) or len(target_maps) != len(target_tokens):
        raise ValueError(f'{case_dir}: attention and T5 token counts differ')
    source_spans = content_word_spans(source_tokens)
    target_spans = content_word_spans(target_tokens)
    source_words = [word for word, _ in source_spans]
    target_words = [word for word, _ in target_spans]
    pairs, changed = aligned_word_pairs(source_words, target_words)
    if not changed:
        raise ValueError(f'{case_dir}: source and target content words are identical')
    source_word_maps = [source_maps[list(indices)].sum(0) for _, indices in source_spans]
    target_word_maps = [target_maps[list(indices)].sum(0) for _, indices in target_spans]
    zero = np.zeros_like(source_maps[0])
    source = np.stack([source_word_maps[i] if i is not None else zero for i, _ in pairs])
    target = np.stack([target_word_maps[j] if j is not None else zero for _, j in pairs])
    per_word = np.abs(source - target)
    peak = float(per_word.max())
    difference = (per_word / peak).mean(0) if peak > 0 else np.zeros_like(zero)
    difference /= max(float(difference.max()), 1e-12)
    mask = (difference > np.quantile(difference, quantile)).astype(np.float32)
    source_labels = [source_words[i] if i is not None else '∅' for i, _ in pairs]
    target_labels = [target_words[j] if j is not None else '∅' for _, j in pairs]
    image = Image.open(case_dir / 'original.png').convert('RGB')
    render(image, target, source, difference, mask, source_labels, target_labels,
           metadata['source_prompt'], metadata['target_prompt'],
           case_dir / 'figure_t5_word.png',
           caption='Infinity T5 word alignment; shared attention scale; D display p99.5',
           image_label='Source image',
           difference_white=max(float(np.quantile(difference, 0.995)), 1e-12))
    Image.fromarray((mask * 255).astype(np.uint8), 'L').save(
        case_dir / 'mask_t5_word_grid.png')
    np.savez_compressed(case_dir / 'word_attention_maps.npz', source=source,
                        target=target, difference=difference, mask=mask)
    changed_arrays = np.stack([per_word[pairs.index(pair)] for pair in changed])
    changed_indices = [pairs.index(pair) for pair in changed]
    changed_source = source[changed_indices].ravel()
    changed_target = target[changed_indices].ravel()
    changed_cosine = float(np.dot(changed_source, changed_target) /
                           max(float(np.linalg.norm(changed_source) *
                                     np.linalg.norm(changed_target)), 1e-12))
    relative_change = float(changed_arrays.mean() /
                            max(float((np.abs(changed_source).mean() +
                                       np.abs(changed_target).mean()) / 2), 1e-12))
    report = dict(quantile=quantile, source_words=source_labels,
                  target_words=target_labels, changed_word_pairs=[
                      [source_words[i] if i is not None else None,
                       target_words[j] if j is not None else None]
                      for i, j in changed],
                  changed_mean_absolute=float(changed_arrays.mean()),
                  changed_relative_mean_absolute=relative_change,
                  changed_cosine_similarity=changed_cosine,
                  all_mean_absolute=float(per_word.mean()),
                  selected_fraction=float(mask.mean()),
                  note='Attention on the source image; this is not a generated target silhouette.')
    (case_dir / 'word_mask_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    return case_dir / 'figure_t5_word.png'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='A case directory or parent directory of saved attention_maps.npz')
    parser.add_argument('--quantile', type=float, default=0.80)
    args = parser.parse_args()
    if not 0 < args.quantile < 1:
        parser.error('--quantile must lie in (0, 1)')
    cases = ([args.input] if (args.input / 'attention_maps.npz').is_file()
             else sorted(path.parent for path in args.input.rglob('attention_maps.npz'))
             if args.input.is_dir() else [])
    if not cases:
        parser.error(f'No attention_maps.npz found under {args.input}')
    for case_dir in cases:
        print(f'Saved {process(case_dir, args.quantile)}')


if __name__ == '__main__':
    main()
