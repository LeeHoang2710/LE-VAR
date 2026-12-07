"""Run ten PIE-Bench source/target pairs with the official MLN mask method."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run import ROOT, UPSTREAM, preflight, run

HERE = Path(__file__).resolve().parent


def load_cases(manifest_path):
    cases = json.loads(manifest_path.read_text())
    if len(cases) != 10 or len({case['id'] for case in cases}) != 10:
        raise ValueError('Expected exactly ten cases with unique IDs')
    for case in cases:
        image = (manifest_path.parent / case['image']).resolve()
        case['resolved_image'] = image
        preflight(image, case['sha256'])
        if not case['source'].strip() or not case['target'].strip():
            raise ValueError(f'Empty prompt for case {case["id"]}')
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=HERE / 'more_10.json')
    parser.add_argument('--resolution', type=int, choices=(512, 1024), default=512)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/mln_more_10')
    parser.add_argument('--check', action='store_true', help='Validate all data without loading weights')
    args = parser.parse_args()
    cases = load_cases(args.manifest.resolve())
    if args.check:
        print(f'Validated {len(cases)} cases, image checksums, and pinned MLN code.')
        for case in cases:
            print(f'{case["id"]}: {case["source"]} -> {case["target"]}')
        return

    import sys
    if sys.platform == 'darwin':
        raise RuntimeError('Official MLN requires a Linux CUDA machine.')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Official MLN requires CUDA.')
    sys.path.insert(0, str(UPSTREAM))
    from methods.mln import MLN

    editor = MLN(args.resolution)
    for index, case in enumerate(cases, 1):
        print(f'[{index}/{len(cases)}] {case["id"]}', flush=True)
        run(SimpleNamespace(input=case['resolved_image'], source=case['source'],
                            target=case['target'], resolution=args.resolution,
                            output=args.output / case['id'],
                            expected_sha256=case['sha256']), editor=editor)


if __name__ == '__main__':
    main()
