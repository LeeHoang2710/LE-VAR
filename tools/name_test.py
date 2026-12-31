"""
Name test (docs/EDIT10_NAMES.md): does naming the source animal bring its shape back, and in which prompt?

    python3 tools/name_test.py records --out <data.json> [--cases dog,shiba,bird] [--seeds 0,1,2]
    python3 tools/name_test.py sheet --records <data.json> --run <run_dir> [--scores <scores.csv>]

records: one record per (seed, case, setting) for tools/run_edit3_baseline.py --data_file, so the model loads once.
sheet:   <run_dir>/names.png, rows = case x seed, columns = source and the three settings; prints DINOv2 per setting.
"""
import argparse
import csv
import json
import os.path as osp

VARIANT = 'restore_retain'
SETTINGS = ('1_current', '2_name_target', '3_name_both')
CASES = dict(
    dog=dict(img_name='dog2_standing.png', target='A photo of a sitting {}.', object_prompt='a sitting {}',
             generic='dog', name='German Shepherd dog'),
    shiba=dict(img_name='dog_01.jpeg', target='A photo of a sitting {}.', object_prompt='a sitting {}',
               generic='dog', name='Shiba Inu dog'),
    bird=dict(img_name='bird.jpeg', target='A photo of a {} spreading wings.', object_prompt='a {}',
              generic='bird', name='kingfisher bird'))


def build_records(cases, seeds):
    """Seeds are the outer loop: an interrupted run still has complete seeds."""
    out = []
    for seed in seeds:
        for case in cases:
            c = CASES[case]
            for setting in SETTINGS:
                word = c['generic'] if setting == '1_current' else c['name']
                rec = dict(img_name=c['img_name'], target_text=c['target'].format(word), object='foreground',
                           alter_mask=None, retain_object=True, object_prompt=c['object_prompt'].format(word),
                           case=case, setting=setting, seed=seed,
                           src_prompt='class' if setting == '3_name_both' else 'null')
                if setting == '3_name_both':
                    rec['source_class'] = c['name']
                out.append(rec)
    return out


def make_sheet(records, run, scores=None, size=300):
    """PIL image, or None if nothing is done yet. scores: {record index: DINOv2 similarity}."""
    from PIL import Image, ImageDraw
    head, gap, scores = 44, 4, scores or {}
    cell = {(r['case'], r['seed'], r['setting']): i for i, r in enumerate(records)}
    rows = [(c, s) for c in dict.fromkeys(r['case'] for r in records) for s in sorted({r['seed'] for r in records})]
    im = Image.new('RGB', ((size + gap) * (1 + len(SETTINGS)), (size + head + gap) * len(rows)), 'white')
    draw, found = ImageDraw.Draw(im), 0
    for y, (case, seed) in enumerate(rows):
        top, has_source = y * (size + head + gap), False
        for x, setting in enumerate(SETTINGS, 1):
            i = cell[(case, seed, setting)]
            r = records[i]
            rec_dir = osp.join(run, f"{i:03d}_{osp.splitext(r['img_name'])[0]}")
            path, left = osp.join(rec_dir, f'{VARIANT}_edited.png'), x * (size + gap)
            source = f"A photo of a {r['source_class']}." if r['src_prompt'] == 'class' else 'null'
            score = f' | DINO {scores[i]:.2f}' if i in scores else ''
            draw.text((left + 2, top + 2), f'{setting}{score}\n{r["target_text"]}\nsource: {source}', fill='black', spacing=1)
            if osp.exists(path):
                im.paste(Image.open(path).convert('RGB').resize((size, size), Image.LANCZOS), (left, top + head))
                found += 1
                if not has_source:
                    src = Image.open(osp.join(rec_dir, 'source.png')).convert('RGB')
                    im.paste(src.resize((size, size), Image.LANCZOS), (0, top + head))
                    has_source = True
            else:
                draw.text((left + 10, top + head + 10), 'missing', fill='red')
        draw.text((2, top + 2), f'source: {case}, seed {seed}', fill='black')
    return im if found else None


def read_scores(path):
    with open(path) as f:
        return {int(r['idx']): float(r['dino_id']) for r in csv.DictReader(f) if r['variant'] == VARIANT}


def print_scores(records, scores):
    cases = list(dict.fromkeys(r['case'] for r in records))
    print(f'\nDINOv2 similarity to the source object\n{"setting":16s}' + ''.join(f'{c:>8s}' for c in cases) + f'{"mean":>8s}')
    for setting in SETTINGS:
        per = [[scores[i] for i, r in enumerate(records) if (r['case'], r['setting']) == (c, setting) and i in scores]
               for c in cases]
        flat = [v for p in per for v in p]
        print(f'{setting:16s}' + ''.join(f'{sum(p) / len(p):8.2f}' if p else f'{"-":>8s}' for p in per)
              + (f'{sum(flat) / len(flat):8.2f}' if flat else f'{"-":>8s}'))
    print('DINOv2 also rises when the old pose comes back: decide on names.png, not on this table.')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('records')
    a.add_argument('--out', required=True)
    a.add_argument('--cases', default='dog,shiba,bird')
    a.add_argument('--seeds', default='0,1,2')
    b = sub.add_parser('sheet')
    b.add_argument('--records', required=True)
    b.add_argument('--run', required=True)
    b.add_argument('--scores', default='')
    args = p.parse_args()
    if args.cmd == 'records':
        recs = build_records([c.strip() for c in args.cases.split(',') if c.strip()],
                             [int(s) for s in args.seeds.split(',') if s.strip()])
        with open(args.out, 'w') as f:
            json.dump(recs, f, indent=1)
        print(len(recs))                                                  # read by scripts/name_test.sh
        return
    with open(args.records) as f:
        records = json.load(f)
    scores = read_scores(args.scores) if args.scores and osp.exists(args.scores) else {}
    im = make_sheet(records, args.run, scores)
    if im is None:
        raise SystemExit(f'no edited images in {args.run}')
    path = osp.join(args.run, 'names.png')
    im.save(path)
    print(f'saved {path}')
    if scores:
        print_scores(records, scores)


if __name__ == '__main__':
    main()
