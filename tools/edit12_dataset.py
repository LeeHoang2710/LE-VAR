"""
edit12 on every animal pose edit of the dataset, one seed (docs/EDIT11_TRANSPORT.md).

    python3 tools/edit12_dataset.py records      # outputs/edit12_dataset/records_in.json
    RECORDS=outputs/edit12_dataset/records_in.json OUT_DIR=outputs/edit12_dataset \
        RUNS=base,lgate_6-13_w1,lgate_6-13_w1_v1 bash scripts/edit11_transport.sh --pose free
    python3 tools/edit12_dataset.py sheets       # sheet_*.png and mean scores; also works on an unfinished run

Records: the dataset's own prompts, then the dogs and the kingfisher again with the breed in both prompts (case ends in n).
"""
import argparse
import collections
import glob
import json
import os
import os.path as osp
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from name_test import CASES                                                                        # noqa: E402

DATA = 'data/CPAM/datasets/final_dataset_IMBA/data.json'
ANIMALS = dict(cho=['dog2_standing.png', 'dog_01.jpeg'], chim=['bird.png', 'bird.jpeg', 'flamingo.jpeg'],
               meo=['cat_3.jpeg', 'new_cat_3.jpeg'],
               thu_lon=['giraffe.jpeg', 'white_horse2.png', 'drinking_horse.png', 'bear3.jpeg', 'elephant.jpeg'],
               hai_con=['two_birds.jpg', 'goat_and_cat.jpg'])
NAMES = {CASES[c]['img_name']: CASES[c]['name'] for c in CASES} | {'bird.png': CASES['bird']['name']}
MAIN, VETO = 'lgate_6-13_w1', 'lgate_6-13_w1_v1'


def records(out):
    with open(DATA) as f:
        data = json.load(f)
    order = {n: g for g, names in enumerate(ANIMALS.values()) for n in names}
    # an object that stays is a pose edit; the images with two animals go last
    keep = [i for i, r in enumerate(data) if r['img_name'] in order and r['retain_object'] and r['object'] == 'foreground']
    keep.sort(key=lambda i: (data[i]['img_name'] in ANIMALS['hai_con'], i))
    rows = [dict(data[i], case=f'{i:03d}', setting='1_current', seed=0, src_prompt='null') for i in keep]
    for i in keep:
        name = NAMES.get(data[i]['img_name'])
        if name:
            put = lambda t: t.replace(name.split()[-1], name, 1)
            rows.append(dict(data[i], target_text=put(data[i]['target_text']), object_prompt=put(data[i]['object_prompt']),
                             case=f'{i:03d}n', setting='3_name_both', seed=0, src_prompt='class', source_class=name))
    os.makedirs(out, exist_ok=True)
    with open(osp.join(out, 'records_in.json'), 'w') as f:
        json.dump(rows, f, indent=1)
    print(len(rows), 'records')


def sheet(path, heads, rows, w=400, bar=26):
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 17)
    im = Image.new('RGB', (w * len(heads), bar + (w + bar) * len(rows)), 'white')
    d = ImageDraw.Draw(im)
    for x, h in enumerate(heads):
        d.text((x * w + 5, 4), h, fill='black', font=font)
    for y, (text, images) in enumerate(rows):
        top = bar + y * (w + bar)
        d.text((5, top + 3), text, fill=(170, 0, 0), font=font)
        for x, p in enumerate(images):
            im.paste(Image.open(p).convert('RGB').resize((w - 3, w - 3), Image.LANCZOS), (x * w, top + bar))
    im.save(path)
    print(path, len(rows), 'rows')


def sheets(out):
    with open(osp.join(out, 'records.json')) as f:
        rec = {r['case']: dict(r, idx=i) for i, r in enumerate(json.load(f))}
    where = {c: osp.join(out, f"{r['idx']:03d}_{osp.splitext(r['img_name'])[0]}") for c, r in rec.items()}
    done = [c for c in rec if osp.exists(osp.join(where[c], f'{VETO}.png'))]
    img = lambda c, name: osp.join(where[c], f'{name}.png')
    title = lambda c: f"#{int(c.rstrip('n'))}  {rec[c]['target_text']}"
    for group, names in ANIMALS.items():
        rows = [(title(c), [img(c, k) for k in ('source', 'base', MAIN, VETO)]) for c in done
                if not c.endswith('n') and rec[c]['img_name'] in names]
        if rows:
            sheet(osp.join(out, f'sheet_{group}.png'),
                  ['ảnh gốc', 'dáng mới (chưa sửa bit)', 'OUTPUT edit12', 'OUTPUT edit12 + từ chối bit'], rows)
    rows = [(title(c), [img(c, 'source'), img(c[:-1], MAIN), img(c, 'base'), img(c, MAIN), img(c, VETO)])
            for c in done if c.endswith('n')]
    if rows:
        sheet(osp.join(out, 'sheet_co_ten.png'), ['ảnh gốc', 'OUTPUT, prompt gốc (không tên)', 'dáng mới, có tên giống',
                                                  'OUTPUT edit12, có tên', 'OUTPUT + từ chối, có tên'], rows)
    mean = collections.defaultdict(list)
    with open(osp.join(out, 'scores.jsonl')) as f:
        for x in map(json.loads, f):
            mean['có tên' if x['case'].endswith('n') else 'prompt gốc', x['run']].append((x['dino'], x['lab'], x['iou']))
    for k, v in mean.items():
        print(*k, f'n={len(v)}', 'dino lab iou:', np.round(np.nanmean(v, 0), 2))
    print(f'{len(done)}/{len(rec)} records done')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['records', 'sheets'])
    p.add_argument('--out', default='outputs/edit12_dataset')
    a = p.parse_args()
    {'records': records, 'sheets': sheets}[a.what](a.out)
