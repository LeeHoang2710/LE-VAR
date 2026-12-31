"""
CPU self-test of the name test (tools/name_test.py). No weights; seconds.

    python3 tools/test_name_test.py

Checks: the records of the three settings differ only in the prompts; the source prompt the runner builds from them; the
object phrase is part of the target prompt; the images exist in IMBA; the sheet is drawn with missing images.
"""
import os
import os.path as osp
import sys
import tempfile

from PIL import Image

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))
from infinity.models.cpam_editor import head_word                                                   # noqa: E402
from name_test import CASES, SETTINGS, VARIANT, build_records, make_sheet                           # noqa: E402
from run_edit3_baseline import class_prompt, source_class                                           # noqa: E402

DATA = os.environ.get('DATA_ROOT') or osp.join(ROOT, 'data/CPAM/datasets/final_dataset_IMBA')
ok = True


def check(name, cond):
    global ok
    print(f'[{"ok" if cond else "FAIL"}] {name}')
    ok = ok and bool(cond)


recs = build_records(list(CASES), [0, 1, 2])
check('27 records, seed 0 first', len(recs) == 27 and all(r['seed'] == 0 for r in recs[:9]))
one, two, three = recs[:3]
check('setting 1: generic target, null source', one['target_text'] == 'A photo of a sitting dog.' and one['src_prompt'] == 'null')
check('setting 2: name in the target only',
      two['target_text'] == 'A photo of a sitting German Shepherd dog.' and two['src_prompt'] == 'null')
check('setting 3: same target, named source', three['target_text'] == two['target_text'] and three['src_prompt'] == 'class')
check('source prompt of setting 3', class_prompt(source_class(three), 'A photo of {}.') == 'A photo of a German Shepherd dog.')
check('the object phrase is in the target prompt', all(r['object_prompt'].split(' ', 1)[1] in r['target_text'] for r in recs))
check('the head noun is still dog / bird', all(head_word(r['object_prompt']) == CASES[r['case']]['generic'] for r in recs))
check('images and masks exist', all(osp.exists(osp.join(DATA, 'images', r['img_name'])) and osp.exists(
    osp.join(DATA, 'masks', osp.splitext(r['img_name'])[0] + '.png')) for r in recs))
with tempfile.TemporaryDirectory() as run:
    check('no images: no sheet', make_sheet(recs, run) is None)
    d = osp.join(run, '001_dog2_standing')
    os.makedirs(d)
    for f in ('source.png', f'{VARIANT}_edited.png'):
        Image.new('RGB', (64, 64), 'blue').save(osp.join(d, f))
    im = make_sheet(recs, run, {1: 0.5}, size=50)
    check('sheet with missing images', im is not None and im.size == (54 * (1 + len(SETTINGS)), 98 * 9))

print('all ok' if ok else 'FAILED')
sys.exit(0 if ok else 1)
