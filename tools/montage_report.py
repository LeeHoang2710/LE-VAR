"""Labelled overview for a reader who does not know the runs: Source | Prompt | results.
  python3 tools/montage_report.py --out outputs/x.png --col "Title=dir:variant" [--col ...] --source_dir dir --ids 0,4"""
import argparse
import glob
import json
import os
import textwrap

from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--source_dir', required=True)
p.add_argument('--col', action='append', required=True)
p.add_argument('--ids', required=True)
p.add_argument('--title', default='')
p.add_argument('--note', default='')
p.add_argument('--size', type=int, default=360)
p.add_argument('--blocks', type=int, default=1, help='split the rows into this many side-by-side blocks')
p.add_argument('--row_note', action='append', default=[], help='"idx=text" (grey) or "idx=!text" (red), under the prompt')
a = p.parse_args()
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'
if not os.path.exists(FONT % ''):
    import matplotlib
    FONT = os.path.join(matplotlib.get_data_path(), 'fonts/ttf/DejaVuSans%s.ttf')
font = lambda s, b=False: ImageFont.truetype(FONT % ('-Bold' if b else ''), s)
S, G, TW, HEAD, TOP = a.size, 8, 270, 84, 64 if a.title else 0
prompts = {r['idx']: r['target_text'] for r in map(json.loads, open(f'{a.source_dir}/results.jsonl'))}
ids = [int(x) for x in a.ids.split(',')]
cols = [(t, *spec.rsplit(':', 1)) for t, spec in (c.split('=', 1) for c in a.col)]
BW, GAP = G + S + G + TW + G + (S + G) * len(cols), 36
W = BW * a.blocks + GAP * (a.blocks - 1)
rows = -(-len(ids) // a.blocks)
note = textwrap.wrap(a.note, int(W / 13))
row_note = dict(x.split('=', 1) for x in a.row_note)
im = Image.new('RGB', (W, TOP + HEAD + (S + G) * rows + 30 * len(note) + 20), 'white')
d = ImageDraw.Draw(im)
if a.title:
    d.text((W / 2, TOP / 2 + 4), a.title, font=font(30, True), fill='black', anchor='mm')
xs = [G, G + S + G] + [G + S + G + TW + G + (S + G) * i for i in range(len(cols))]
for bx in [(BW + GAP) * b for b in range(a.blocks)]:
  for x, w, t in zip(xs, [S, TW] + [S] * len(cols), ['Ảnh gốc', 'Prompt'] + [c[0] for c in cols]):
    d.multiline_text((bx + x + w / 2, TOP + HEAD / 2), t.replace('\\n', '\n'), font=font(21, True), fill='black', anchor='mm',
                     align='center')
for r, i in enumerate(ids):
    bx, y = (BW + GAP) * (r // rows), TOP + HEAD + (r % rows) * (S + G)
    name = os.path.basename(glob.glob(f'{a.source_dir}/{i:03d}_*')[0])
    paste = lambda f, x: im.paste(Image.open(f).convert('RGB').resize((S, S), Image.LANCZOS), (bx + x, y))
    paste(f'{a.source_dir}/{name}/source.png', xs[0])
    d.multiline_text((bx + xs[1] + TW / 2, y + S * 0.4), '\n'.join(textwrap.wrap(prompts[i], 17)), font=font(23), fill='black',
                     anchor='mm', align='center', spacing=8)
    t = row_note.get(str(i), '')
    if t:
        d.multiline_text((bx + xs[1] + TW / 2, y + S * 0.76), '\n'.join(textwrap.wrap(t.lstrip('!'), 24)), font=font(17),
                         fill=(200, 30, 30) if t[0] == '!' else (90, 90, 90), anchor='mm', align='center')
    for x, (_, run, variant) in zip(xs[2:], cols):
        paste(f'{run}/{name}/{variant}_edited.png', x)
for n, line in enumerate(note):
    d.text((G + 4, TOP + HEAD + rows * (S + G) + 8 + 30 * n), line, font=font(20), fill=(70, 70, 70))
im.save(a.out)
print(a.out, im.size)
