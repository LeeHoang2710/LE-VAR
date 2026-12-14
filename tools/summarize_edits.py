"""
Summarise results.jsonl of one or more runs: how much each edit changed the image.

    python3 tools/summarize_edits.py outputs/sweep_*/

change_in  = mean |edited - source| inside the final mask (0-255): ~recon_err_in means "copy of the source"
change_out = the same outside the mask: ~0 with the blend (background kept)
"""
import sys, json, os.path as osp
from collections import defaultdict

for run in sys.argv[1:]:
    path = osp.join(run, 'results.jsonl') if osp.isdir(run) else run
    if not osp.exists(path):
        print(f'{run}: no results.jsonl'); continue
    groups = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if 'change_in' not in r:
            continue
        kind = 'retain' if r['retain_object'] else (r['kind'] + ('+alter' if r['mask'] != r['img_name'].rsplit('.', 1)[0] else ''))
        groups[(r['variant'], kind)].append(r)
    print(f'\n== {run}')
    print(f'{"variant":8s} {"kind":20s} {"n":>3s} {"change_in":>9s} {"recon_in":>8s} {"copy%":>6s} {"change_out":>10s} {"area0->M":>11s}')
    for (v, k), rs in sorted(groups.items()):
        n = len(rs)
        ci = sum(r['change_in'] for r in rs) / n
        rc = sum(r['recon_err_in'] for r in rs) / n
        co = sum(r['change_out'] for r in rs) / n
        copy = 100 * sum(r['change_in'] < 2 * r['recon_err_in'] + 3 for r in rs) / n   # barely above VAE error
        a0 = sum(r['mask_area_input'] for r in rs) / n
        a1 = sum(r['mask_area_pred'] for r in rs) / n
        print(f'{v:8s} {k:20s} {n:3d} {ci:9.1f} {rc:8.1f} {copy:6.0f} {co:10.1f} {a0:5.2f}->{a1:4.2f}')
