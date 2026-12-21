#!/usr/bin/env python3
"""Label PIE-Bench cases with retain_object (same source object identity kept).

Definition used here (matching CPAM/IMBA convention):
  retain_object=true  -> target keeps the source object/subject identity; edit may
                         change pose/action, expression, state, color, material,
                         shape, size, or local content attribute of that same object.
  retain_object=false -> edit replaces an object with a different identity, adds a
                         new object, deletes an object, or performs a background /
                         scene / lighting / weather / global style transformation.

Category defaults:
  change_object(1), add_object(2), delete_object(3), background(8), style(9) -> false
  pose(5), color(6) -> true
  change_content(4), material(7) -> true except explicit semantic replacements/adds
  random(0) -> true except explicit replacement/add/delete/background/style cases
"""
import argparse
import csv
import json
import os.path as osp

TYPE_NAMES = {
    '0': 'random', '1': 'change_object', '2': 'add_object', '3': 'delete_object',
    '4': 'change_content', '5': 'change_pose', '6': 'change_color',
    '7': 'change_material', '8': 'change_background', '9': 'change_style',
}

# Explicit overrides are only needed for mixed categories 0, 4, 7.
FALSE_OVERRIDES = {
    # ---- random (140): replacements, adds, deletes, background/weather/style --------
    '000000000002', '000000000003', '000000000004', '000000000006',
    '000000000008', '000000000009', '000000000010', '000000000012',
    '000000000013', '000000000015', '000000000016', '000000000018',
    '000000000019', '000000000020', '000000000022', '000000000025',
    '000000000026', '000000000028', '000000000029', '000000000030',
    '000000000033', '000000000034', '000000000035', '000000000036',
    '000000000037', '000000000039', '000000000041', '000000000046',
    '000000000048', '000000000050', '000000000051', '000000000052',
    '000000000053', '000000000054', '000000000055', '000000000056',
    '000000000057', '000000000061', '000000000062', '000000000064',
    '000000000065', '000000000066', '000000000067', '000000000068',
    '000000000069', '000000000070', '000000000073', '000000000074',
    '000000000075', '000000000076', '000000000077', '000000000078',
    '000000000079', '000000000080', '000000000081', '000000000085',
    '000000000086', '000000000087', '000000000088', '000000000090',
    '000000000091', '000000000093', '000000000095', '000000000096',
    '000000000098', '000000000099', '000000000100', '000000000101',
    '000000000103', '000000000104', '000000000107', '000000000108',
    '000000000111', '000000000113', '000000000114', '000000000115',
    '000000000116', '000000000118', '000000000119', '000000000121',
    '000000000122', '000000000124', '000000000126', '000000000127',
    '000000000128', '000000000130', '000000000132', '000000000133',
    '000000000135', '000000000137', '000000000138', '000000000139',
    # ---- change content (40): replacement/background/global transformations --------
    '411000000002', '411000000004', '412000000003', '413000000002',
    '413000000003', '414000000001', '414000000002', '414000000003',
    '421000000002', '423000000001', '424000000000', '424000000001',
    '424000000003',
    # ---- change material (40): add/replace/identity-changing transformations ------
    '712000000000', '712000000001', '722000000000', '722000000002',
    '723000000001', '723000000002', '723000000003', '724000000002',
}


def label_case(case_id: str, row: dict):
    tid = str(row.get('editing_type_id', ''))
    if tid in ('1', '2', '3', '8', '9'):
        return False, f'category:{TYPE_NAMES.get(tid, tid)}'
    if tid in ('5', '6'):
        return True, f'category:{TYPE_NAMES.get(tid, tid)}'
    if case_id in FALSE_OVERRIDES:
        return False, f'override:{TYPE_NAMES.get(tid, tid)}'
    return True, f'category:{TYPE_NAMES.get(tid, tid)}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pie_root', default='data/PIE_Bench')
    args = ap.parse_args()
    root = args.pie_root
    mapping = json.load(open(osp.join(root, 'mapping_file.json')))
    labels = {}
    reasons = {}
    counts = {}
    for cid, row in sorted(mapping.items()):
        lab, why = label_case(cid, row)
        labels[cid] = bool(lab)
        reasons[cid] = why
        key = (str(row.get('editing_type_id')), bool(lab))
        counts[key] = counts.get(key, 0) + 1
    json.dump(labels, open(osp.join(root, 'retain_object.json'), 'w'), indent=2, sort_keys=True)
    with open(osp.join(root, 'retain_object.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'editing_type_id', 'editing_type', 'retain_object', 'reason'])
        for cid in sorted(mapping):
            row = mapping[cid]
            tid = str(row.get('editing_type_id', ''))
            w.writerow([cid, tid, TYPE_NAMES.get(tid, tid),
                        'true' if labels[cid] else 'false', reasons[cid]])

    # Update index.csv with retain_object and reason columns, preserving existing columns.
    idx_path = osp.join(root, 'index.csv')
    if osp.exists(idx_path):
        with open(idx_path, newline='') as f:
            rows = list(csv.DictReader(f))
            fields = list(rows[0].keys()) if rows else []
        if 'retain_object' not in fields:
            fields.append('retain_object')
        if 'retain_reason' not in fields:
            fields.append('retain_reason')
        for r in rows:
            cid = r['id']
            r['retain_object'] = 'true' if labels[cid] else 'false'
            r['retain_reason'] = reasons[cid]
        with open(idx_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    total_t = sum(labels.values())
    print(f'retain_object: total={len(labels)} true={total_t} false={len(labels) - total_t}')
    for tid in sorted(TYPE_NAMES, key=int):
        t = counts.get((tid, True), 0)
        f = counts.get((tid, False), 0)
        print(f'  type {tid} {TYPE_NAMES[tid]:15s} true={t:3d} false={f:3d}')


if __name__ == '__main__':
    main()
