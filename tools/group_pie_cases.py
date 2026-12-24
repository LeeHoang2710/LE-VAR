#!/usr/bin/env python3
"""Create semantic groups / splits for the 700 PIE-Bench cases.

Fine groups (7):
  object_existence     change_object (1) + add_object (2) + delete_object (3)
  pose_action          change_pose (5)
  attribute_appearance change_color (6) + change_material (7)
  local_content        change_content (4)
  background_scene     change_background (8)
  global_style         change_style (9)
  random_mixed         random (0)

Macro groups (7):
  change_object        change_object (1)
  add_object           add_object (2)
  delete_object        delete_object (3)
  pose_edit            change_pose (5)
  attribute_edit       change_color + change_material + change_content
  global_edit          change_background + change_style
  random_mixed         random (0)
"""
import csv
import json
import os.path as osp

TYPE_NAMES = {
    '0': 'random', '1': 'change_object', '2': 'add_object', '3': 'delete_object',
    '4': 'change_content', '5': 'change_pose', '6': 'change_color',
    '7': 'change_material', '8': 'change_background', '9': 'change_style',
}

FINE_GROUPS = [
    ('object_existence', 'Change / add / delete object', ['1', '2', '3']),
    ('pose_action', 'Change pose / action', ['5']),
    ('attribute_appearance', 'Change color / material', ['6', '7']),
    ('local_content', 'Change content / local attribute', ['4']),
    ('background_scene', 'Change background / scene', ['8']),
    ('global_style', 'Change global style', ['9']),
    ('random_mixed', 'Random mixed edits', ['0']),
]
MACRO_GROUPS = [
    ('change_object', 'Change object identity (replacement)', ['1']),
    ('add_object', 'Add a new object', ['2']),
    ('delete_object', 'Delete / remove an object', ['3']),
    ('pose_edit', 'Pose / action edit', ['5']),
    ('attribute_edit', 'Attribute / appearance / local content edits', ['4', '6', '7']),
    ('global_edit', 'Background / global style edits', ['8', '9']),
    ('random_mixed', 'Random mixed edits', ['0']),
]


def main():
    root = 'data/PIE_Bench'
    mapping = json.loads(open(osp.join(root, 'mapping_file.json')).read())
    labels_path = osp.join(root, 'retain_object.json')
    labels = json.loads(open(labels_path).read()) if osp.exists(labels_path) else {}

    fine_by_type = {t: (name, desc) for name, desc, types in FINE_GROUPS for t in types}
    macro_by_type = {t: (name, desc) for name, desc, types in MACRO_GROUPS for t in types}

    rows = []
    groups = {name: {'name': name, 'description': desc, 'types': types, 'n': 0, 'case_ids': []}
              for name, desc, types in FINE_GROUPS}
    macros = {name: {'name': name, 'description': desc, 'types': types, 'n': 0, 'case_ids': []}
              for name, desc, types in MACRO_GROUPS}

    for cid, row in sorted(mapping.items()):
        tid = str(row.get('editing_type_id', ''))
        fg, _ = fine_by_type.get(tid, ('unknown', tid))
        mg, _ = macro_by_type.get(tid, ('unknown', tid))
        rec = {
            'id': cid,
            'editing_type_id': tid,
            'category': TYPE_NAMES.get(tid, f'type_{tid}'),
            'group': fg,
            'macro_group': mg,
            'retain_object': str(bool(labels.get(cid, False))).lower(),
            'editing_instruction': row.get('editing_instruction', ''),
        }
        rows.append(rec)
        groups[fg]['n'] += 1
        groups[fg]['case_ids'].append(cid)
        macros[mg]['n'] += 1
        macros[mg]['case_ids'].append(cid)

    out = {'fine_groups': groups, 'macro_groups': macros,
           'definitions': {'fine': [{'group': n, 'description': d, 'types': t} for n, d, t in FINE_GROUPS],
                           'macro': [{'group': n, 'description': d, 'types': t} for n, d, t in MACRO_GROUPS]}}
    json.dump(out, open(osp.join(root, 'groups.json'), 'w'), indent=2)
    with open(osp.join(root, 'groups.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print('Fine groups:')
    for name, desc, types in FINE_GROUPS:
        print(f'  {name:22s} {groups[name]["n"]:3d}  types={types}  ({desc})')
    print('Macro groups:')
    for name, desc, types in MACRO_GROUPS:
        print(f'  {name:22s} {macros[name]["n"]:3d}  types={types}  ({desc})')


if __name__ == '__main__':
    main()
