"""
Probe: can Infinity name the source animal from the image's own bits? (docs/EDIT11_TRANSPORT.md)

For every candidate X the source bits are teacher-forced under "A photo of a X."; the score is the mean log-likelihood
per bit over the object's tokens and the scales --name_scales, before CFG and temperature. The highest score wins.
No extra network. The true names (tools/name_test.py) are used only to report the rank.
Example: OUT_DIR=outputs/name_probe SCRIPT=tools/probe_name.py bash scripts/edit3_baseline.sh
"""
import json
import os
import os.path as osp
import sys

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from name_test import CASES
from run_infinity import load_tokenizer, load_visual_tokenizer, load_transformer, encode_prompt, transform
from run_edit3_baseline import build_parser, class_prompt
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from infinity.models.cpam_editor import load_cpam_mask, transform_mask
from infinity.models.edit3_baseline import BaselineConfig, baseline_edit, _frac

CANDIDATES = dict(
    dog=['German Shepherd dog', 'Shiba Inu dog', 'Golden Retriever dog', 'Labrador Retriever dog', 'Siberian Husky dog',
         'Beagle dog', 'Poodle dog', 'Border Collie dog', 'Akita dog', 'Belgian Malinois dog', 'Rottweiler dog',
         'Corgi dog', 'Dachshund dog', 'Boxer dog', 'Chow Chow dog', 'Dalmatian dog'],
    bird=['kingfisher bird', 'sparrow bird', 'robin bird', 'parrot bird', 'woodpecker bird', 'hummingbird', 'eagle bird',
          'owl bird', 'blue jay bird', 'crow bird', 'seagull bird', 'finch bird', 'swallow bird', 'bee-eater bird'])


def main():
    p = build_parser()
    p.add_argument('--name_scales', default='2-10', help='1-based')
    args = p.parse_args()
    lo, hi = (int(v) - 1 for v in args.name_scales.split('-'))
    scales = list(range(lo, hi + 1))
    tok, enc = load_tokenizer(t5_path=args.text_encoder_ckpt)
    vae = load_visual_tokenizer(args)
    inf = load_transformer(vae, args)
    os.makedirs(args.out_dir, exist_ok=True)
    out = {}
    for case, c in CASES.items():
        stem = osp.splitext(c['img_name'])[0]
        pil = Image.open(osp.join(args.data_root, 'images', c['img_name'])).convert('RGB')
        tmpl = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - pil.size[1] / pil.size[0]))]
        H, W = dynamic_resolution_h_w[tmpl][args.pn]['pixel']
        ss = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[tmpl][args.pn]['scales']]
        m = torch.from_numpy(transform_mask(load_cpam_mask(osp.join(args.data_root, 'masks', f'{stem}.png')), H, W)).cuda()
        cfg = BaselineConfig(retain=False, keep_scales=len(ss), log_src_mass=False)
        ll = {}
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            bits = vae.encode(transform(pil, H, W)[None].cuda(), scale_schedule=ss)[3]
            for name in [c['generic']] + CANDIDATES[c['generic']]:
                text = encode_prompt(tok, enc, class_prompt(name, args.src_class_template))
                rec = baseline_edit(inf, vae, ss, bits, text, m, cfg, record_scales=scales, last_scale=hi)['records']
                v = []
                for r in rec:
                    z = r['z_tgt'].float()
                    b = bits[r['si']].reshape(z.shape).float()
                    w = _frac(m, *r['hw']).flatten()
                    v.append(float((F.logsigmoid((2 * b - 1) * z).mean(-1) * w).sum() / w.sum()))
                ll[name] = v
        base = np.array(ll.pop(c['generic']))
        gain = {k: (np.array(v) - base) for k, v in ll.items()}                 # against the plain class name
        rank = sorted(gain, key=lambda k: -gain[k].mean())
        out[case] = dict(true=c['name'], rank=rank.index(c['name']) + 1, order=rank,
                         gain={k: gain[k].tolist() for k in rank})
        print(f"\n{case}: true name {c['name']!r} is number {rank.index(c['name']) + 1} of {len(rank)}")
        for k in rank[:5]:
            print(f'   {k:26s} {1000 * gain[k].mean():+7.2f}e-3 nats/bit over {c["generic"]!r}')
        per = [sorted(gain, key=lambda k: -gain[k][i]).index(c['name']) + 1 for i in range(len(scales))]
        print('   rank per scale', dict(zip([s + 1 for s in scales], per)), flush=True)
    with open(osp.join(args.out_dir, 'names.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('done')


if __name__ == '__main__':
    main()
