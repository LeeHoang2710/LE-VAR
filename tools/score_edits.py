"""
Score edit runs (outputs of tools/run_cpam_edit.py).

    gain     CLIP-L/14: cos(edited, target_text) - cos(source, target_text)   (how much the edit follows the prompt)
    pose     BLIP-VQA (Salesforce/blip-vqa-base) P(yes | yes, no) for "Is this <target_text>?" on the edited
             image ("A photo of a sitting dog." -> "Is this a sitting dog?"). Tracks pose/action edits that CLIP
             misses (exp5: standing dogs 0.02, sitting 0.9+). pose_src = the same on the source (~0 when the source
             does not already show the target).
    dino_id  DINOv2-base: cos(CLS of source crop, CLS of edited crop), crop = bbox of the predicted mask (identity;
             high also when nothing was edited: read with gain and the images)
    bg_out   mean |edited - source| outside the predicted mask (0-255; VAE reconstruction error is ~3.5)
    area0 / area   input / predicted mask area (fraction of the image)
    ghost    CLIPSeg(head noun of object_prompt) mean probability on the edited image inside the vacated region
             V = M_0 minus T (mask_input.png minus <variant>_mask_obj.png): lower = less old object left behind.
             NaN when there is no target map T (variant fixed) or V is empty.
    ghost_src  the same on the source image (where V still shows the old object): reference for ghost
    ghost_rel  ghost / ghost_src
    vac_area   area of V (fraction of the image)

usage: python -I tools/score_edits.py --out <csv> <run_dir> [<run_dir> ...]
Runs are labelled by their path relative to the common parent, so runs with the same folder name do not mix.
Prints the mean per (run, variant) and per (run, variant, image).
"""
import argparse
import csv
import json
import os
import os.path as osp
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
import re

from transformers import (AutoImageProcessor, AutoModel, BlipForQuestionAnswering, BlipProcessor, CLIPModel,
                          CLIPProcessor, CLIPSegForImageSegmentation, CLIPSegProcessor)

_HEAD_STOP = {'with', 'in', 'on', 'of', 'to', 'next', 'over', 'from', 'for', 'at', 'behind', 'facing', 'and', 'under',
              'holding', 'wearing', 'near', 'by', 'hits', 'sawed'}


def head_word(object_prompt: str) -> str:
    """Head noun of an object phrase (same heuristic as infinity/models/cpam_editor.head_word)."""
    words = [w.strip('.,!?;:"\'') for w in (object_prompt or '').split()]
    words = [w for w in words if w]
    for j, w in enumerate(words):
        if j > 0 and w.lower() in _HEAD_STOP:
            words = words[:j]
            break
    cand = [w for w in words if not w.lower().endswith('ing')] or words
    return cand[-1] if cand else (object_prompt or 'object')


def pose_question(target_text: str) -> str:
    """'A photo of a sitting dog.' -> 'Is this a sitting dog?'"""
    t = re.sub(r'^(a|an)\s+photo\s+of\s+', '', target_text.strip().rstrip('.'), flags=re.I)
    return f'Is this {t[:1].lower() + t[1:]}?'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', required=True, help='CSV with one row per (run, variant, record)')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    clip = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').to(dev).eval()
    clip_p = CLIPProcessor.from_pretrained('openai/clip-vit-large-patch14')
    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    dino_p = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
    seg = CLIPSegForImageSegmentation.from_pretrained('CIDAS/clipseg-rd64-refined').to(dev).eval()
    seg_p = CLIPSegProcessor.from_pretrained('CIDAS/clipseg-rd64-refined')
    vqa = BlipForQuestionAnswering.from_pretrained('Salesforce/blip-vqa-base').to(dev).eval()
    vqa_p = BlipProcessor.from_pretrained('Salesforce/blip-vqa-base')
    yes_no = [vqa_p.tokenizer(w, add_special_tokens=False).input_ids[0] for w in ('yes', 'no')]

    @torch.no_grad()
    def p_yes(im, q):
        """P(yes) against P(no) for the first answer token of BLIP-VQA."""
        inp = vqa_p(images=im, text=q, return_tensors='pt').to(dev)
        v = vqa.vision_model(pixel_values=inp.pixel_values)[0]
        qe = vqa.text_encoder(input_ids=inp.input_ids, attention_mask=inp.attention_mask,
                              encoder_hidden_states=v, return_dict=False)[0]
        bos = torch.full((1, 1), vqa.decoder_start_token_id, device=dev)
        lg = vqa.text_decoder(input_ids=bos, encoder_hidden_states=qe, return_dict=True).logits[0, -1]
        return float(torch.softmax(lg[yes_no].float(), 0)[0])

    @torch.no_grad()
    def clipseg_prob(im, word):
        """CLIPSeg probability map of `word`, resized to the image (H, W)."""
        out = seg(**seg_p(text=[word], images=[im], return_tensors='pt', padding=True).to(dev))
        lg = out.logits.reshape(-1, *out.logits.shape[-2:])[:1, None].float()
        lg = torch.nn.functional.interpolate(lg, size=(im.size[1], im.size[0]), mode='bilinear', align_corners=False)
        return lg[0, 0].sigmoid().cpu().numpy()

    def _feat(f):
        f = f if torch.is_tensor(f) else f.pooler_output
        return torch.nn.functional.normalize(f, dim=-1)[0]

    @torch.no_grad()
    def clip_img(im):
        return _feat(clip.get_image_features(**clip_p(images=im, return_tensors='pt').to(dev)))

    @torch.no_grad()
    def clip_txt(t):
        return _feat(clip.get_text_features(**clip_p(text=[t], return_tensors='pt', padding=True).to(dev)))

    @torch.no_grad()
    def dino_cls(im):
        out = dino(**dino_p(images=im, return_tensors='pt').to(dev))
        return torch.nn.functional.normalize(out.last_hidden_state[:, 0], dim=-1)[0]

    def bbox_crop(im, m):
        ys, xs = np.nonzero(m)
        return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)) if len(ys) else im

    runs = [r.rstrip('/') for r in args.runs]
    parent = osp.commonpath([osp.abspath(r) for r in runs]) if len(runs) > 1 else osp.dirname(osp.abspath(runs[0]))
    rows = []
    for run in runs:
        label = osp.relpath(osp.abspath(run), parent)
        path = osp.join(run, 'results.jsonl')
        if not osp.exists(path):
            print(f'[score] skip {run}: no results.jsonl')
            continue
        seen = set()
        for line in open(path):
            r = json.loads(line)
            key = (r['idx'], r['variant'])
            if key in seen:                                   # re-runs append: keep the first line per record
                continue
            seen.add(key)
            d = osp.join(run, f"{r['idx']:03d}_{osp.splitext(r['img_name'])[0]}")
            v = r['variant']
            src = Image.open(osp.join(d, 'source.png')).convert('RGB')
            ed = Image.open(osp.join(d, f'{v}_edited.png')).convert('RGB')
            m = np.array(Image.open(osp.join(d, f'{v}_mask_pred.png')).convert('L').resize(src.size)) > 127
            t = clip_txt(r['target_text'])
            ghost = ghost_src = vac_area = float('nan')
            m0_path, t_path = osp.join(d, 'mask_input.png'), osp.join(d, f'{v}_mask_obj.png')
            if osp.exists(m0_path) and osp.exists(t_path):
                m0 = np.array(Image.open(m0_path).convert('L').resize(src.size)) > 127
                mt = np.array(Image.open(t_path).convert('L').resize(src.size)) > 127
                vac = m0 & ~mt
                vac_area = float(vac.mean())
                if vac.any():
                    word = head_word(r.get('object_prompt') or r['target_text'])
                    ghost = float(clipseg_prob(ed, word)[vac].mean())
                    ghost_src = float(clipseg_prob(src, word)[vac].mean())
            clip_t = float(clip_img(ed) @ t)
            q = pose_question(r['target_text'])
            rows.append(dict(run=label, variant=v, idx=r['idx'], img=osp.splitext(r['img_name'])[0],
                             prompt=r['target_text'], clip_t=clip_t, gain=clip_t - float(clip_img(src) @ t),
                             pose=p_yes(ed, q), pose_src=p_yes(src, q),
                             dino_id=float(dino_cls(bbox_crop(src, m)) @ dino_cls(bbox_crop(ed, m))),
                             bg_out=r['change_out'], area0=r['mask_area_input'], area=r['mask_area_pred'],
                             ghost=ghost, ghost_src=ghost_src,
                             ghost_rel=ghost / ghost_src if ghost_src > 1e-6 else float('nan'),
                             vac_area=vac_area))
    if not rows:
        print('[score] nothing to score')
        return
    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    keys = ('gain', 'pose', 'pose_src', 'dino_id', 'bg_out', 'ghost', 'ghost_rel', 'vac_area', 'area0', 'area')
    for title, group in (('run / variant', lambda r: (r['run'], r['variant'])),
                         ('run / variant / image', lambda r: (r['run'], r['variant'], r['img']))):
        agg = defaultdict(list)
        for r in rows:
            agg[group(r)].append(r)
        print(f'\n{title:<52} {"n":>3} ' + ' '.join(f'{k:>8}' for k in keys))
        for g, rs in sorted(agg.items()):
            print(f'{" / ".join(map(str, g)):<52} {len(rs):>3} ' +
                  ' '.join(f'{np.nanmean([x[k] for x in rs]) if np.isfinite([x[k] for x in rs]).any() else float("nan"):8.3f}'
                           for k in keys))
    print(f'\n[score] {len(rows)} rows -> {args.out}')


if __name__ == '__main__':
    main()
