"""Dump Infinity cross-attention for source/target prompts so it can be inspected locally.

Keeps every scale, every transformer block and every prompt token (head-averaged),
unlike run_pie_mln_mask.py which keeps only the final-scale block average.

Modes
  fixed   every scale is fed the source image tokens; only the prompt differs
  regen   scales < --regen_start are source tokens, later scales are sampled
          from each prompt separately (no CFG, paired seeds)

Runs on CPU or GPU. On a shared CPU server it lowers its own priority, limits its
threads, volunteers as first OOM victim, and exits if memory runs low.

View with:  python tools/xattn_viewer/serve.py --dir <out_dir>
"""
import argparse
import gc
import json
import os
import os.path as osp
import sys
import threading
import time

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, 'tools'))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default='weights')
    p.add_argument('--data_root', default='data/IMBA/final_dataset_IMBA')
    p.add_argument('--source_prompt_file', default='data/IMBA/source_prompts.json')
    p.add_argument('--ids', default='', help='comma list of IMBA indices')
    p.add_argument('--pie_root', default='data/PIE_Bench')
    p.add_argument('--pie_ids', default='',
                   help="comma list of PIE-Bench ids, or 'one_per_type' (first case of each type)")
    p.add_argument('--image', default='', help='custom case: image path')
    p.add_argument('--mask', default='', help='custom case: optional edit mask')
    p.add_argument('--source_prompt', default='')
    p.add_argument('--target_prompt', default='')
    p.add_argument('--name', default='custom')
    p.add_argument('--modes', default='fixed,regen')
    p.add_argument('--regen_start', type=int, default=7, help='1-based first sampled scale')
    p.add_argument('--tau', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--pn', default='1M', choices=['0.06M', '0.25M', '1M'])
    p.add_argument('--out_dir', default='outputs/xattn')
    p.add_argument('--overwrite', type=int, default=0)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--max_rss_gb', type=float, default=24)
    p.add_argument('--min_free_gb', type=float, default=20)
    return p.parse_args()


def _kb(path, key):
    for line in open(path):
        if line.startswith(key):
            return int(line.split()[1])
    return 0


def protect_server(args):
    os.nice(19 - os.nice(0))
    try:
        open('/proc/self/oom_score_adj', 'w').write('1000')
    except OSError:
        pass
    peak = [0.0]

    def watch():
        while True:
            anon = _kb('/proc/self/status', 'RssAnon:') / 1048576
            free = _kb('/proc/meminfo', 'MemAvailable:') / 1048576
            peak[0] = max(peak[0], anon)
            if anon > args.max_rss_gb or free < args.min_free_gb:
                print(f'[guard] stopping: process {anon:.1f} GB, server available {free:.1f} GB',
                      flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()
    return peak


ARGS = parse_args()
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = str(ARGS.threads)
PEAK = protect_server(ARGS)

import numpy as np
import torch
from PIL import Image

torch.set_num_threads(ARGS.threads)
torch.set_num_interop_threads(1)
CUDA = torch.cuda.is_available()
if not CUDA:
    # run_infinity's loader hardcodes .cuda()
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self
_torch_load = torch.load
torch.load = lambda *a, **k: _torch_load(*a, **{'mmap': True, 'weights_only': True, **k})

from run_infinity import load_infinity, load_visual_tokenizer, transform
from run_imba_space_var import _load_imba_mask, _load_source_prompts, _resize_mask, _transform_mask
from infinity.models.mln_mask import (_add_bits, _block_forward, _chunks, _reset_kv_cache,
                                      _sample_bits, bits_to_tokens, ca_probs, encode_text, pack_kv)
from infinity.models.pie_mask_utils import select_prompt_word_positions, strip_edit_brackets
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates


def collect_cases(a):
    if a.image:
        assert a.source_prompt and a.target_prompt, '--image needs both prompts'
        mask = _load_imba_mask(a.mask) if a.mask else None
        return [dict(id=a.name, image=a.image, mask=mask, src=a.source_prompt, tgt=a.target_prompt)]
    if a.pie_ids:
        items = json.load(open(osp.join(a.pie_root, 'mapping_file.json')))
        if a.pie_ids == 'one_per_type':
            first = {}
            for k, r in items.items():
                first.setdefault(int(r['editing_type_id']), k)
            ids = [first[t] for t in sorted(first)]
        else:
            ids = [x.strip() for x in a.pie_ids.split(',') if x.strip()]
        return [dict(id=f"type{items[k]['editing_type_id']}_{k}",
                     group=items[k]['image_path'].split('/')[0],
                     image=osp.join(a.pie_root, 'annotation_images', items[k]['image_path']),
                     mask=_load_imba_mask(osp.join(a.pie_root, 'masks', f'{k}.png')),
                     src=strip_edit_brackets(items[k]['original_prompt']),
                     tgt=strip_edit_brackets(items[k]['editing_prompt'])) for k in ids]
    records = json.load(open(osp.join(a.data_root, 'data.json')))
    prompts = _load_source_prompts(a.source_prompt_file)
    out = []
    for i in [int(x) for x in a.ids.split(',') if x.strip()]:
        r = records[i]
        stem = osp.splitext(r['img_name'])[0]
        mask = _load_imba_mask(osp.join(a.data_root, 'masks', f"{r.get('alter_mask') or stem}.png"))
        if r.get('object') == 'background':
            mask = ~mask
        out.append(dict(id=f'{i:03d}_{stem}', image=osp.join(a.data_root, 'images', r['img_name']),
                        mask=mask, src=prompts[i], tgt=r['target_text']))
    return out


def encode_prompts(texts, t5_path, device):
    """Encode all prompts, then release T5 before Infinity is loaded."""
    from transformers import AutoTokenizer, T5EncoderModel
    tok = AutoTokenizer.from_pretrained(t5_path, legacy=True)
    enc = T5EncoderModel.from_pretrained(
        t5_path, torch_dtype=torch.float16 if CUDA else torch.float32, low_cpu_mem_usage=True)
    enc = enc.to(device).eval()
    out = {}
    for t in dict.fromkeys(texts):
        ids = tok(t, truncation=True, max_length=512, return_tensors='pt').input_ids.to(device)
        feat = enc(input_ids=ids).last_hidden_state[0].float()
        il = ids[0].tolist()
        pieces = tok.convert_ids_to_tokens(il)
        content = select_prompt_word_positions(pieces, il, tok.all_special_ids)
        out[t] = dict(feat=feat, ids=il, tokens=pieces, content=content)
    del enc
    gc.collect()
    return out


@torch.no_grad()
def capture(model, vae, sched, src_bits, feat, regen_start, tau, seed):
    """One prompt. Returns float32 [blocks, sum(h*w), n_tokens] of head-mean CA probabilities."""
    device = feat.device
    cond, kvp = encode_text(model, feat)
    cond, kvp = cond.float(), kvp.float()
    gss = model.shared_ada_lin(cond).float()
    packed = pack_kv([kvp])
    n, up = len(sched), vae.quantizer.z_interplote_up
    chunks = _chunks(model)
    depth = sum(len(c) for c in chunks)
    total = sum(h * w for _, h, w in sched)
    out = np.zeros((depth, total, kvp.shape[0]), np.float32)
    summed, off = None, 0
    _reset_kv_cache(model, True)
    try:
        x = cond.unsqueeze(1) + model.pos_start
        for si, (_, h, w) in enumerate(sched):
            li = 0
            for ci, chunk in enumerate(chunks):
                if ci == 0 or not model.add_lvl_embeding_only_first_block:
                    x = model.add_lvl_embeding(x, si, sched, need_to_pad=0)
                for blk in chunk:
                    def ca_fn(b, xn, _li=li):
                        out[_li, off:off + h * w] = ca_probs(b, xn, kvp).mean(0).cpu().numpy()
                        return b.ca(xn, packed).float()
                    x = _block_forward(blk, x, gss, sched, model.rope2d_freqs_grid, si, ca_fn)
                    li += 1
            off += h * w
            if si == n - 1:
                break
            if si + 1 >= regen_start:
                logits = model.get_logits(x, cond).float()
                bits = _sample_bits(logits, h, w, logits.shape[-1] // 2, tau, 900, 0.97,
                                    seed + si).unsqueeze(1)
            else:
                bits = src_bits[si].to(device).reshape(1, 1, h, w, -1)
            summed = _add_bits(vae, bits, si, n, sched, up, summed)
            x = bits_to_tokens(model, summed, sched[si + 1], up).float()
    finally:
        _reset_kv_cache(model, False)
    return out


def main():
    a = ARGS
    device = 'cuda' if CUDA else 'cpu'
    cases = collect_cases(a)
    assert cases, 'pass --ids, --pie_ids or --image'
    modes = [m.strip() for m in a.modes.split(',') if m.strip()]
    assert set(modes) <= {'fixed', 'regen'}, modes
    t0 = time.time()
    log = lambda s: print(f'[{time.time() - t0:6.0f}s peak {PEAK[0]:4.1f}GB] {s}', flush=True)

    text = encode_prompts([c[k] for c in cases for k in ('src', 'tgt')],
                          osp.join(a.weights, 'flan-t5-xl'), device)
    log('prompts encoded')
    vae = load_visual_tokenizer(argparse.Namespace(
        vae_type=32, apply_spatial_patchify=0,
        vae_path=osp.join(a.weights, 'infinity_vae_d32reg.pth')))
    model = load_infinity(
        rope2d_each_sa_layer=1, rope2d_normalized_by_hw=2, use_scale_schedule_embedding=0,
        pn=a.pn, use_bit_label=1, add_lvl_embeding_only_first_block=1,
        model_path=osp.join(a.weights, 'infinity_2b_reg.pth'), vae=vae, device=device,
        model_kwargs=dict(depth=32, embed_dim=2048, num_heads=16, drop_path_rate=0.1,
                          mlp_ratio=4, block_chunks=8),
        text_channels=2048, bf16=CUDA)
    gc.collect()
    log('Infinity-2B loaded')

    for c in cases:
        im = Image.open(c['image']).convert('RGB')
        W, H = im.size
        ar = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - H / W))]
        res = dynamic_resolution_h_w[ar][a.pn]
        th, tw = res['pixel']
        c['size'], c['sched'] = [th, tw], [(1, h, w) for _, h, w in res['scales']]
        inp = transform(im, th, tw)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=CUDA):
            c['bits'] = vae.encode(inp.unsqueeze(0).to(device), scale_schedule=c['sched'])[3]
        d = c['dir'] = osp.join(a.out_dir, c['id'] + '__' + '-'.join(
            c['tgt'].lower().strip('. ').split())[:60].replace('/', '_'))
        os.makedirs(d, exist_ok=True)
        rgb = ((inp + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
        Image.fromarray(rgb).save(osp.join(d, 'source.jpg'), quality=92)
        if c['mask'] is not None:
            m = _transform_mask(_resize_mask(c['mask'], H, W), th, tw)
            Image.fromarray(m.astype(np.uint8) * 255).save(osp.join(d, 'mask.png'))
    log('images encoded')

    # One mode for all cases before the next; finished files are kept, so a rerun resumes.
    for mode in modes:
        for c in cases:
            sched, d = c['sched'], c['dir']
            for side in ('src', 'tgt'):
                f = osp.join(d, f'{mode}_{side}.bin')
                n_tok = len(text[c[side]]['tokens'])
                if osp.exists(f) and not a.overwrite and \
                        osp.getsize(f) == 2 * 32 * n_tok * sum(h * w for _, h, w in sched):
                    continue
                rs = a.regen_start if mode == 'regen' else len(sched) + 1
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=CUDA):
                    p = capture(model, vae, sched, c['bits'], text[c[side]]['feat'], rs, a.tau, a.seed)
                assert np.isfinite(p).all() and abs(float(p.sum(-1).mean()) - 1) < 1e-2
                np.round(p * 65535).clip(0, 65535).astype('<u2').tofile(f + '.tmp')
                os.replace(f + '.tmp', f)
                log(f"{c['id']} {mode}/{side} done")
            have = [x for x in ('fixed', 'regen')
                    if all(osp.exists(osp.join(d, f'{x}_{s}.bin')) for s in ('src', 'tgt'))]
            meta = dict(id=c['id'], group=c.get('group', ''), has_mask=c['mask'] is not None,
                        blocks=32, modes=have, regen_start=a.regen_start, size=c['size'],
                        scales=[[h, w] for _, h, w in sched],
                        **{s: dict(prompt=c[s], **{k: text[c[s]][k] for k in ('tokens', 'content')})
                           for s in ('src', 'tgt')})
            json.dump(meta, open(osp.join(d, 'meta.json'), 'w'), indent=1)
    log('all cases done')


if __name__ == '__main__':
    main()
