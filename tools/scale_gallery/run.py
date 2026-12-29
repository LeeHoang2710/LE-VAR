"""Decode IMBA sources and given target images after each VAE scale; the page fills as cases finish.

  python tools/scale_gallery/run.py --targets ../LE-VAR-camp-mask/images \
      --out /mnt/data/hoang/xattn/pie/imba --vae /mnt/data/hoang/weights/infinity/infinity_vae_d32reg.pth

Targets are named by IMBA index (000.png). Needs only the VAE and runs on CPU. Finished tiles are
kept, so a rerun resumes. Each source photo is decoded once and shared by its cases.
"""
import argparse
import json
import os
import os.path as osp
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = osp.dirname(osp.abspath(__file__))
ROOT = osp.dirname(osp.dirname(HERE))
sys.path[:0] = [ROOT, osp.join(ROOT, 'tools')]

p = argparse.ArgumentParser()
p.add_argument('--targets', required=True)
p.add_argument('--out', required=True)
p.add_argument('--vae', default='weights/infinity_vae_d32reg.pth')
p.add_argument('--data_root', default='data/IMBA/final_dataset_IMBA')
p.add_argument('--source_prompt_file', default='data/IMBA/source_prompts.json')
p.add_argument('--ids', default='', help='comma list; default all')
p.add_argument('--scales', type=int, default=13, help='decode only the first N scales; '
               'a later run with a larger N adds the rest')
p.add_argument('--jobs', type=int, default=8)
p.add_argument('--threads', type=int, default=10)
p.add_argument('--tile', type=int, default=512)
p.add_argument('--min_free_gb', type=float, default=20)
A = p.parse_args()
os.nice(max(0, 19 - os.nice(0)))
os.environ['OMP_NUM_THREADS'] = str(A.threads)


def watch_memory():
    try:
        open('/proc/self/oom_score_adj', 'w').write('1000')
    except OSError:
        pass
    while True:
        free = [int(x.split()[1]) for x in open('/proc/meminfo') if x.startswith('MemAvailable')][0]
        if free / 1048576 < A.min_free_gb:
            print(f'[guard] only {free / 1048576:.0f} GB left on the server, stopping', flush=True)
            os._exit(3)
        time.sleep(0.5)


threading.Thread(target=watch_memory, daemon=True).start()

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

torch.set_num_threads(A.threads)
CUDA = torch.cuda.is_available()
if not CUDA:
    torch.nn.Module.cuda = lambda self, *a, **k: self
    torch.Tensor.cuda = lambda self, *a, **k: self
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates
from run_infinity import load_visual_tokenizer, transform

DEV = 'cuda' if CUDA else 'cpu'
vae = load_visual_tokenizer(argparse.Namespace(
    vae_type=32, apply_spatial_patchify=0, vae_path=A.vae)).eval()


def save_json(obj, path):
    json.dump(obj, open(path + '.tmp', 'w'), indent=1)
    os.replace(path + '.tmp', path)


def layout(im):
    ar = h_div_w_templates[np.argmin(np.abs(h_div_w_templates - im.height / im.width))]
    res = dynamic_resolution_h_w[ar]['1M']
    return res['pixel'], [(1, h, w) for _, h, w in res['scales']]


@torch.inference_mode()
def encode(path, size, sched):
    x = transform(Image.open(path).convert('RGB'), *size)
    bits = vae.encode(x[None].to(DEV), scale_schedule=sched)[3]
    total, latents = 0, []
    for b in bits:
        code = vae.quantizer.lfq.indices_to_codes(b, label_type='bit_label')
        total = total + F.interpolate(code, size=sched[-1], mode=vae.quantizer.z_interplote_up)
        latents.append(total.squeeze(-3))
    return x, bits, latents


@torch.inference_mode()
def decode(z, path):
    if osp.exists(path):
        return
    x = vae.decode(z)[0].float().add(1).mul(127.5).clamp(0, 255).byte()
    im = Image.fromarray(x.permute(1, 2, 0).cpu().numpy())
    im.thumbnail((A.tile, A.tile), Image.LANCZOS)
    im.save(path + '.tmp', 'JPEG', quality=90)
    os.replace(path + '.tmp', path)


def main():
    records = json.load(open(osp.join(A.data_root, 'data.json')))
    prompts = json.load(open(A.source_prompt_file))
    want = [int(x) for x in A.ids.split(',') if x.strip()] or range(len(records))
    for d in ('scales/source', 'scales/target', 'scales/mask'):
        os.makedirs(osp.join(A.out, d), exist_ok=True)
    if osp.exists(osp.join(A.out, 'index.html')) and not osp.exists(osp.join(A.out, 'dataset.html')):
        shutil.copy(osp.join(A.out, 'index.html'), osp.join(A.out, 'dataset.html'))
    shutil.copy(osp.join(HERE, 'index.html'), osp.join(A.out, 'index.html'))
    todo, missing = [], []
    for i in want:
        (todo if osp.exists(osp.join(A.targets, f'{i:03d}.png')) else missing).append(i)
    state = osp.join(A.out, 'progress.json')
    done = {c['id']: c for c in json.load(open(state))['cases']} if osp.exists(state) else {}

    def publish(running):
        save_json(dict(total=len(todo), missing=missing, running=running, updated=time.strftime('%H:%M'),
                       cases=[done[i] for i in sorted(done)]), state)

    publish(True)
    pool = ThreadPoolExecutor(1 if CUDA else A.jobs,
                              initializer=lambda: torch.set_num_threads(A.threads))
    ahead, sources, queue = threading.Semaphore(2), {}, []
    ready = threading.Condition()

    def prepare():
        """Encode ahead of the decoders so they never wait."""
        torch.set_num_threads(A.threads)
        for i in todo:
            if i in done and done[i].get('shown', 13) >= A.scales:
                continue
            ahead.acquire()
            try:
                r = records[i]
                src_path = osp.join(A.data_root, 'images', r['img_name'])
                key = r['img_name'].replace('.', '_')
                if key not in sources:
                    size, sched = layout(Image.open(src_path))
                    x, bits, lat = encode(src_path, size, sched)
                    jobs = [pool.submit(decode, z, osp.join(A.out, f'scales/source/{key}_{k + 1:02d}.jpg'))
                            for k, z in enumerate(lat[:A.scales])]
                    sources[key] = (size, sched, x, bits, jobs)
                size, sched, xs, bs, src_jobs = sources[key]
                xt, bt, lat = encode(osp.join(A.targets, f'{i:03d}.png'), size, sched)
                jobs = [pool.submit(decode, z, osp.join(A.out, f'scales/target/{i:03d}_{k + 1:02d}.jpg'))
                        for k, z in enumerate(lat[:A.scales])]
                stem = r.get('alter_mask') or osp.splitext(r['img_name'])[0]
                m = Image.open(osp.join(A.data_root, 'masks', f'{stem}.png')).convert('L')
                m = m.resize(Image.open(src_path).size, Image.NEAREST).convert('RGB')
                g = (transform(m, *size)[:1] > 0).float()
                if r['object'] == 'background':
                    g = 1 - g
                Image.fromarray((g[0].numpy() * 255).astype('uint8')).resize((256, 256)).save(
                    osp.join(A.out, f'scales/mask/{i:03d}.png'))
                rows = []
                for a, b, (_, h, w) in zip(bs, bt, sched):
                    d = (a != b).float().mean(-1).reshape(h, w).cpu()
                    c = F.adaptive_avg_pool2d(g[None], (h, w))[0, 0]
                    rows.append([round(float((d * v).sum() / v.sum().clamp_min(1e-6)), 3)
                                 for v in (c, 1 - c)])
                out = (1 - g).expand(3, -1, -1).bool()
                shift = float((xs - xt).abs()[out].mean() * 127.5) if out.any() else 0.0
                case = dict(id=i, source=key, source_prompt=prompts[i]['source_prompt'],
                            target_prompt=r['target_text'], object=r['object'],
                            retain=bool(r['retain_object']), changed=rows,
                            background_shift=round(shift, 1), shown=min(A.scales, len(sched)), scales=[h for _, h, _ in sched])
                item = (i, case, src_jobs + jobs, None)
            except Exception as e:
                item = (i, None, [], repr(e))
            with ready:
                queue.append(item)
                ready.notify()
        with ready:
            queue.append(None)
            ready.notify()

    threading.Thread(target=prepare, daemon=True).start()
    t0, failed = time.time(), []
    while True:
        with ready:
            while not queue:
                ready.wait()
            item = queue.pop(0)
        if item is None:
            break
        i, case, jobs, err = item
        try:
            if err:
                raise RuntimeError(err)
            for j in jobs:
                j.result()
            done[i] = case
            ok = sum(c.get('shown', 13) >= A.scales for c in done.values())
            print(f'[{time.time() - t0:6.0f}s] case {i:03d} shown, {ok}/{len(todo)}', flush=True)
        except Exception as e:
            failed.append(i)
            print(f'case {i:03d} FAILED: {e}', flush=True)
        ahead.release()
        publish(True)
    publish(False)
    print(f'finished: {len(done)} shown, failed {failed}, no target image {missing}', flush=True)


main()
