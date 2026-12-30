#!/usr/bin/env python3
"""Run the scale-role editor on a GPU of another machine, without putting files there.

Code, weights and images go through one SSH connection into the memory of one Python process; results
come back the same way. The prompts (T5) are computed on this machine. The remote Python needs only torch,
torchvision, einops, scipy, PIL, tqdm, safetensors, and transformers for SAM 2 (or --sam_on here, slow).

  python3 tools/run_scale_role_remote.py --ssh "-p PORT user@host" --python /path/to/python \
      --weights DIR --sam DIR --out_dir DIR --jobs '[{"id": 1, "set": {"inner_scales": 2}, "lift": 0.1}]'

One job: id, and optionally prompts (true: use --prompts), seeds, colour, set (pass settings), name; with
--method staged also size, lift, small_change.
"""
import io
import json
import os
import os.path as osp
import pickle
import struct
import sys
import time

# ---------------------------------------------------------------- shared by both ends


def send(f, obj):
    b = pickle.dumps(obj, protocol=4)
    f.write(struct.pack('<Q', len(b)))
    f.write(b)
    f.flush()


def recv(f):
    head = f.read(8)
    if len(head) < 8:
        raise EOFError('connection closed')
    n = struct.unpack('<Q', head)[0]
    b = f.read(n)
    if len(b) < n:
        raise EOFError('connection closed')
    return pickle.loads(b)


# ---------------------------------------------------------------- remote side


def protect(gpu_gb, min_free_gb, max_rss_gb):
    """No file is opened for writing; stop when the connection is gone or memory runs low."""
    import tempfile
    import threading
    tempfile.tempdir = '/nonexistent'                            # otherwise tested by writing a file
    parent = os.getppid()

    def hook(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path, mode, flags = os.fsdecode(args[0]), args[1], args[2] or 0
            writes = (mode and set(mode) & set('wax+')) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
            if writes and not path.startswith(('/dev/null', '/dev/nvidia', '/proc/self/')):
                raise PermissionError(f'remote run may not write files: {path}')
        elif event in ('os.mkdir', 'os.rename', 'shutil.copyfile', 'tempfile.mkstemp', 'tempfile.mkdtemp'):
            raise PermissionError(f'remote run may not write files: {event} {args[:1]}')

    sys.addaudithook(hook)

    def kb(path, key):
        for line in open(path):
            if line.startswith(key):
                return int(line.split()[1]) / 1048576
        return 0

    def watch():
        while True:
            rss, free = kb('/proc/self/status', 'RssAnon:'), kb('/proc/meminfo', 'MemAvailable:')
            if os.getppid() != parent or rss > max_rss_gb or free < min_free_gb:
                print(f'[remote] stop: rss {rss:.1f} GB, free {free:.1f} GB', file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()


def remote_cutout(config, state, images):
    """SAM 2 from memory; needs transformers in the remote Python."""
    import torch
    from transformers import Sam2Config, Sam2Model, Sam2Processor
    from transformers.models.sam2.image_processing_sam2_fast import Sam2ImageProcessorFast
    from infinity.models.object_cutout import Cutout
    model = Sam2Model(Sam2Config.from_dict(config))
    missing = model.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()}, strict=False)
    if missing.missing_keys:
        raise SystemExit(f'[remote] SAM 2 weights do not match: {missing.missing_keys[:5]}')
    cut = Cutout.__new__(Cutout)
    cut.model = model.cuda().eval()
    cut.processor = Sam2Processor(Sam2ImageProcessorFast(**images), target_size=1024, point_pad_value=-10)
    return cut


def remote_main(fin, fout):
    import types
    hello = recv(fin)
    protect(hello['gpu_gb'], hello['min_free_gb'], hello['max_rss_gb'])
    log = lambda *a: print('[remote]', *a, file=sys.stderr, flush=True)
    import numpy as np
    import torch
    sys.modules.setdefault('imageio', types.ModuleType('imageio'))   # imported by the VAE, never used
    torch.set_num_threads(hello['threads'])
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    if free < hello['gpu_gb'] + 1:
        raise SystemExit(f'[remote] only {free:.1f} GB of GPU memory is free')
    torch.cuda.set_per_process_memory_fraction(
        hello['gpu_gb'] * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    from infinity.models.bsq_vae.vae import vae_model
    from infinity.models.infinity import Infinity
    import infinity.models.scale_role_editor as SRE
    from infinity.models.scale_role_editor import ScaleRoleConfig
    from infinity.models.scale_role_pipeline import edit_image
    from run_imba_scale_role import run_twin
    t = time.time()

    def tensors():
        while True:
            head = recv(fin)
            if head is None:
                return
            name, dtype, shape, n = head
            buf = bytearray(n)
            view, got = memoryview(buf), 0
            while got < n:
                k = fin.readinto(view[got:])
                if not k:
                    raise EOFError('connection closed')
                got += k
            x = torch.frombuffer(buf, dtype=getattr(torch, dtype)) if n else torch.empty(0)
            yield name, x.reshape(shape).cuda()

    noop = lambda x, *a, **k: x                                  # every weight is overwritten below
    for f in ('normal_', 'trunc_normal_', 'uniform_', 'xavier_uniform_', 'xavier_normal_', 'kaiming_uniform_',
              'kaiming_normal_'):
        setattr(torch.nn.init, f, noop)
    vae = vae_model(dict(vae=dict(tensors())), 'dynamic', 32, 2 ** 32, patch_size=16,
                    encoder_ch_mult=[1, 2, 4, 4, 4], decoder_ch_mult=[1, 2, 4, 4, 4], test_mode=True).cuda()
    with torch.no_grad(), torch.device('cuda'), torch.autocast('cuda', dtype=torch.bfloat16):
        model = Infinity(vae_local=vae, **hello['model'])
    for b in model.unregistered_blocks:
        b.bfloat16()
    model = model.cuda().eval().requires_grad_(False)
    own, seen = model.state_dict(), set()
    for name, x in tensors():
        own[name].copy_(x)
        seen.add(name)
    if seen != set(own):
        raise SystemExit(f'[remote] weights do not match: {sorted(seen ^ set(own))[:5]}')
    model.rng = torch.Generator(device='cuda')
    torch.cuda.empty_cache()
    log(f'model ready in {time.time() - t:.0f}s, GPU {torch.cuda.memory_allocated() / 2 ** 30:.1f} GB')

    # Same random numbers as a CPU run, so that both can be compared.
    sample = SRE._sample_bits
    SRE._sample_bits = lambda z, *a, **k: sample(z.float().cpu(), *a, **k).to(z.device)

    def cutout(image, outline, attention):                       # SAM 2 runs on the other end
        send(fout, ('cutout', np.asarray(image), np.asarray(outline), np.asarray(attention)))
        m = recv(fin)
        return None if m is None else torch.from_numpy(m)

    if hello['sam']:                                             # or on this GPU
        cutout = remote_cutout(**hello['sam'])

    send(fout, ('ready',))
    while True:
        job = recv(fin)
        if job is None:
            break
        try:
            t = time.time()
            torch.cuda.reset_peak_memory_stats()
            cfg = ScaleRoleConfig(**job['config'])
            text = lambda z: (torch.from_numpy(z).cuda(), [z.shape[0]], None, z.shape[0])
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                if job['method'] == 'twin':
                    o = run_twin(model, vae, job['sched'], torch.from_numpy(job['image']).cuda(),
                                 (text(job['src']), job['swords']), (text(job['tgt']), job['words']),
                                 torch.from_numpy(job['mask']).cuda(), job['kind'], cutout, job['seeds'],
                                 job['colour'], job['changes'], job['drafts_only'])
                else:
                    o = edit_image(model, vae, job['sched'], torch.from_numpy(job['image']).cuda(), text(job['src']),
                                   text(job['tgt']), torch.from_numpy(job['mask']).cuda(), kind=job['kind'],
                                   object_words=job['words'], cutout=cutout, seeds=job['seeds'], config=cfg,
                                   colour=job['colour'], size=job['size'], lift=job['lift'],
                                   drafts_only=job['drafts_only'])
            torch.cuda.synchronize()
            send(fout, ('done', dict(
                edited=o['edited'], recon=o['recon'], area=o['area'], note=o['note'],
                drafts=[(d['seed'], d.get('placed', d['draft']), d['note']) for d in o['drafts']],
                seconds=time.time() - t, gpu_gb=torch.cuda.max_memory_reserved() / 2 ** 30)))
        except Exception:
            import traceback
            send(fout, ('failed', traceback.format_exc()))
        torch.cuda.empty_cache()


BOOT = r'''
import sys, os, struct, pickle, linecache, importlib.abc, importlib.util
fin, fout = sys.stdin.buffer, os.fdopen(os.dup(1), 'wb')
os.dup2(2, 1)
n = struct.unpack('<Q', fin.read(8))[0]
FILES = pickle.loads(fin.read(n))
for f in list(FILES):                                            # folders without __init__.py
    d = os.path.dirname(f)
    while d:
        FILES.setdefault(d + '/__init__.py', b'')
        d = os.path.dirname(d)
class Memory(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    def find_spec(self, name, path=None, target=None):
        base = name.replace('.', '/')
        for f, pkg in ((base + '/__init__.py', True), (base + '.py', False)):
            if f in FILES:
                s = importlib.util.spec_from_loader(name, self, origin='memory:' + f, is_package=pkg)
                s.has_location = True                              # sets __file__
                if pkg: s.submodule_search_locations = ['memory:' + base]
                return s
    def is_package(self, name): return name.replace('.', '/') + '/__init__.py' in FILES
    def get_source(self, name):
        base = name.replace('.', '/')
        return FILES.get(base + '/__init__.py', FILES.get(base + '.py')).decode()
    def get_code(self, name):                                    # real names: torch.jit reads the source
        src, base = self.get_source(name), name.replace('.', '/')
        path = 'memory:' + base + ('/__init__.py' if self.is_package(name) else '.py')
        linecache.cache[path] = (len(src), None, src.splitlines(True), path)
        return compile(src, path, 'exec', dont_inherit=True)
    def get_data(self, path): return FILES[path.split('memory:')[-1]]
sys.meta_path.insert(0, Memory())
import scale_role_remote
scale_role_remote.remote_main(fin, fout)
'''


# ---------------------------------------------------------------- this machine


def bundle(root, extra):
    files = {'scale_role_remote.py': open(__file__, 'rb').read(), 'run_imba_scale_role.py': open(
        osp.join(root, 'tools', 'run_imba_scale_role.py'), 'rb').read()}
    for base, top in [(root, 'infinity')] + extra:
        for d, _, names in os.walk(osp.join(base, top)):
            for n in names:
                if n.endswith(('.py', '.txt', '.json')) and '__pycache__' not in d:
                    p = osp.join(d, n)
                    files[osp.relpath(p, base)] = open(p, 'rb').read()
    return files


def main():
    import argparse
    import importlib.util
    import shlex
    import subprocess
    p = argparse.ArgumentParser()
    p.add_argument('--ssh', required=True, help='ssh arguments, e.g. "-p 22 user@host"')
    p.add_argument('--python', required=True, help='remote Python with a CUDA build of torch')
    p.add_argument('--weights', required=True)
    p.add_argument('--sam', required=True)
    p.add_argument('--jobs', required=True, help='JSON list, or a file with it')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--data_root', default='data/IMBA/final_dataset_IMBA')
    p.add_argument('--source_prompt_file', default='data/IMBA/source_prompts.json')
    p.add_argument('--prompts', default='tools/twin_edit_prompts.json')
    p.add_argument('--text_cache', default='', help='encoded prompts (torch file)')
    p.add_argument('--method', default='twin', choices=['twin', 'staged'])
    p.add_argument('--sam_on', default='gpu', choices=['gpu', 'here'], help='where SAM 2 runs (gpu: the remote '
                   'Python also needs transformers 5)')
    p.add_argument('--drafts_only', type=int, default=0)
    p.add_argument('--threads', type=int, default=16, help='CPU threads on this machine')
    p.add_argument('--remote_threads', type=int, default=4)
    p.add_argument('--gpu_gb', type=float, default=22, help='limit for the remote process')
    p.add_argument('--min_free_gb', type=float, default=20, help='remote RAM that must stay available')
    a = p.parse_args()
    root = osp.dirname(osp.dirname(osp.abspath(__file__)))
    sys.path[:0] = [root, osp.join(root, 'tools')]
    import run_imba_scale_role as R
    a.cpu_threads, a.max_rss_gb = a.threads, 24
    keep, a.min_free_gb = a.min_free_gb, 18
    D = R.load(a)
    import dataclasses
    import numpy as np
    import torch
    from PIL import Image
    from infinity.models.object_cutout import Cutout
    from infinity.models.scale_role_editor import ScaleRoleConfig
    from infinity.models.scale_role_pipeline import edit_kind, recipe

    jobs = json.loads(open(a.jobs).read() if osp.exists(a.jobs) else a.jobs)
    records, detailed = json.load(open(osp.join(a.data_root, 'data.json'))), json.load(open(a.prompts))
    D.ARGS.ids = ','.join(str(j['id']) for j in jobs)
    cases = D.collect_cases(D.ARGS)
    for j, c in zip(jobs, cases):
        c['short'] = c['src'], c['tgt']
        if j.get('prompts') and str(j['id']) in detailed:
            c['src'], c['tgt'] = detailed[str(j['id'])]
    text = torch.load(a.text_cache, weights_only=False, mmap=False) if a.text_cache else {}
    todo = [c[k] for c in cases for k in ('src', 'tgt') if c[k] not in text]
    if todo:
        text.update(D.encode_prompts(todo, osp.join(a.weights, 'flan-t5-xl'), 'cpu'))
    cut, sam = Cutout(a.sam), None
    if a.sam_on == 'gpu':
        pre = json.load(open(osp.join(a.sam, 'preprocessor_config.json')))
        sam = dict(config=cut.model.config.to_dict(), state={k: v.numpy() for k, v in cut.model.state_dict().items()},
                   images={k: v for k, v in pre.items() if v is not None and k not in (
                       'processor_class', 'image_processor_type')})
    # Everything is prepared before the connection opens: mistakes show up before the long transfer.
    requests = []
    for j, c in zip(jobs, cases):
        row = records[j['id']]
        pil = Image.open(c['image']).convert('RGB')
        w, h = pil.size
        ratio = D.h_div_w_templates[np.argmin(np.abs(D.h_div_w_templates - h / w))]
        res = D.dynamic_resolution_h_w[ratio]['1M']
        th, tw = res['pixel']
        image = D.transform(pil, th, tw)
        mask = D._transform_mask(D._resize_mask(c['mask'], h, w), th, tw)
        kind = edit_kind(*c['short'], row.get('object_prompt'), bool(row.get('retain_object')),
                         row.get('object') == 'background')
        fix = {k: tuple(v) if isinstance(v, list) else v for k, v in j.get('set', {}).items()}
        cfg = dataclasses.replace(recipe(kind, bool(j.get('small_change'))), **fix)
        enc, senc = text[c['tgt']], text[c['src']]
        requests.append(dict(
            method=a.method, changes=fix, swords=R.object_positions(
                senc['tokens'], senc['content'], row.get('object_prompt')),
            image=image.numpy(), mask=mask.astype('f4'), sched=[(1, x, y) for _, x, y in res['scales']],
            src=text[c['src']]['feat'].detach().numpy(), tgt=enc['feat'].detach().numpy(), kind=kind,
            words=R.object_positions(enc['tokens'], enc['content'], row.get('object_prompt')),
            config=dataclasses.asdict(cfg), seeds=j.get('seeds', [0, 1, 2] if a.method == 'twin' else [0]), size=j.get('size', 1.0),
            lift=j.get('lift', 0.0), colour=j.get('colour', 0.8), drafts_only=bool(a.drafts_only)))

    t0 = time.time()
    say = lambda *x: print(f'[{time.time() - t0:5.0f}s]', *x, flush=True)
    env = ('PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1 TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 '
           f'TORCHINDUCTOR_CACHE_DIR=/ MPLCONFIGDIR=/dev/null OMP_NUM_THREADS={a.remote_threads} MKL_NUM_THREADS={a.remote_threads}')
    cmd = f'cd / && exec env {env} nice -n 10 {shlex.quote(a.python)} -B -c {shlex.quote(BOOT)}'
    ssh = subprocess.Popen(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'Compression=no', '-o',
                            'ServerAliveInterval=15'] + shlex.split(a.ssh) + [cmd],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1 << 20)
    out, back = ssh.stdin, ssh.stdout
    extra = []
    for name in ('timm', 'pytz'):
        extra.append((osp.dirname(osp.dirname(importlib.util.find_spec(name).origin)), name))
    try:
        send(out, bundle(root, extra))
        send(out, dict(sam=sam, gpu_gb=a.gpu_gb, min_free_gb=keep, max_rss_gb=16, threads=a.remote_threads, model=dict(
            text_channels=2048, text_maxlen=512, shared_aln=True, raw_scale_schedule=None,
            checkpointing='full-block', customized_flash_attn=False, fused_norm=True, pad_to_multiplier=128,
            use_flex_attn=False, add_lvl_embeding_only_first_block=1, use_bit_label=1, rope2d_each_sa_layer=1,
            rope2d_normalized_by_hw=2, pn='1M', apply_spatial_patchify=0, inference_mode=True,
            train_h_div_w_list=[1.0], depth=32, embed_dim=2048, num_heads=16, drop_path_rate=0.1, mlp_ratio=4,
            block_chunks=8)))

        def stream(state, half=lambda name: False):
            total = 0
            for name, x in state.items():
                x = x.bfloat16() if half(name) else x
                x = x.contiguous().reshape(-1)
                raw = x.view(torch.uint8).numpy() if x.numel() else np.zeros(0, np.uint8)
                send(out, (name, str(x.dtype).split('.')[1], tuple(state[name].shape), raw.nbytes))
                out.write(raw)
                total += raw.nbytes
            send(out, None)
            return total / 1e9

        vae = torch.load(osp.join(a.weights, 'infinity_vae_d32reg.pth'), map_location='cpu')['vae']
        gb = stream(vae)
        gb += stream(torch.load(osp.join(a.weights, 'infinity_2b_reg.pth'), map_location='cpu'),
                     lambda n: n.startswith(('blocks.', 'block_chunks.')))
        say(f'sent {gb:.1f} GB of weights')
        assert recv(back)[0] == 'ready'
        say('remote model ready')
        failed = 0
        for j, c, q in zip(jobs, cases, requests):
            image, mask, kind, cfg = q['image'], q['mask'], q['kind'], q['config']
            send(out, q)
            wait = 0.0
            while True:
                m = recv(back)
                if m[0] != 'cutout':
                    break
                s = time.time()
                r = cut(m[1], torch.from_numpy(m[2]), torch.from_numpy(m[3]))
                send(out, None if r is None else r.numpy())
                wait += time.time() - s
            if m[0] == 'failed':
                failed += 1
                say(c['id'], 'FAILED\n' + m[1])
                continue
            o, d = m[1], osp.join(a.out_dir, j.get('name', c['id']))
            os.makedirs(d, exist_ok=True)
            for s, im, _ in o['drafts']:
                Image.fromarray(im).save(osp.join(d, f'draft_{s}.png'))
            Image.fromarray(((image + 1) * 127.5).clip(0, 255).astype('u1').transpose(1, 2, 0)).save(
                osp.join(d, 'source.png'))
            Image.fromarray(mask.astype('u1') * 255).save(osp.join(d, 'mask.png'))
            Image.fromarray(o['area']).save(osp.join(d, 'area.png'))
            json.dump(dict(job=j, kind=kind, source_prompt=c['src'], target_prompt=c['tgt'], note=o['note'],
                           drafts=[dict(n, seed=s) for s, _, n in o['drafts']], config=cfg,
                           seconds=round(o['seconds'], 1), cutout_seconds=round(wait, 1),
                           gpu_gb=round(o['gpu_gb'], 1)), open(osp.join(d, 'meta.json'), 'w'), indent=1)
            if not a.drafts_only:
                Image.fromarray(o['edited']).save(osp.join(d, 'edited.png'))
            say(f"{c['id']} ok {o['seconds']:.0f}s (cutout here {wait:.0f}s) GPU {o['gpu_gb']:.1f} GB {o['note']}")
        send(out, None)
        out.close()
        code = ssh.wait(timeout=60)
        say(f'remote process ended, code {code}')
        if failed or code:
            raise SystemExit(1)
    finally:
        if ssh.poll() is None:
            ssh.kill()


if __name__ == '__main__':
    main()
