"""Free generation (no edit) of pose prompts with the editor's sampling settings, + comparison sheet.
usage (from repo root, after source scripts/env.sh): python tools/free_gen_check.py <out_dir>
"""
import argparse, os, os.path as osp, sys
import cv2, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from tools.run_infinity import add_common_arguments, load_tokenizer, load_visual_tokenizer, load_transformer, gen_one_img
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SWEEP = 'outputs/refine_sweep'
SEEDS = [0, 1, 2, 3]
RECS = [  # (record dir, prompt)
    ('036_giraffe', 'A photo of a giraffe eating the grass below.'),
    ('037_giraffe', 'A photo of a sitting giraffe.'),
    ('035_giraffe', 'A giraffe with a short neck.'),
    ('056_teddy_1', 'A photo of a teddy bear doing pushups.'),
    ('003_dog2_standing', 'A photo of a dog laying down.'),
]

p = argparse.ArgumentParser(); add_common_arguments(p)
args = p.parse_args(['--pn', '1M', '--model_path', 'weights/infinity_2b_reg.pth', '--vae_type', '32',
                     '--vae_path', 'weights/infinity_vae_d32reg.pth', '--add_lvl_embeding_only_first_block', '1',
                     '--use_bit_label', '1', '--model_type', 'infinity_2b', '--rope2d_each_sa_layer', '1',
                     '--rope2d_normalized_by_hw', '2', '--use_scale_schedule_embedding', '0',
                     '--text_encoder_ckpt', 'weights/flan-t5-xl', '--text_channels', '2048',
                     '--apply_spatial_patchify', '0', '--checkpoint_type', 'torch', '--cfg', '4', '--tau', '0.5'])
args.cfg = 4.0
tok, enc = load_tokenizer(t5_path=args.text_encoder_ckpt)
vae = load_visual_tokenizer(args)
model = load_transformer(vae, args)
ss = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[1.0]['1M']['scales']]

paths = {}
with torch.autocast('cuda', dtype=torch.bfloat16), torch.no_grad():
    for rec, prompt in RECS:
        for s in SEEDS:
            img = gen_one_img(model, vae, tok, enc, prompt, g_seed=s, gt_leak=0, gt_ls_Bl=None, cfg_list=args.cfg,
                              tau_list=args.tau, scale_schedule=ss, cfg_insertion_layer=[0], vae_type=args.vae_type,
                              top_k=900, top_p=0.97, sampling_per_bits=1)
            fp = osp.join(OUT, f'{rec}_seed{s}.png')
            cv2.imwrite(fp, img.cpu().numpy())
            paths[(rec, s)] = fp
            print('saved', fp, flush=True)

# ---- sheet: source | r2_prior edit | free gen seeds
T, G, PH = 300, 8, 34
FD = '/usr/share/fonts/truetype/dejavu/'
fb, fs = ImageFont.truetype(FD + 'DejaVuSans-Bold.ttf', 20), ImageFont.truetype(FD + 'DejaVuSans.ttf', 18)
cols = ['source', 'edit r2_prior'] + [f'free gen seed {s}' + (' (= edit seed)' if s == 0 else '') for s in SEEDS]
W = G + len(cols) * (T + G)
cv = Image.new('RGB', (W, 40 + len(RECS) * (PH + T + G)), 'white'); d = ImageDraw.Draw(cv)
for c, n in enumerate(cols):
    d.text((G + c * (T + G), 10), n, font=fb, fill=(20, 20, 20))
y = 40
for rec, prompt in RECS:
    d.text((G, y + 6), f'"{prompt}"', font=fb, fill=(20, 20, 20)); y += PH
    ims = [osp.join(SWEEP, 'r2_prior', rec, 'source.png'), osp.join(SWEEP, 'r2_prior', rec, 'refine_edited.png')] + \
          [paths[(rec, s)] for s in SEEDS]
    for c, ip in enumerate(ims):
        cv.paste(Image.open(ip).convert('RGB').resize((T, T), Image.LANCZOS), (G + c * (T + G), y))
    y += T + G
cv.save(osp.join(OUT, 'free_gen_sheet.png')); print('sheet', osp.join(OUT, 'free_gen_sheet.png'))
