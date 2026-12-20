#!/usr/bin/env python3
"""CPU-only tests for MLN mask utilities and the Infinity mask engine (no weights)."""
import importlib.util
import os
import sys
import types
from functools import partial

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ---- pure utility tests (load module without importing the infinity package) ----
_path = os.path.join(ROOT, 'infinity', 'models', 'pie_mask_utils.py')
_spec = importlib.util.spec_from_file_location('pie_mask_utils', _path)
_u = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_u)


def test_utils():
    assert _u.strip_edit_brackets('a cartoon dog [with tail down] [jumping] on  the ground') == \
        'a cartoon dog with tail down jumping on the ground'

    # token filtering: specials, stopwords, punctuation removed
    ids = [0, 3, 4, 1]
    texts = ['<pad>', '▁a', '▁curving', '</s>']
    pos = _u.select_prompt_word_positions(texts, ids, special_ids=[0, 1])
    assert pos == [2], pos

    # MLN-style diff: source/target word maps padded, global max normalization
    L = 4 * 4
    src_att = np.zeros((L, 4), dtype=np.float32)
    tgt_att = np.zeros((L, 4), dtype=np.float32)
    # token 2 (content word) differs in a 2x2 block; stopword token 1 differs too and must be ignored
    src_att[:4, 2] = 0.1
    tgt_att[:4, 2] = 0.9
    src_att[4:, 1] = 0.0
    tgt_att[4:, 1] = 1.0
    dmap, info = _u.build_mln_diff_map(
        src_att, tgt_att,
        ids, texts, ids, ['<pad>', '▁a', '▁curving', '</s>'],
        special_ids=[0, 1], grid_hw=(4, 4))
    assert dmap.shape == (4, 4)
    assert np.allclose(dmap[0, :], 1.0)
    assert dmap[1:, :].max() == 0.0
    assert info['src_word_positions'] == [2] and info['tgt_word_positions'] == [2]

    # ROI-only normalization/threshold
    h = w = 64
    roi = np.zeros((h, w), dtype=bool)
    roi[16:48, 16:48] = True
    arr = np.zeros((h, w), dtype=np.float32)
    arr[roi] = np.arange(int(roi.sum()), dtype=np.float32)
    arr[~roi] = 1e6
    norm, lo, hi = _u.minmax_normalize_inside(arr, roi)
    assert norm[~roi].max() == 0 and np.isclose(norm[roi].max(), 1.0)
    out = _u.threshold_inside_roi(norm, roi, 0.90)
    assert not np.any(out & ~roi)
    assert 0.08 <= out.sum() / roi.sum() <= 0.11
    rgb = _u.colorize_diff_inside_roi(norm, roi)
    assert rgb[~roi].max() == 0 and rgb[roi].max() > 0
    src = np.full((h, w, 3), 100, dtype=np.uint8)
    ov = _u.overlay_mask_on_source(src, out)
    assert np.array_equal(ov[~roi], src[~roi])
    assert _u.decode_rle_mask([0, 512 * 512]).all()


def test_engine_mock():
    # minimal stubs for optional deps if absent
    try:
        import timm  # noqa: F401
    except Exception:
        timm = types.ModuleType('timm')
        models = types.ModuleType('timm.models')
        models.register_model = lambda *a, **k: (lambda cls: cls)
        loss = types.ModuleType('timm.loss')

        class SoftTargetCrossEntropy:
            pass
        loss.SoftTargetCrossEntropy = SoftTargetCrossEntropy
        layers = types.ModuleType('timm.models.layers')

        class DropPath:
            def __init__(self, *a, **k):
                pass
            def __call__(self, x):
                return x
        layers.DropPath = DropPath
        layers.drop_path = lambda x, *a, **k: x
        models.layers = layers
        timm.models = models
        timm.loss = loss
        for n, m in [('timm', timm), ('timm.models', models),
                     ('timm.models.layers', layers), ('timm.loss', loss)]:
            sys.modules[n] = m

    import torch
    import torch.nn as nn
    from infinity.models.basic import CrossAttnBlock, AdaLNBeforeHead
    from infinity.models.mln_mask import MLNMaskConfig, extract_last_scale_attention

    C, D, NBITS, CT5 = 16, 16, 2, 8
    scale_schedule = [(1, 1, 1), (1, 2, 2), (1, 4, 4), (1, 6, 6)]
    vae_scale_schedule = scale_schedule
    total = sum(h * w for _, h, w in scale_schedule)
    rope = {str(tuple(scale_schedule)):
            torch.stack([torch.ones(1, 1, 1, total, 4), torch.zeros(1, 1, 1, total, 4)], 0)}

    class Ada(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(C, 6 * C)
        def forward(self, cond):
            return self.lin(cond).view(cond.shape[0], 1, 6, -1)

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_block_chunks = 1
            blk = CrossAttnBlock(
                embed_dim=C, kv_dim=D, cross_attn_layer_scale=0.1, cond_dim=D, act=False,
                shared_aln=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), num_heads=2,
                mlp_ratio=4., drop=0., drop_path=0., tau=1., cos_attn=False, swiglu=False,
                customized_flash_attn=False, fused_mlp=False, fused_norm_func=None,
                checkpointing_sa_only=False, use_flex_attn=False, batch_size=2,
                pad_to_multiplier=1, apply_rope2d=False, rope2d_normalized_by_hw=0)
            self.blocks = nn.ModuleList([blk])
            self.unregistered_blocks = [blk]
            self.pos_start = nn.Parameter(torch.randn(1, 1, C))
            self.shared_ada_lin = Ada()
            self.cfg_uncond = nn.Parameter(torch.randn(512, CT5), requires_grad=False)
            self.head_nm = AdaLNBeforeHead(C, D, False, partial(nn.LayerNorm, eps=1e-6))
            self.head = nn.Linear(C, 2 * NBITS)
            self.sos_proj = nn.Linear(CT5, C)
            self.ca_proj = nn.Linear(CT5, D)
            self.norm0_ve = nn.Identity()
            self.word_embed = nn.Linear(4, C)
            self.rope2d_freqs_grid = rope
            self.apply_spatial_patchify = 0
            self.add_lvl_embeding_only_first_block = True

        def text_norm(self, x):
            return x

        def text_proj_for_sos(self, kvtuple):
            return self.sos_proj(kvtuple[0].mean(0, keepdim=True))

        def text_proj_for_ca(self, kv):
            return self.ca_proj(kv)

        def get_logits(self, h, cond):
            with torch.autocast('cuda', enabled=False):
                return self.head(self.head_nm(h.float(), cond.float()))

        def add_lvl_embeding(self, feature, si, scale_schedule, need_to_pad=0):
            return feature

    class LFQ:
        def indices_to_codes(self, bits, label_type='bit_label'):
            b = bits.float()[0, 0]
            x = b.mean(-1)
            return torch.stack([x, x * 0.5, x * 0.25, x * 0.125], 0).unsqueeze(0).unsqueeze(2)

    class Quant:
        def __init__(self):
            self.lfq = LFQ()
            self.z_interplote_up = 'trilinear'

    class FakeVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.quantizer = Quant()

    torch.manual_seed(0)
    model = FakeModel()
    vae = FakeVAE()
    src_bits = [(torch.rand(1, 1, h, w, NBITS) > 0.5).float()
                for _, h, w in scale_schedule]
    src_cond = (torch.randn(5, CT5), [5], None, 5)
    tgt_cond = (torch.randn(5, CT5), [5], None, 5)

    out_last = extract_last_scale_attention(
        model, vae, scale_schedule, vae_scale_schedule, src_bits, src_cond, tgt_cond,
        MLNMaskConfig(mode='last_scale', layer_start=0, layer_end=0))
    assert out_last['attn_src'].shape == (36, 5)
    assert out_last['attn_tgt'].shape == (36, 5)
    assert out_last['layers_captured'] == 1
    assert np.isfinite(out_last['attn_src']).all() and (out_last['attn_src'] >= 0).all()

    out_regen = extract_last_scale_attention(
        model, vae, scale_schedule, vae_scale_schedule, src_bits, src_cond, tgt_cond,
        MLNMaskConfig(mode='from_scale7', regen_start=3, layer_start=0, layer_end=0,
                      regen_tau=0.5, regen_top_k=0, regen_top_p=0.97, regen_seed=0))
    assert out_regen['attn_src'].shape == (36, 5)
    assert out_regen['attn_tgt'].shape == (36, 5)
    assert out_regen['mode'] == 'from_scale7' and out_regen['regen_start'] == 3
    assert np.isfinite(out_regen['attn_src']).all()


if __name__ == '__main__':
    test_utils()
    test_engine_mock()
    print('pie MLN mask tests passed')
