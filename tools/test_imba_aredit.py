#!/usr/bin/env python3
"""CPU-only tests for the IMBA AREdit editor (mock Infinity, no weights)."""
import os
import sys
import types
from functools import partial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _install_stubs():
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
            def __init__(self, *a, **k): pass
            def __call__(self, x, *a, **k): return x
        layers.DropPath = DropPath
        layers.drop_path = lambda x, *a, **k: x
        models.layers = layers
        timm.models = models
        timm.loss = loss
        for n, m in [('timm', timm), ('timm.models', models),
                     ('timm.models.layers', layers), ('timm.loss', loss)]:
            sys.modules[n] = m


def test_aredit_mock():
    _install_stubs()
    import numpy as np
    import torch
    import torch.nn as nn
    from infinity.models.basic import CrossAttnBlock, AdaLNBeforeHead
    from infinity.models.aredit_editor import AREditConfig, aredit_edit, align_prompt_tokens

    C, D, NBITS, CT5 = 16, 16, 2, 8
    scale_schedule = [(1, 1, 1), (1, 2, 2), (1, 4, 4), (1, 8, 8)]
    vae_scale_schedule = scale_schedule
    total = sum(h * w for _, h, w in scale_schedule)
    rope = {str(tuple(scale_schedule)):
            torch.stack([torch.ones(1, 1, 1, total, 4), torch.zeros(1, 1, 1, total, 4)], 0)}

    class Ada(nn.Module):
        def __init__(self):
            super().__init__(); self.lin = nn.Linear(C, 6 * C)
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
        def text_norm(self, x): return x
        def text_proj_for_sos(self, kvtuple):
            return self.sos_proj(kvtuple[0].mean(0, keepdim=True))
        def text_proj_for_ca(self, kv): return self.ca_proj(kv)
        def get_logits(self, h, cond):
            with torch.autocast('cuda', enabled=False):
                return self.head(self.head_nm(h.float(), cond.float()))
        def add_lvl_embeding(self, feature, si, scale_schedule, need_to_pad=0):
            return feature

    class LFQ:
        def indices_to_codes(self, bits, label_type='bit_label'):
            b = bits.float()[:, 0]
            x = b.mean(-1)
            return torch.stack([x, x * 0.5, x * 0.25, x * 0.125], 1).unsqueeze(2)

    class Quant:
        def __init__(self):
            self.lfq = LFQ(); self.z_interplote_up = 'trilinear'

    class FakeVAE(nn.Module):
        def __init__(self):
            super().__init__(); self.quantizer = Quant()
        def decode(self, z):
            return torch.zeros(z.shape[0], 3, 16, 16)

    torch.manual_seed(0)
    model = FakeModel(); vae = FakeVAE()
    src_bits = [(torch.rand(1, 1, h, w, NBITS) > 0.5).float() for _, h, w in scale_schedule]
    src_cond = (torch.randn(5, CT5), [5], None, 5)
    tgt_cond = (torch.randn(6, CT5), [6], None, 6)
    mask = torch.zeros(16, 16); mask[4:12, 4:12] = 1.0

    cfg = AREditConfig(tau_drop=0.2, cfg=4.0, tau_temp=0.5,
                       top_k=0, top_p=0.97, seed=0, gamma=3, mask_mode='given',
                       attention_control=True, attention_control_max_res=16)
    out = aredit_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                      src_cond, tgt_cond, mask, cfg,
                      src_token_ids=[1, 2, 3, 4], tgt_token_ids=[1, 2, 5, 6])
    assert out['edited'].shape == (16, 16, 3)
    assert out['recon'].shape == (16, 16, 3)
    assert np.isfinite(out['edited']).all()
    assert len(out['scales']) == 4
    assert [s['reused'] for s in out['scales']] == [True, True, True, False]
    assert align_prompt_tokens([1, 2, 3], [1, 9, 3]) == {0: 0, 2: 2}
    assert len(out['adaptive_maps']) == 4 and len(out['final_maps']) == 4
    assert len(out['adaptive_bit_masks']) == 4
    assert out['adaptive_bit_masks'][-1].shape == (8, 8, NBITS)
    assert out['final_bit_masks'][-1].shape == (8, 8, NBITS)
    assert len(out['user_maps']) == 4

    # mask_mode='bound' + gamma=0 path
    cfg2 = AREditConfig(gamma=0, mask_mode='bound', mask_bound=0.3,
                        top_k=0, top_p=0.97, seed=0)
    out2 = aredit_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                       src_cond, tgt_cond, mask, cfg2)
    assert out2['edited'].shape == (16, 16, 3)
    assert np.isfinite(out2['edited']).all()
    assert all(not s['reused'] for s in out2['scales'])


if __name__ == '__main__':
    test_aredit_mock()
    print('IMBA AREdit CPU mock tests passed')
