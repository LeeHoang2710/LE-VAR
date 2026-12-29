#!/usr/bin/env python3
"""CPU-only tests for the simple unified SPACE-VAR editor (mock Infinity, no weights)."""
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
            def __init__(self, *a, **k):
                pass
            def __call__(self, x, *a, **k):
                return x
        layers.DropPath = DropPath
        layers.drop_path = lambda x, *a, **k: x
        models.layers = layers
        timm.models = models
        timm.loss = loss
        for n, m in [('timm', timm), ('timm.models', models),
                     ('timm.models.layers', layers), ('timm.loss', loss)]:
            sys.modules[n] = m


def test_space_var_mock():
    _install_stubs()
    import numpy as np
    import torch
    import torch.nn as nn
    from infinity.models.basic import CrossAttnBlock, AdaLNBeforeHead
    from infinity.models.space_var_editor import (
        SpaceVarConfig, space_var_edit, _token_target_support, _expand_support,
    )

    C, D, NBITS, CT5 = 16, 16, 2, 8
    scale_schedule = [(1, 1, 1), (1, 2, 2), (1, 4, 4), (1, 8, 8)]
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
                checkpointing_sa_only=False, use_flex_attn=False, batch_size=4,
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
            b = bits.float()[:, 0]
            x = b.mean(-1)
            return torch.stack([x, x * 0.5, x * 0.25, x * 0.125], 1).unsqueeze(2)

    class Quant:
        def __init__(self):
            self.lfq = LFQ()
            self.z_interplote_up = 'trilinear'
            self.z_interplote_down = 'area'

    class FakeVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.quantizer = Quant()
        def decode(self, z):
            return torch.zeros(z.shape[0], 3, 16, 16)

    torch.manual_seed(0)
    model = FakeModel()
    vae = FakeVAE()
    src_bits = [(torch.rand(1, 1, h, w, NBITS) > 0.5).float() for _, h, w in scale_schedule]
    src_cond = (torch.randn(5, CT5), [5], None, 5)
    tgt_cond = (torch.randn(5, CT5), [5], None, 5)
    mask = torch.zeros(16, 16)
    mask[4:12, 4:12] = 1.0

    # default edit_end=7; on 4 scales everything is edit
    cfg = SpaceVarConfig(use_soft_edit=True, use_residual_gate=True,
                         source_rho=0.8, edit_strength=0.5, contrast_gate=0.05,
                         use_cgma=True, cgma_lambda=0.25,
                         cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                         src_cond, tgt_cond, mask, cfg)
    assert out['edited'].shape == (16, 16, 3)
    assert out['recon'].shape == (16, 16, 3)
    assert [s['phase'] for s in out['scales']] == ['edit'] * 4
    assert np.isfinite(out['edited']).all()
    assert 'shift_mean' in out['scales'][0] and 'contrast_mean' not in out['scales'][0]
    # dynamic target support helper: zero below threshold, expands source mask
    u = torch.tensor([0.2, 0.5, 0.75, 1.0])
    sup = _token_target_support(u, 0.5)
    assert float(sup[0]) == 0.0 and float(sup[1]) == 0.0
    assert abs(float(sup[2]) - 0.5) < 1e-6 and float(sup[3]) == 1.0
    base_m = torch.zeros(2, 2)
    base_m[0, 0] = 1.0
    exp_m = _expand_support(base_m, torch.tensor([[0.0, 0.0], [0.0, 1.0]]))
    assert float(exp_m[0, 0]) == 1.0 and float(exp_m[1, 1]) == 1.0
    assert float(exp_m[0, 1]) == 0.0 and float(exp_m[1, 0]) == 0.0

    # mixed edit + multiple refine scales (row shrink regression)
    cfg2 = SpaceVarConfig(edit_end=2, use_soft_edit=True, use_residual_gate=True,
                          cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out2 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                          src_cond, tgt_cond, mask, cfg2)
    assert out2['edited'].shape == (16, 16, 3)
    assert [s['phase'] for s in out2['scales']] == ['edit', 'edit', 'refine', 'refine']

    # hard edit + no residual gate
    cfg3 = SpaceVarConfig(edit_end=2, use_soft_edit=False, use_residual_gate=False,
                          cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out3 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                          src_cond, tgt_cond, mask, cfg3)
    assert out3['edited'].shape == (16, 16, 3)

    # previous best-result contrast gate still available and row-shrink works (4 rows)
    cfg4 = SpaceVarConfig(edit_end=2, gate_mode='contrast', use_soft_edit=True,
                          use_residual_gate=True, use_cgma=True, cgma_lambda=0.25,
                          source_rho=0.8, edit_strength=0.5, contrast_gate=0.05,
                          cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out4 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                          src_cond, tgt_cond, mask, cfg4)
    assert out4['edited'].shape == (16, 16, 3)
    assert [s['phase'] for s in out4['scales']] == ['edit', 'edit', 'refine', 'refine']
    assert 'contrast_mean' in out4['scales'][0] and 'shift_mean' not in out4['scales'][0]

    # contrast gate without CPAM attention (IMBA SPACE-VAR path: 3 rows E/U/C)
    cfg5 = SpaceVarConfig(edit_end=2, gate_mode='contrast', use_soft_edit=True,
                          use_residual_gate=True, use_cgma=False,
                          source_rho=0.8, edit_strength=1.0, contrast_gate=0.05,
                          cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out5 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                          src_cond, tgt_cond, mask, cfg5)
    assert out5['edited'].shape == (16, 16, 3)
    assert [s['phase'] for s in out5['scales']] == ['edit', 'edit', 'refine', 'refine']

    # batched editor: two cases must match the single-case path
    from infinity.models.space_var_editor import space_var_edit_batch
    src_bits2 = [(torch.rand(1, 1, h, w, NBITS) > 0.5).float() for _, h, w in scale_schedule]
    src_cond2 = (torch.randn(5, CT5), [5], None, 5)
    tgt_cond2 = (torch.randn(5, CT5), [5], None, 5)
    mask2 = torch.zeros(16, 16)
    mask2[2:10, 8:14] = 1.0
    for mode in ('shift', 'contrast'):
        cfg_b = SpaceVarConfig(edit_end=4, gate_mode=mode, use_soft_edit=True,
                               use_residual_gate=True, use_cgma=True, cgma_lambda=0.25,
                               source_rho=0.8, edit_strength=0.5, contrast_gate=0.05,
                               cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
        a0 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule,
                            src_bits, src_cond, tgt_cond, mask, cfg_b)
        a1 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule,
                            src_bits2, src_cond2, tgt_cond2, mask2, cfg_b)
        stacked_bits = [torch.cat([src_bits[si], src_bits2[si]], dim=0)
                        for si in range(len(scale_schedule))]
        stacked_masks = torch.stack([mask, mask2], dim=0)
        ab = space_var_edit_batch(model, vae, scale_schedule, vae_scale_schedule,
                                  stacked_bits, [src_cond, src_cond2],
                                  [tgt_cond, tgt_cond2], stacked_masks, cfg_b)
        assert ab['edited'].shape == (2, 16, 16, 3)
        assert np.isfinite(ab['edited']).all()
        assert np.array_equal(ab['edited'][0], a0['edited']), mode
        assert np.array_equal(ab['edited'][1], a1['edited']), mode
        # refine row-shrink path for batch
        cfg_r = SpaceVarConfig(edit_end=2, gate_mode=mode, use_soft_edit=True,
                               use_residual_gate=True, use_cgma=True, cgma_lambda=0.25,
                               source_rho=0.8, edit_strength=0.5, contrast_gate=0.05,
                               cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
        ar0 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule,
                             src_bits, src_cond, tgt_cond, mask, cfg_r)
        ar1 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule,
                             src_bits2, src_cond2, tgt_cond2, mask2, cfg_r)
        abr = space_var_edit_batch(model, vae, scale_schedule, vae_scale_schedule,
                                   stacked_bits, [src_cond, src_cond2],
                                   [tgt_cond, tgt_cond2], stacked_masks, cfg_r)
        assert abr['edited'].shape == (2, 16, 16, 3)
        assert [s['phase'] for s in abr['scales'][0]] == ['edit', 'edit', 'refine', 'refine']
        assert np.array_equal(abr['edited'][0], ar0['edited']), mode + '-refine'
        assert np.array_equal(abr['edited'][1], ar1['edited']), mode + '-refine'
        cfg_nod = SpaceVarConfig(edit_end=2, gate_mode=mode, use_soft_edit=True,
                                 use_residual_gate=True, use_dynamic_mask=False,
                                 use_cgma=True, cgma_lambda=0.25,
                                 source_rho=0.8, edit_strength=0.5, contrast_gate=0.05,
                                 cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
        out_nod = space_var_edit(model, vae, scale_schedule, vae_scale_schedule,
                                 src_bits, src_cond, tgt_cond, mask, cfg_nod)
        assert out_nod['edited'].shape == (16, 16, 3)
        assert 'dyn_support_mean' not in out_nod['scales'][2]

    # Closed loop: outside the mask every pixel is the source reconstruction.
    cfg_l = SpaceVarConfig(edit_end=2, gate_mode='fit', edit_strength=1.0, full_cells=True,
                           closed_loop=True, source_scales=1, pixel_gate=True,
                           use_dynamic_mask=False, use_cgma=False, top_k=0, seed=0)
    out_l = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                           src_cond, tgt_cond, mask, cfg_l)
    keep = mask.cpu().numpy() < 0.5
    assert keep.any()
    assert (out_l['edited'][keep] == out_l['recon'][keep]).all()
    # An empty mask changes nothing.
    out_0 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                           src_cond, tgt_cond, torch.zeros_like(mask), cfg_l)
    assert (out_0['edited'] == out_0['recon']).all()


if __name__ == '__main__':
    test_space_var_mock()
    print('SPACE-VAR CPU mock tests passed')
