#!/usr/bin/env python3
"""CPU-only tests for SPACE-VAR editor with a mock Infinity model (no weights)."""
import os
import sys
import types
from functools import partial

import numpy as np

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
    import torch
    import torch.nn as nn
    from infinity.models.basic import CrossAttnBlock, AdaLNBeforeHead
    from infinity.models.space_var_editor import SpaceVarConfig, space_var_edit, apply_confidence_margin

    C, D, NBITS, CT5 = 16, 16, 2, 8
    scale_schedule = [(1, 1, 1), (1, 2, 2), (1, 4, 4)]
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
            # bits [B,1,h,w,d] (soft allowed because bits_to_codes is linear in 0/1 labels)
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

        def decode(self, z):
            # z [1,4,H,W] -> [1,3,16,16]
            return torch.zeros(1, 3, 16, 16)

    # default schedule and confidence margin helper
    assert SpaceVarConfig().anchor_end == 0
    assert SpaceVarConfig().edit_mode == 'target'
    assert SpaceVarConfig().edit_strength == 0.5
    assert SpaceVarConfig().contrast_gate == 0.15
    assert SpaceVarConfig().eta_schedule == (1.0,) * 7
    q = torch.tensor([0.61, 0.51, 0.49, 0.39])
    a = torch.tensor([0.01, 0.01, 0.99, 0.99])
    q2 = apply_confidence_margin(q, a, 0.05)
    assert torch.allclose(q2, torch.tensor([0.61, 0.01, 0.99, 0.39])), q2

    torch.manual_seed(0)
    model = FakeModel()
    vae = FakeVAE()
    src_bits = [(torch.rand(1, 1, h, w, NBITS) > 0.5).float()
                for _, h, w in scale_schedule]
    src_cond = (torch.randn(5, CT5), [5], None, 5)
    tgt_cond = (torch.randn(5, CT5), [5], None, 5)
    mask = torch.zeros(16, 16)
    mask[4:12, 4:12] = 1.0

    cfg = SpaceVarConfig(
        anchor_end=1, edit_end=2, eta_schedule=(1.0,), source_rho=0.99,
        use_soft_edit=True, use_cgma=True, cgma_lambda=0.5,
        cgma_layer_start=0, cgma_layer_end=-1, cgma_rows='e',
        use_retain_flag=True, use_residual_gate=True, probe_editability=True,
        cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                         src_cond, tgt_cond, mask, cfg, retain_object=True)
    assert out['edited'].shape == (16, 16, 3)
    assert out['recon'].shape == (16, 16, 3)
    assert len(out['scales']) == 3
    assert [s['phase'] for s in out['scales']] == ['anchor', 'edit', 'refine']
    assert np.isfinite(out['edited']).all()

    # retain_object=False path: no inside-mask source context, no probe needed
    cfg2 = SpaceVarConfig(
        anchor_end=1, edit_end=2, eta_schedule=(1.0,), source_rho=0.99,
        use_soft_edit=False, use_cgma=True, cgma_lambda=0.5,
        cgma_layer_start=0, cgma_layer_end=-1,
        use_retain_flag=True, use_residual_gate=True, probe_editability=True,
        cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out2 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                          src_cond, tgt_cond, mask, cfg2, retain_object=False)
    assert out2['edited'].shape == (16, 16, 3)

    # multi-refinement scales (4 scales total) catches E/U-only row shrink across refine steps
    scale4 = [(1, 1, 1), (1, 2, 2), (1, 4, 4), (1, 8, 8)]
    total4 = sum(h * w for _, h, w in scale4)
    rope4 = {str(tuple(scale4)): torch.stack([torch.ones(1, 1, 1, total4, 4), torch.zeros(1, 1, 1, total4, 4)], 0)}
    model.rope2d_freqs_grid = {**rope, **rope4}
    src_bits4 = [(torch.rand(1, 1, h, w, NBITS) > 0.5).float() for _, h, w in scale4]
    cfg4 = SpaceVarConfig(
        anchor_end=1, edit_end=2, eta_schedule=(1.0,), source_rho=0.99,
        use_soft_edit=True, use_cgma=True, cgma_lambda=0.5,
        cgma_layer_start=0, cgma_layer_end=-1,
        use_retain_flag=True, use_residual_gate=True, probe_editability=True,
        cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out4 = space_var_edit(model, vae, scale4, scale4, src_bits4,
                          src_cond, tgt_cond, mask, cfg4, retain_object=True)
    assert out4['edited'].shape == (16, 16, 3)
    assert [s['phase'] for s in out4['scales']] == ['anchor', 'edit', 'refine', 'refine']

    # editing from scale 1 (anchor_end=0): no source copy
    cfg0 = SpaceVarConfig(
        anchor_end=0, edit_end=2, eta_schedule=(1.0,) * 7, source_rho=0.99,
        use_soft_edit=True, use_cgma=True, cgma_lambda=0.5,
        cgma_layer_start=0, cgma_layer_end=-1,
        use_retain_flag=True, use_residual_gate=True, probe_editability=True,
        cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    out0 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                          src_cond, tgt_cond, mask, cfg0, retain_object=True)
    assert out0['edited'].shape == (16, 16, 3)
    assert [s['phase'] for s in out0['scales']] == ['edit', 'edit', 'refine']

    # differential mode still runs
    cfgd = SpaceVarConfig(
        anchor_end=0, edit_end=2, eta_schedule=(1.0,) * 7, edit_mode='differential',
        source_rho=0.80, use_soft_edit=True, use_cgma=True, cgma_lambda=0.25,
        cgma_start_scale=3, cgma_layer_start=0, cgma_layer_end=-1,
        use_retain_flag=True, use_residual_gate=True, probe_editability=True,
        conf_margin=0.0, coarse_mask_full=2, cfg=4.0, tau=0.5, top_k=0, top_p=0.97, seed=0)
    outd = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                          src_cond, tgt_cond, mask, cfgd, retain_object=True)
    assert outd['edited'].shape == (16, 16, 3)

    # component switches off
    cfg3 = SpaceVarConfig(
        anchor_end=1, edit_end=2, eta_schedule=(1.0,), use_cgma=False,
        use_residual_gate=False, probe_editability=False, top_k=0, seed=0)
    out3 = space_var_edit(model, vae, scale_schedule, vae_scale_schedule, src_bits,
                          src_cond, tgt_cond, mask, cfg3, retain_object=True)
    assert out3['edited'].shape == (16, 16, 3)


if __name__ == '__main__':
    test_space_var_mock()
    print('SPACE-VAR CPU mock tests passed')
