"""Quick unit checks for the AREdit reproduction helpers (no model weights / no GPU required)."""
import os, os.path as osp, sys, types
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
try:
    import timm  # noqa: F401
except Exception:
    # local code-only check environment may not have timm; basic.py only needs these symbols
    timm = types.ModuleType('timm'); models = types.ModuleType('timm.models')
    models.register_model = lambda *a, **k: (lambda cls: cls)
    loss = types.ModuleType('timm.loss')
    class SoftTargetCrossEntropy:
        pass
    loss.SoftTargetCrossEntropy = SoftTargetCrossEntropy
    layers = types.ModuleType('timm.models.layers')
    class DropPath:
        def __init__(self, *a, **k): pass
        def __call__(self, x): return x
    layers.DropPath = DropPath; layers.drop_path = lambda x, *a, **k: x
    models.layers = layers; timm.models = models; timm.loss = loss
    for n, m in [('timm', timm), ('timm.models', models), ('timm.models.layers', layers), ('timm.loss', loss)]:
        sys.modules.setdefault(n, m)

import torch
import torch.nn as nn
from infinity.models.aredit_editor import (AREditConfig, CADiffConfig, derive_neutral_source_prompt,
                                          align_prompt_tokens, _allowed_mask, _per_scale,
                                          _controlled_ca_forward, mask_schedule_weights,
                                          combine_mask_signals, update_target_mask_cells,
                                          _select_budget_tokens, _align_prompt_token_positions,
                                          _attention_diff_from_pair, ca_diff_mask_from_map,
                                          _content_token_positions, _raw_token_diff_map,
                                          _smooth_map_2d, multiscale_fuse_maps)


def main():
    assert derive_neutral_source_prompt('A photo of a sitting dog.', 'a sitting dog') == 'A photo of a dog.'
    assert derive_neutral_source_prompt('A photo of a cat yawning.', 'a cat') == 'A photo of a cat.'
    assert derive_neutral_source_prompt('A photo of a teddy bear doing pushups.', 'a teddy bear') == 'A photo of a teddy bear.'
    assert derive_neutral_source_prompt('Two kissing parrots.', 'Two kissing parrots.') == 'A photo of two parrots.'
    assert align_prompt_tokens([1, 2, 3, 4], [1, 2, 9, 4]) == {0: 0, 1: 1, 3: 3}
    assert _per_scale(4.0, 3) == [4.0, 4.0, 4.0]
    assert _per_scale([4.0, 2.0], 4) == [4.0, 2.0, 2.0, 2.0]
    m = torch.zeros(64, 64); m[20:40, 20:40] = 1
    a_given = _allowed_mask(m, AREditConfig(mask_mode='given'))
    a_bound = _allowed_mask(m, AREditConfig(mask_mode='bound', mask_bound=0.3))
    assert a_given.float().sum() == 400
    assert a_bound.float().sum() > a_given.float().sum()

    class DummyCA(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim, self.num_heads, self.head_dim = 8, 2, 4
            self.scale = self.head_dim ** -0.5
            self.mat_q = nn.Linear(8, 8)
            self.mat_kv = nn.Linear(4, 16, bias=False)
            self.v_bias = nn.Parameter(torch.zeros(8))
            self.proj = nn.Linear(8, 8)
    ca = DummyCA()
    xn = torch.randn(1, 3, 8)
    kvp = torch.randn(5, 4)
    src_map = torch.randn(2, 3, 5).softmax(-1).numpy()
    out1 = _controlled_ca_forward(ca, xn, kvp, None, {})
    out2 = _controlled_ca_forward(ca, xn, kvp, src_map, {0: 0, 2: 2})
    assert out1.shape == (1, 3, 8) and torch.isfinite(out1).all()
    assert out2.shape == (1, 3, 8) and torch.isfinite(out2).all()

    # adaptive pipeline defaults + helpers: null conditioning, approach 2, target-confidence-only mask
    cfg_def = AREditConfig()
    assert cfg_def.ref_conditioning == 'null'
    assert cfg_def.approach == 2
    assert cfg_def.mask_signal_mode == 'target_conf'
    assert cfg_def.approach2_s3_budget == 0.15 and cfg_def.approach2_s4_budget == 0.70
    assert mask_schedule_weights(3, 6, 1.0, 0.6, 0.3) == {3: 1.0, 4: 0.6, 5: 0.3, 6: 0.3}
    assert mask_schedule_weights(4, 6, 1.0, 0.6, 0.3) == {4: 1.0, 5: 0.6, 6: 0.3}
    ca_m = torch.zeros(4, 4); ca_m[0, 0] = 1.0
    conf_m = torch.zeros(4, 4); conf_m[0, 0] = 1.0
    flip_m = torch.zeros(4, 4); flip_m[0, 0] = 1.0
    comb = combine_mask_signals(ca_m, conf_m, flip_m, (1 / 3, 1 / 3, 1 / 3))
    assert comb.shape == (4, 4) and comb[0, 0] > 0.9 and comb[3, 3] < 0.1
    dom = torch.ones(4, dtype=torch.bool)
    sel = _select_budget_tokens(torch.tensor([0.1, 0.9, 0.3, 0.8]), dom, 0.5)
    assert int(sel.sum().item()) == 2 and bool(sel[1]) and bool(sel[3])
    T = torch.zeros(16, 16, dtype=torch.bool); T[4:12, 4:12] = True
    B = torch.ones(16, 16, dtype=torch.bool)
    S = torch.zeros(4, 4); S[0, 0] = 1.0; S[3, 3] = 1.0
    T1, sup, cnt, info1 = update_target_mask_cells(T, B, S, 1.0, None, None, 0.55, 0.42, 0.30, 2)
    assert T1[0:4, 0:4].any() and T1[12:16, 12:16].any()
    S_low = torch.zeros(4, 4); S_low[1, 1] = 1.0
    T2, sup, cnt, _ = update_target_mask_cells(T1, B, S_low, 1.0, sup, cnt, 0.55, 0.42, 0.30, 2)
    T3, sup, cnt, info3 = update_target_mask_cells(T2, B, S_low, 1.0, sup, cnt, 0.55, 0.42, 0.30, 2)
    assert T3[4:8, 4:8].any() and not T3[8:12, 8:12].any()

    # cross-attention-difference helpers (MLN-style mask experiment)
    cd_def = CADiffConfig()
    assert cd_def.scales == (13,) and cd_def.quantile == 0.90
    assert cd_def.layer_start == 0 and cd_def.layer_end == 0
    assert cd_def.signal == 'fused' and cd_def.fuse_weight == 0.5
    assert cd_def.multiscale is True and cd_def.coarse_scales == (4, 5, 6) and cd_def.coarse_weight == 0.6
    assert cd_def.drop_gate is True and cd_def.drop_mode == 'auto' and cd_def.drop_quantile == 0.8
    pairs, un_tgt, un_src = _align_prompt_token_positions(
        [5, 6, 7, 8, 1], [5, 6, 9, 8, 1], special_ids=[1])
    assert pairs == [(0, 0), (1, 1), (3, 3)]
    assert un_tgt == [2] and un_src == [2]
    # H=1, L=4, Nt=3, Ns=2: spatial differences should be >= 0 and unmatched maps included
    at = torch.softmax(torch.randn(1, 4, 3), -1)
    as_ = torch.softmax(torch.randn(1, 4, 2), -1)
    d_all = _attention_diff_from_pair(at, as_, [(0, 0)], [1, 2], [1], 'all')
    d_shared = _attention_diff_from_pair(at, as_, [(0, 0)], [1, 2], [1], 'shared')
    assert d_all.shape == (4,) and d_shared.shape == (4,)
    assert (d_all >= 0).all() and (d_shared >= 0).all()
    dm = torch.linspace(0, 1, 100).view(10, 10)
    msk, dmn = ca_diff_mask_from_map(dm, 0.90)
    assert msk.sum().item() == 10 and dmn.min() >= 0 and dmn.max() <= 1
    const_msk, const_map = ca_diff_mask_from_map(torch.ones(4, 4), 0.8)
    assert not const_msk.any() and float(const_map.max()) == 0.0
    # stop-word filtering and raw-attention diff terms
    keep = _content_token_positions(
        [5, 6, 7, 8, 9, 1],
        ['▁A', '▁photo', '▁of', '▁standing', '▁dog', '</s>'], special_ids=[1])
    assert keep == [3, 4]
    rt = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
    rs = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
    raw_d = _raw_token_diff_map(rt, rs, [(0, 0)], [1], [1], 'all')
    assert raw_d.shape == (4,) and float(raw_d.max()) <= 1.0 + 1e-6
    assert raw_d.argmax().item() in (0, 1, 2, 3)
    sm = torch.zeros(8, 8); sm[4, 4] = 1.0
    sm1 = _smooth_map_2d(sm, 1.5)
    sm0 = _smooth_map_2d(sm, 0.0)
    assert sm1.shape == (8, 8) and torch.allclose(sm0, sm)
    assert float(sm1.sum()) > 0.9 and float(sm1[4, 4]) < 1.0
    # continuous multi-scale fusion: coarse map upsamples to target grid, mask is thresholded there
    fine = torch.zeros(8, 8); fine[6, 6] = 1.0
    coarse = torch.zeros(4, 4); coarse[0, 0] = 1.0
    fake_diff = {
        'ca_norms': {2: coarse.numpy(), 12: fine.numpy()},
        'diff_norm': {12: fine.numpy()},
        'drop_norms': {2: coarse.numpy(), 12: fine.numpy()},
        'fused_norms': {2: coarse.numpy(), 12: fine.numpy()},
    }
    ms = multiscale_fuse_maps(fake_diff, 12, [2], signal='fused', coarse_weight=0.6, quantile=0.8)
    assert tuple(ms['mask'].shape) == (8, 8)
    assert ms['coarse'] is not None and tuple(ms['coarse'].shape) == (8, 8)
    assert float(ms['coarse'].sum()) > 0.0 and bool(ms['mask'].any())
    assert ms['coarse_si'] == [2]
    print('aredit repro helper tests passed')


if __name__ == '__main__':
    main()
