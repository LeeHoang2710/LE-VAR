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
from infinity.models.aredit_editor import (AREditConfig, derive_neutral_source_prompt, align_prompt_tokens,
                                          _allowed_mask, _per_scale, _controlled_ca_forward)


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
    print('aredit repro helper tests passed')


if __name__ == '__main__':
    main()
