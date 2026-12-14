"""CPU checks for scale selection and feature injection hooks."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from savaredit_feature_helpers import Injector, blend_feature, mean_attention_rows, parse_indices


class FeatureStudyTests(unittest.TestCase):
    def test_indices(self):
        self.assertEqual(parse_indices('0,2,5-7', 13), [0, 2, 5, 6, 7])
        with self.assertRaises(ValueError):
            parse_indices('13', 13)

    def test_blend(self):
        source = torch.ones((1, 2, 3))
        target = torch.zeros((2, 2, 3))
        self.assertTrue(torch.equal(blend_feature(source, target, 0), target))
        self.assertTrue(torch.equal(blend_feature(source, target, 1), source.expand_as(target)))
        self.assertTrue(torch.equal(blend_feature(source, target, 0.5), target + 0.5))

    def test_hook_only_selected_scale(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ffn = torch.nn.Identity()

            def forward(self, x, *, scale_ind):
                return self.ffn(x)

        class Model:
            unregistered_blocks = [Block()]

        model = Model()
        injector = Injector(model, torch.full((1, 2, 3), 4.0), 5, 0, 'ffn', 0.5)
        try:
            x = torch.zeros((1, 2, 3))
            self.assertTrue(torch.equal(model.unregistered_blocks[0](x, scale_ind=4), x))
            self.assertTrue(torch.equal(model.unregistered_blocks[0](x, scale_ind=5), x + 2))
            self.assertEqual(injector.calls, 1)
        finally:
            injector.close()

    def test_self_attention_output_injection(self):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sa = torch.nn.Identity()
                self.ffn = torch.nn.Identity()

            def forward(self, x, *, scale_ind):
                return self.ffn(self.sa(x))

        class Model:
            unregistered_blocks = [Block()]

        model = Model()
        source = torch.full((1, 2, 3), 4.0)
        injector = Injector(model, source, 6, 0, 'sa', 0.5)
        try:
            target = torch.zeros((1, 2, 3))
            self.assertTrue(torch.equal(model.unregistered_blocks[0](target, scale_ind=5), target))
            self.assertTrue(torch.equal(model.unregistered_blocks[0](target, scale_ind=6), target + 2))
            self.assertEqual(injector.calls, 1)
        finally:
            injector.close()

    def test_attention_rows_include_all_keys(self):
        q = torch.zeros((1, 2, 3, 4))
        keys = torch.zeros((1, 2, 5, 4))
        rows = mean_attention_rows(q, keys, scale=1.0, chunk_size=2)
        self.assertEqual(tuple(rows.shape), (3, 5))
        self.assertTrue(torch.allclose(rows.float(), torch.full((3, 5), 0.2), atol=1e-3))
        self.assertTrue(torch.allclose(rows.float().sum(-1), torch.ones(3), atol=1e-3))


if __name__ == '__main__':
    unittest.main(verbosity=2)
