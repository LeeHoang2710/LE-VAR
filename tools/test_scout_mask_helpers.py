"""CPU checks for the retained-object target-mask scout."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scout_mask_helpers import (fuse_soft_target_mask, propose_target_mask,
                                square_dilate, vision_object_match)
from scout_imba_target_masks import _vae_feature_grid, selected_records


class ScoutMaskTests(unittest.TestCase):
    def test_square_dilate_matches_square_neighborhood(self):
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 2] = True
        result = square_dilate(mask, 1.0)
        expected = np.zeros_like(mask)
        expected[1:4, 1:4] = True
        np.testing.assert_array_equal(result, expected)

    def test_moved_attention_can_vacate_source(self):
        attention = np.zeros((8, 8), dtype=np.float32)
        attention[1:3, 5:7] = 1.0
        source = np.zeros((8, 8), dtype=np.float32)
        source[5:7, 1:3] = 1.0
        canvas = np.ones((8, 8), dtype=np.float32)
        _, target, details = propose_target_mask(attention, source, canvas,
                                                 min_area_ratio=1, max_area_ratio=1)
        self.assertEqual(target.sum(), 4)
        self.assertEqual(target[5:7, 1:3].sum(), 0)
        self.assertFalse(details['low_confidence'])

    def test_flat_map_does_not_invent_a_mask(self):
        attention = np.ones((8, 8), dtype=np.float32)
        source = np.zeros((8, 8), dtype=np.float32)
        source[3:5, 3:5] = 1
        _, target, details = propose_target_mask(attention, source, np.ones((8, 8)))
        self.assertFalse(target.any())
        self.assertTrue(details['low_confidence'])

    def test_vision_match_finds_moved_object(self):
        source = np.zeros((8, 8, 2), dtype=np.float32)
        draft = np.zeros_like(source)
        source[..., 1] = draft[..., 1] = 1
        source[5:7, 1:3] = [1, 0]
        draft[1:3, 5:7] = [1, 0]
        coverage = np.zeros((8, 8), dtype=np.float32)
        coverage[5:7, 1:3] = 1
        vision, details = vision_object_match(source, draft, coverage, np.ones((8, 8)))
        self.assertFalse(details['low_confidence'])
        self.assertGreater(float(vision[1:3, 5:7].mean()), 0.85)
        self.assertLess(float(vision[5:7, 1:3].mean()), 0.15)

    def test_soft_fusion_uses_both_signals_without_source_union(self):
        token = np.zeros((4, 4), dtype=np.float32)
        vision = np.zeros_like(token)
        token[0, 3] = vision[0, 3] = 1
        soft, binary, details = fuse_soft_target_mask(
            token, vision, np.ones_like(token), token_confident=True,
            vision_confident=True, alpha=0.5)
        self.assertEqual(details['effective_alpha'], 0.5)
        self.assertEqual(float(soft[0, 3]), 1.0)
        self.assertEqual(int(binary.sum()), 1)
        self.assertFalse(binary[3, 0])

    def test_flat_vision_falls_back_to_token(self):
        source = np.ones((4, 4, 2), dtype=np.float32)
        mask = np.zeros((4, 4), dtype=np.float32)
        mask[1:3, 1:3] = 1
        vision, details = vision_object_match(source, source, mask, np.ones_like(mask))
        self.assertTrue(details['low_confidence'])
        self.assertFalse(vision.any())
        token = mask.copy()
        soft, _, fusion = fuse_soft_target_mask(token, vision, np.ones_like(mask),
                                                token_confident=True, vision_confident=False)
        np.testing.assert_array_equal(soft, token)
        self.assertEqual(fusion['effective_alpha'], 1.0)

    def test_vae_feature_grid_sums_residual_codes(self):
        class FakeVAE:
            class quantizer:
                z_interplote_up = 'trilinear'

                class lfq:
                    @staticmethod
                    def indices_to_codes(labels, label_type):
                        assert label_type == 'bit_label'
                        return labels

        first = torch.ones((1, 2, 1, 2, 2))
        second = 2 * first
        grid = _vae_feature_grid(FakeVAE(), [first, second], [(1, 2, 2)])
        self.assertEqual(grid.shape, (2, 2, 2))
        np.testing.assert_array_equal(grid, np.full((2, 2, 2), 3))

    def test_selected_records_uses_dataset_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data.json').write_text(json.dumps([
                {'object': 'foreground', 'retain_object': True},
                {'object': 'foreground', 'retain_object': False},
                {'object': 'background', 'retain_object': True},
                {'object': 'foreground', 'retain_object': True},
            ]))
            self.assertEqual([i for i, _ in selected_records(root, None, 0, None)], [0, 3])
            self.assertEqual([i for i, _ in selected_records(root, None, 1, 1)], [3])
            with self.assertRaises(ValueError):
                selected_records(root, [1], 0, None)


if __name__ == '__main__':
    unittest.main()
