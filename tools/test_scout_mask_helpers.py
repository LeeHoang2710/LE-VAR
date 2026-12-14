"""CPU checks for the retained-object target-mask scout."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scout_mask_helpers import propose_target_mask, square_dilate
from scout_imba_target_masks import selected_records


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
