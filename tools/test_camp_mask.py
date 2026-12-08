"""CPU-only correctness checks for CAMP mask utilities.

Run from the repository root:

    python tools/test_camp_mask.py
"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import torch

# Load the module by path so the test does not import the full infinity.models
# package (which pulls timm and other training dependencies).
_CAMP_PATH = Path(__file__).resolve().parents[1] / 'infinity' / 'models' / 'camp_mask.py'
_SPEC = importlib.util.spec_from_file_location('camp_mask', _CAMP_PATH)
_camp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_camp)

aggregate_attention = _camp.aggregate_attention
area_coverage = _camp.area_coverage
area_mask = _camp.area_mask
camp_lambda_at = _camp.camp_lambda_at
camp_posterior = _camp.camp_posterior


class CampMaskTests(unittest.TestCase):
    def test_area_coverage_does_not_over_cover(self):
        mask = torch.zeros(1, 1, 4, 4)
        mask[0, 0, 0, 0] = 1.0
        coverage = area_coverage(mask, 2, 2)
        self.assertEqual(tuple(coverage.shape), (1, 4))
        # One 4x4 cell is 1/4 of a 2x2 cell. Max-pool would return 1.0.
        self.assertAlmostEqual(coverage.max().item(), 0.25, places=6)

    def test_area_coverage_global_token(self):
        mask = torch.zeros(1, 1, 4, 4)
        mask[..., :2] = 1.0
        coverage = area_coverage(mask, 1, 1)
        self.assertEqual(tuple(coverage.shape), (1, 1))
        self.assertAlmostEqual(coverage.item(), 0.5, places=6)

    def test_area_mask_threshold(self):
        mask = torch.zeros(1, 1, 4, 4)
        mask[0, 0, 0, 0] = 1.0
        self.assertEqual(area_mask(mask, 2, 2, 0.5).sum().item(), 0.0)
        self.assertEqual(area_mask(mask, 4, 4, 0.5).sum().item(), 1.0)

    def test_posterior_without_evidence_equals_prior(self):
        prior = torch.tensor([[0.1, 0.5, 0.9, 0.0]])
        evidence = torch.zeros_like(prior)
        canvas = torch.ones_like(prior)
        posterior = camp_posterior(prior, evidence, canvas, lam=2.0)
        expected = prior.clamp(1e-6, 1 - 1e-6)
        self.assertTrue(torch.allclose(posterior, expected, atol=1e-5))

    def test_attention_increases_posterior(self):
        prior = torch.tensor([[0.05, 0.4]])
        evidence = torch.ones_like(prior)
        canvas = torch.ones_like(prior)
        posterior = camp_posterior(prior, evidence, canvas, lam=2.0)
        self.assertTrue(torch.all(posterior > prior))
        self.assertTrue(torch.all(posterior < 1.0))

    def test_prior_floor_allows_growth_into_canvas(self):
        prior = torch.zeros(1, 1)
        evidence = torch.ones(1, 1)
        canvas = torch.ones(1, 1)
        hard = camp_posterior(prior, evidence, canvas, lam=2.0, prior_floor=0.0)
        floored = camp_posterior(prior, evidence, canvas, lam=2.0, prior_floor=0.2)
        self.assertLess(hard.item(), 0.01)
        self.assertGreater(floored.item(), 0.5)

    def test_prior_floor_validation(self):
        prior = torch.full((1, 1), 0.5)
        evidence = torch.zeros(1, 1)
        canvas = torch.ones(1, 1)
        with self.assertRaises(ValueError):
            camp_posterior(prior, evidence, canvas, lam=1.0, prior_floor=0.5)

    def test_canvas_blocks_attention(self):
        prior = torch.tensor([[0.05, 0.05]])
        evidence = torch.ones_like(prior)
        canvas = torch.tensor([[1.0, 0.0]])
        posterior = camp_posterior(prior, evidence, canvas, lam=10.0)
        self.assertGreater(posterior[0, 0].item(), 0.0)
        self.assertEqual(posterior[0, 1].item(), 0.0)

    def test_aggregate_attention_is_causal_and_normalized(self):
        # Two past-scale maps at 2x2; both are resized to 4x4.
        history = [
            torch.full((1, 1, 2, 2), 0.5),
            torch.full((1, 1, 2, 2), 1.0),
        ]
        canvas = torch.ones(1, 16)
        evidence = aggregate_attention(history, 4, 4, canvas, 'mean')
        self.assertAlmostEqual(evidence.max().item(), 1.0, places=6)
        self.assertAlmostEqual(evidence.min().item(), 1.0, places=6)
        self.assertEqual(aggregate_attention([], 4, 4, canvas).sum().item(), 0.0)

    def test_aggregate_attention_respects_canvas(self):
        history = [torch.ones(1, 1, 2, 2)]
        canvas = torch.zeros(1, 4)
        canvas[0, 0] = 1.0
        evidence = aggregate_attention(history, 2, 2, canvas, 'last')
        self.assertEqual(evidence[0, 1:].sum().item(), 0.0)
        self.assertAlmostEqual(evidence[0, 0].item(), 1.0, places=6)

    def test_lambda_schedule(self):
        self.assertEqual(camp_lambda_at(0, 13, 2.0, 2), 0.0)
        self.assertEqual(camp_lambda_at(1, 13, 2.0, 2), 0.0)
        self.assertAlmostEqual(camp_lambda_at(12, 13, 2.0, 2), 2.0, places=6)
        values = [camp_lambda_at(i, 13, 2.0, 2) for i in range(13)]
        self.assertEqual(values, sorted(values))

    def test_lambda_reaches_full_after_probe(self):
        # Probe at scale 3; evidence should be at full weight from scale 4.
        self.assertEqual(camp_lambda_at(2, 13, 2.0, 2, full_scale=4), 0.0)
        self.assertAlmostEqual(camp_lambda_at(3, 13, 2.0, 2, full_scale=4), 1.0, places=6)
        self.assertAlmostEqual(camp_lambda_at(4, 13, 2.0, 2, full_scale=4), 2.0, places=6)
        self.assertAlmostEqual(camp_lambda_at(12, 13, 2.0, 2, full_scale=4), 2.0, places=6)

    def test_posterior_range(self):
        prior = torch.rand(1, 64).clamp(1e-4, 1 - 1e-4)
        evidence = torch.rand(1, 64)
        canvas = torch.ones(1, 64)
        posterior = camp_posterior(prior, evidence, canvas, lam=5.0)
        self.assertTrue(torch.all(posterior >= 0))
        self.assertTrue(torch.all(posterior <= 1))


if __name__ == '__main__':
    unittest.main(verbosity=2)
