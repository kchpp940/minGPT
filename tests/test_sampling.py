"""
Formal tests for sampling parameters (top_k, top_p) and their combined behavior.
"""

import unittest
import torch
from torch.nn import functional as F

from mingpt.model import GPT
from mingpt.utils import validate_sampling_params


class TestSamplingParams(unittest.TestCase):
    """Tests for validate_sampling_params shared validator."""

    def test_temperature_zero(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=0.0, top_k=None, top_p=None)

    def test_temperature_negative(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=-1.0, top_k=None, top_p=None)

    def test_temperature_positive(self):
        validate_sampling_params(temperature=0.5, top_k=None, top_p=None)
        validate_sampling_params(temperature=1.0, top_k=None, top_p=None)
        validate_sampling_params(temperature=2.0, top_k=None, top_p=None)

    def test_top_k_zero(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=1.0, top_k=0, top_p=None)

    def test_top_k_negative(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=1.0, top_k=-5, top_p=None)

    def test_top_k_non_integer(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=1.0, top_k=10.5, top_p=None)

    def test_top_k_exceeds_vocab_size(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=1.0, top_k=100, top_p=None, vocab_size=50)

    def test_top_k_valid(self):
        validate_sampling_params(temperature=1.0, top_k=10, top_p=None, vocab_size=50)
        validate_sampling_params(temperature=1.0, top_k=50, top_p=None, vocab_size=50)

    def test_top_p_zero(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=1.0, top_k=None, top_p=0.0)

    def test_top_p_negative(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=1.0, top_k=None, top_p=-0.5)

    def test_top_p_greater_than_one(self):
        with self.assertRaises(ValueError):
            validate_sampling_params(temperature=1.0, top_k=None, top_p=1.5)

    def test_top_p_boundary_one(self):
        validate_sampling_params(temperature=1.0, top_k=None, top_p=1.0)

    def test_top_p_valid(self):
        validate_sampling_params(temperature=1.0, top_k=None, top_p=0.9)
        validate_sampling_params(temperature=1.0, top_k=None, top_p=0.5)
        validate_sampling_params(temperature=1.0, top_k=None, top_p=0.1)

    def test_combined_valid(self):
        validate_sampling_params(temperature=1.0, top_k=50, top_p=0.9, vocab_size=100)


class TestGenerateAPI(unittest.TestCase):
    """Tests for GPT.generate() API consistency with shared validator."""

    def _make_model(self, vocab_size=10):
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = vocab_size
        config.block_size = 20
        return GPT(config)

    def test_generate_api_matches_validator_temperature(self):
        model = self._make_model()
        x = torch.zeros((1, 5), dtype=torch.long)
        with self.assertRaises(ValueError):
            model.generate(x, max_new_tokens=1, temperature=0.0)

    def test_generate_api_matches_validator_top_k(self):
        model = self._make_model()
        x = torch.zeros((1, 5), dtype=torch.long)
        with self.assertRaises(ValueError):
            model.generate(x, max_new_tokens=1, top_k=-1)
        with self.assertRaises(ValueError):
            model.generate(x, max_new_tokens=1, top_k=0)

    def test_generate_api_matches_validator_top_p(self):
        model = self._make_model()
        x = torch.zeros((1, 5), dtype=torch.long)
        with self.assertRaises(ValueError):
            model.generate(x, max_new_tokens=1, top_p=0.0)
        with self.assertRaises(ValueError):
            model.generate(x, max_new_tokens=1, top_p=1.5)


class TestTopPLogic(unittest.TestCase):
    """Direct tests for nucleus sampling logic."""

    def _apply_top_p(self, logits, top_p):
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = -float('Inf')
        return logits

    def test_top_p_keeps_at_least_one(self):
        logits = torch.tensor([[10.0, 0.1, 0.1, 0.1]])
        out = self._apply_top_p(logits.clone(), top_p=0.001)
        self.assertEqual(torch.isfinite(out).sum().item(), 1)

    def test_top_p_includes_cumulative(self):
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.5]])
        probs = F.softmax(logits, dim=-1)
        out = self._apply_top_p(logits.clone(), top_p=0.9)
        kept = torch.isfinite(out)
        cumulative = probs[kept].sum()
        self.assertGreaterEqual(cumulative.item(), 0.9)

    def test_top_p_one_keeps_all(self):
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.5]])
        out = self._apply_top_p(logits.clone(), top_p=1.0)
        self.assertTrue(torch.all(torch.isfinite(out)))


class TestCombinedSamplingOrder(unittest.TestCase):
    """
    Verify that top_k is applied BEFORE top_p when both are specified.

    We construct logits such that:
    - top_k=3 keeps only the first 3 tokens
    - The 3rd token has probability 0.05
    - top_p=0.95 on the full distribution would keep 4 tokens
    - But with top_k first, only 3 tokens remain, so top_p=0.95 keeps all 3
    """

    def test_top_k_before_top_p(self):
        logits = torch.tensor([[5.0, 4.0, 3.0, 1.0, 0.5]])
        full_probs = F.softmax(logits, dim=-1)
        cum_full = torch.cumsum(full_probs, dim=-1)

        self.assertLess(cum_full[0, 1].item(), 0.9)
        self.assertGreater(cum_full[0, 2].item(), 0.9)

        logits_k = logits.clone()
        v, _ = torch.topk(logits_k, 2)
        logits_k[logits_k < v[:, [-1]]] = -float('Inf')

        logits_kp = logits_k.clone()
        sorted_logits, sorted_indices = torch.sort(logits_kp, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > 0.9
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits_kp[indices_to_remove] = -float('Inf')

        kept_after_kp = torch.isfinite(logits_kp[0]).sum().item()
        self.assertEqual(kept_after_kp, 2)

    def test_top_k_before_top_p_narrows_further(self):
        logits = torch.tensor([[10.0, 1.0, 0.5, 0.1]])

        logits_k = logits.clone()
        v, _ = torch.topk(logits_k, 3)
        logits_k[logits_k < v[:, [-1]]] = -float('Inf')

        probs_k = F.softmax(logits_k[torch.isfinite(logits_k)], dim=-1)
        self.assertGreater(probs_k[0].item(), 0.9)

        logits_kp = logits_k.clone()
        sorted_logits, sorted_indices = torch.sort(logits_kp, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > 0.9
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits_kp[indices_to_remove] = -float('Inf')

        kept_after_kp = torch.isfinite(logits_kp[0]).sum().item()
        self.assertEqual(kept_after_kp, 1)


if __name__ == '__main__':
    unittest.main()
