"""
Test parameter validation for GPT.generate() method.
All validation is centralized in validate_generation_params() in mingpt/utils.py.
"""

import unittest
import torch
from mingpt.model import GPT
from mingpt.utils import CfgNode as CN, validate_generation_params


class TestValidateGenerationParams(unittest.TestCase):
    """Unit tests for the shared validate_generation_params function."""

    def test_temperature_zero(self):
        with self.assertRaises(ValueError) as ctx:
            validate_generation_params(temperature=0.0)
        self.assertIn('temperature', str(ctx.exception))
        self.assertIn('0.0', str(ctx.exception))

    def test_temperature_negative(self):
        with self.assertRaises(ValueError) as ctx:
            validate_generation_params(temperature=-0.5)
        self.assertIn('temperature', str(ctx.exception))
        self.assertIn('-0.5', str(ctx.exception))

    def test_temperature_positive(self):
        validate_generation_params(temperature=0.5)
        validate_generation_params(temperature=1.0)
        validate_generation_params(temperature=2.0)

    def test_top_k_zero(self):
        with self.assertRaises(ValueError) as ctx:
            validate_generation_params(temperature=1.0, top_k=0)
        self.assertIn('top_k', str(ctx.exception))
        self.assertIn('0', str(ctx.exception))

    def test_top_k_negative(self):
        with self.assertRaises(ValueError) as ctx:
            validate_generation_params(temperature=1.0, top_k=-5)
        self.assertIn('top_k', str(ctx.exception))
        self.assertIn('-5', str(ctx.exception))

    def test_top_k_none(self):
        validate_generation_params(temperature=1.0, top_k=None)
        validate_generation_params(temperature=1.0)

    def test_top_k_exceeds_vocab(self):
        with self.assertRaises(ValueError) as ctx:
            validate_generation_params(temperature=1.0, top_k=11, vocab_size=10)
        self.assertIn('top_k', str(ctx.exception))
        self.assertIn('11', str(ctx.exception))
        self.assertIn('10', str(ctx.exception))

    def test_top_k_equal_vocab(self):
        validate_generation_params(temperature=1.0, top_k=10, vocab_size=10)

    def test_top_k_valid(self):
        validate_generation_params(temperature=1.0, top_k=5, vocab_size=10)

    def test_top_k_no_vocab_check(self):
        validate_generation_params(temperature=1.0, top_k=100)


class TestGenerateIntegration(unittest.TestCase):
    """Integration tests to verify GPT.generate() uses the shared validation."""

    def setUp(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.vocab_size = 10
        self.block_size = 20

        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = self.vocab_size
        config.block_size = self.block_size
        self.model = GPT(config).to(self.device)
        self.model.eval()

        self.x = torch.zeros((1, 5), dtype=torch.long).to(self.device)

    def test_generate_temperature_zero(self):
        with self.assertRaises(ValueError) as ctx:
            self.model.generate(self.x, max_new_tokens=5, temperature=0.0)
        self.assertIn('temperature', str(ctx.exception))
        self.assertIn('0.0', str(ctx.exception))

    def test_generate_top_k_exceeds_vocab(self):
        with self.assertRaises(ValueError) as ctx:
            self.model.generate(self.x, max_new_tokens=5, top_k=self.vocab_size + 1)
        self.assertIn('top_k', str(ctx.exception))
        self.assertIn(str(self.vocab_size + 1), str(ctx.exception))
        self.assertIn(str(self.vocab_size), str(ctx.exception))

    def test_generate_valid_params(self):
        y = self.model.generate(self.x, max_new_tokens=5, temperature=0.8, top_k=5)
        self.assertEqual(y.shape, (1, 10))


if __name__ == '__main__':
    unittest.main()
