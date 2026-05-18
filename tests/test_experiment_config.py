"""
Verify that adder and chargpt project entries produce consistent
default configuration fields through the shared experiment module.
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from mingpt.experiment import build_config
from mingpt.utils import CfgNode as CN


class MockDataConfig:
    @staticmethod
    def get_default_config():
        C = CN()
        C.mock_param = 42
        return C


class TestExperimentConfigConsistency(unittest.TestCase):

    def test_base_config_structure(self):
        """All configs built by build_config should have the same top-level sections."""
        config1 = build_config(
            work_dir='./out/test1',
            data_config=MockDataConfig.get_default_config(),
            model_type='gpt-nano',
            learning_rate=5e-4,
        )
        config2 = build_config(
            work_dir='./out/test2',
            data_config=MockDataConfig.get_default_config(),
            model_type='gpt-mini',
            learning_rate=5e-4,
        )

        for section in ['system', 'data', 'model', 'trainer']:
            self.assertTrue(hasattr(config1, section), f"config1 missing section: {section}")
            self.assertTrue(hasattr(config2, section), f"config2 missing section: {section}")

    def test_system_defaults_consistent(self):
        """System section defaults should be consistent across all projects."""
        config = build_config(
            work_dir='./out/test',
            data_config=MockDataConfig.get_default_config(),
        )
        self.assertEqual(config.system.seed, 3407)
        self.assertEqual(config.system.work_dir, './out/test')

    def test_trainer_defaults_consistent(self):
        """Trainer section should inherit all defaults from Trainer.get_default_config()."""
        from mingpt.trainer import Trainer

        config = build_config(
            work_dir='./out/test',
            data_config=MockDataConfig.get_default_config(),
        )
        trainer_defaults = Trainer.get_default_config()

        for key in ['device', 'num_workers', 'max_iters', 'batch_size',
                    'betas', 'weight_decay', 'grad_norm_clip',
                    'gradient_accumulation_steps']:
            self.assertEqual(
                getattr(config.trainer, key),
                getattr(trainer_defaults, key),
                f"trainer.{key} mismatch: {getattr(config.trainer, key)} vs {getattr(trainer_defaults, key)}"
            )

    def test_learning_rate_override(self):
        """Learning rate override should work correctly."""
        config = build_config(
            work_dir='./out/test',
            data_config=MockDataConfig.get_default_config(),
            learning_rate=1e-3,
        )
        self.assertEqual(config.trainer.learning_rate, 1e-3)

    def test_model_type_override(self):
        """Model type override should work correctly."""
        config = build_config(
            work_dir='./out/test',
            data_config=MockDataConfig.get_default_config(),
            model_type='gpt-nano',
        )
        self.assertEqual(config.model.model_type, 'gpt-nano')

    def test_seed_override(self):
        """Seed override should work correctly."""
        config = build_config(
            work_dir='./out/test',
            data_config=MockDataConfig.get_default_config(),
            seed=1234,
        )
        self.assertEqual(config.system.seed, 1234)

    def test_data_config_passthrough(self):
        """Data config should be passed through unchanged."""
        data_cfg = MockDataConfig.get_default_config()
        config = build_config(
            work_dir='./out/test',
            data_config=data_cfg,
        )
        self.assertEqual(config.data.mock_param, 42)


if __name__ == '__main__':
    unittest.main()
