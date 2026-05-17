"""
Test CfgNode.merge_from_args() configuration override parsing.
"""

import unittest
import sys
sys.path.insert(0, '..')
from mingpt.utils import CfgNode as CN


def create_test_config():
    C = CN()
    C.system = CN()
    C.system.seed = 3407
    C.system.work_dir = './out/test'
    C.trainer = CN()
    C.trainer.batch_size = 32
    C.trainer.learning_rate = 5e-4
    C.trainer.use_gpu = True
    C.model = CN()
    C.model.n_layer = 10
    C.model.model_type = 'gpt-nano'
    return C


class TestCfgNodeMergeFromArgs(unittest.TestCase):

    def test_valid_integer_override(self):
        C = create_test_config()
        C.merge_from_args(['--trainer.batch_size=64'])
        self.assertEqual(C.trainer.batch_size, 64)

    def test_valid_float_override(self):
        C = create_test_config()
        C.merge_from_args(['--trainer.learning_rate=1e-3'])
        self.assertEqual(C.trainer.learning_rate, 1e-3)

    def test_valid_float_decimal_override(self):
        C = create_test_config()
        C.merge_from_args(['--trainer.learning_rate=0.001'])
        self.assertEqual(C.trainer.learning_rate, 0.001)

    def test_valid_boolean_false_override(self):
        C = create_test_config()
        C.merge_from_args(['--trainer.use_gpu=False'])
        self.assertFalse(C.trainer.use_gpu)

    def test_valid_boolean_true_override(self):
        C = create_test_config()
        C.merge_from_args(['--trainer.use_gpu=True'])
        self.assertTrue(C.trainer.use_gpu)

    def test_valid_string_override(self):
        C = create_test_config()
        C.merge_from_args(['--model.model_type=gpt-mini'])
        self.assertEqual(C.model.model_type, 'gpt-mini')

    def test_valid_path_string_override(self):
        C = create_test_config()
        C.merge_from_args(['--system.work_dir=./out/new'])
        self.assertEqual(C.system.work_dir, './out/new')

    def test_valid_multiple_overrides(self):
        C = create_test_config()
        C.merge_from_args([
            '--trainer.batch_size=64',
            '--model.n_layer=12',
            '--system.seed=42'
        ])
        self.assertEqual(C.trainer.batch_size, 64)
        self.assertEqual(C.model.n_layer, 12)
        self.assertEqual(C.system.seed, 42)

    def test_invalid_format_no_equals(self):
        C = create_test_config()
        with self.assertRaises(ValueError) as ctx:
            C.merge_from_args(['--trainer.batch_size'])
        self.assertIn('not in the expected format', str(ctx.exception))

    def test_invalid_format_no_double_dash(self):
        C = create_test_config()
        with self.assertRaises(ValueError) as ctx:
            C.merge_from_args(['trainer.batch_size=64'])
        self.assertIn('does not start with', str(ctx.exception))

    def test_nonexistent_leaf_attribute(self):
        C = create_test_config()
        with self.assertRaises(ValueError) as ctx:
            C.merge_from_args(['--trainer.nonexistent=42'])
        self.assertIn('does not exist', str(ctx.exception))
        self.assertIn('trainer.nonexistent', str(ctx.exception))

    def test_nonexistent_root_attribute(self):
        C = create_test_config()
        with self.assertRaises(ValueError) as ctx:
            C.merge_from_args(['--nonexistent=42'])
        self.assertIn('does not exist', str(ctx.exception))

    def test_nonexistent_nested_attribute(self):
        C = create_test_config()
        with self.assertRaises(ValueError) as ctx:
            C.merge_from_args(['--nonexistent.batch_size=64'])
        self.assertIn('does not exist', str(ctx.exception))
        self.assertIn('nonexistent', str(ctx.exception))

    def test_nonexistent_deep_nested_attribute(self):
        C = create_test_config()
        with self.assertRaises(ValueError) as ctx:
            C.merge_from_args(['--trainer.foo.bar=42'])
        self.assertIn('does not exist', str(ctx.exception))
        self.assertIn('trainer.foo', str(ctx.exception))

    def test_string_with_special_chars(self):
        C = create_test_config()
        C.merge_from_args(['--model.model_type=hello-world_test.123'])
        self.assertEqual(C.model.model_type, 'hello-world_test.123')


if __name__ == '__main__':
    unittest.main()
