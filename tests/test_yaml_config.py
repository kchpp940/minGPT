"""
Unit tests for YAML config loading functionality in CfgNode.
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.modules['torch'] = mock.MagicMock()
sys.modules['numpy'] = mock.MagicMock()

from mingpt.utils import CfgNode as CN, parse_config_args, load_config


def make_default_config():
    """Create a nested CfgNode structure for testing."""
    C = CN()

    C.system = CN()
    C.system.seed = 3407
    C.system.work_dir = './out/default'

    C.data = CN()
    C.data.ndigit = 2
    C.data.block_size = 128

    C.model = CN()
    C.model.model_type = 'gpt-nano'
    C.model.embd_pdrop = 0.1

    C.trainer = CN()
    C.trainer.batch_size = 64
    C.trainer.learning_rate = 3e-4
    C.trainer.max_iters = None

    return C


class TestMergeFromYaml(unittest.TestCase):

    def test_basic_yaml_merge(self):
        """Test that YAML values correctly override defaults."""
        config = make_default_config()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {
                    'seed': 42,
                    'work_dir': './out/test'
                },
                'data': {
                    'ndigit': 3
                },
                'trainer': {
                    'learning_rate': 0.001,
                    'batch_size': 128,
                    'max_iters': 100
                }
            }, f)
            yaml_path = f.name

        try:
            config.merge_from_yaml(yaml_path)

            self.assertEqual(config.system.seed, 42)
            self.assertEqual(config.system.work_dir, './out/test')
            self.assertEqual(config.data.ndigit, 3)
            self.assertEqual(config.trainer.learning_rate, 0.001)
            self.assertEqual(config.trainer.batch_size, 128)
            self.assertEqual(config.trainer.max_iters, 100)

            self.assertEqual(config.model.model_type, 'gpt-nano')
            self.assertEqual(config.data.block_size, 128)
        finally:
            os.unlink(yaml_path)

    def test_unknown_nested_key_raises(self):
        """Test that unknown keys in nested sections raise ValueError."""
        config = make_default_config()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {
                    'seed': 42,
                    'unknown_param': 'value'
                }
            }, f)
            yaml_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                config.merge_from_yaml(yaml_path)
            self.assertIn('unknown_param', str(ctx.exception))
            self.assertIn('system.unknown_param', str(ctx.exception))
        finally:
            os.unlink(yaml_path)

    def test_unknown_top_level_key_raises(self):
        """Test that unknown top-level keys raise ValueError."""
        config = make_default_config()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {'seed': 42},
                'unknown_section': {'param': 'value'}
            }, f)
            yaml_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                config.merge_from_yaml(yaml_path)
            self.assertIn('unknown_section', str(ctx.exception))
        finally:
            os.unlink(yaml_path)

    def test_type_mismatch_raises(self):
        """Test that assigning a non-dict to a CfgNode raises ValueError."""
        config = make_default_config()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({'system': 42}, f)
            yaml_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                config.merge_from_yaml(yaml_path)
            self.assertIn('Expected a dict', str(ctx.exception))
        finally:
            os.unlink(yaml_path)

    def test_empty_yaml_is_noop(self):
        """Test that an empty YAML file does not change the config."""
        config = make_default_config()
        original = config.to_dict()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write('')
            yaml_path = f.name

        try:
            config.merge_from_yaml(yaml_path)
            self.assertEqual(config.to_dict(), original)
        finally:
            os.unlink(yaml_path)

    def test_null_yaml_is_noop(self):
        """Test that a YAML file with only null/None is a no-op."""
        config = make_default_config()
        original = config.to_dict()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write('null\n')
            yaml_path = f.name

        try:
            config.merge_from_yaml(yaml_path)
            self.assertEqual(config.to_dict(), original)
        finally:
            os.unlink(yaml_path)

    def test_cli_overrides_yaml_priority(self):
        """Test command line args take precedence over YAML values."""
        config = make_default_config()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {
                    'seed': 42,
                    'work_dir': './out/from_yaml'
                },
                'trainer': {
                    'learning_rate': 0.001,
                    'batch_size': 128
                }
            }, f)
            yaml_path = f.name

        try:
            config.merge_from_yaml(yaml_path)
            config.merge_from_args([
                '--trainer.batch_size=256',
                '--system.seed=12345'
            ])

            self.assertEqual(config.system.seed, 12345)
            self.assertEqual(config.system.work_dir, './out/from_yaml')
            self.assertEqual(config.trainer.learning_rate, 0.001)
            self.assertEqual(config.trainer.batch_size, 256)
        finally:
            os.unlink(yaml_path)

    def test_partial_yaml_merge(self):
        """Test that only specified keys are updated, others remain default."""
        config = make_default_config()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'trainer': {
                    'max_iters': 500
                }
            }, f)
            yaml_path = f.name

        try:
            config.merge_from_yaml(yaml_path)

            self.assertEqual(config.trainer.max_iters, 500)
            self.assertEqual(config.system.seed, 3407)
            self.assertEqual(config.data.ndigit, 2)
            self.assertEqual(config.model.model_type, 'gpt-nano')
        finally:
            os.unlink(yaml_path)

    def test_yaml_with_numeric_types(self):
        """Test YAML numeric types are preserved correctly."""
        config = make_default_config()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'trainer': {
                    'batch_size': 256,
                    'learning_rate': 1e-3,
                    'max_iters': 999
                }
            }, f)
            yaml_path = f.name

        try:
            config.merge_from_yaml(yaml_path)

            self.assertEqual(config.trainer.batch_size, 256)
            self.assertIsInstance(config.trainer.batch_size, int)
            self.assertEqual(config.trainer.learning_rate, 0.001)
            self.assertIsInstance(config.trainer.learning_rate, float)
            self.assertEqual(config.trainer.max_iters, 999)
        finally:
            os.unlink(yaml_path)

    def test_str_output_reflects_merged_values(self):
        """Test that __str__ output shows the merged config values."""
        config = make_default_config()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {'seed': 999},
                'trainer': {'batch_size': 512}
            }, f)
            yaml_path = f.name

        try:
            config.merge_from_yaml(yaml_path)
            output = str(config)

            self.assertIn('seed: 999', output)
            self.assertIn('batch_size: 512', output)
            self.assertIn('ndigit: 2', output)
        finally:
            os.unlink(yaml_path)


class TestParseConfigArgs(unittest.TestCase):

    def test_no_config(self):
        """Test with no --config argument."""
        yaml_path, other = parse_config_args(['--trainer.batch_size=128', '--system.seed=42'])
        self.assertIsNone(yaml_path)
        self.assertEqual(other, ['--trainer.batch_size=128', '--system.seed=42'])

    def test_config_equals_form(self):
        """Test --config=path form."""
        yaml_path, other = parse_config_args(['--config=exp.yaml', '--trainer.batch_size=128'])
        self.assertEqual(yaml_path, 'exp.yaml')
        self.assertEqual(other, ['--trainer.batch_size=128'])

    def test_config_space_form(self):
        """Test --config path form."""
        yaml_path, other = parse_config_args(['--config', 'exp.yaml', '--trainer.batch_size=128'])
        self.assertEqual(yaml_path, 'exp.yaml')
        self.assertEqual(other, ['--trainer.batch_size=128'])

    def test_config_space_form_last_arg(self):
        """Test --config path with config at the end."""
        yaml_path, other = parse_config_args(['--trainer.batch_size=128', '--config', 'exp.yaml'])
        self.assertEqual(yaml_path, 'exp.yaml')
        self.assertEqual(other, ['--trainer.batch_size=128'])

    def test_config_only(self):
        """Test only --config=path, no other args."""
        yaml_path, other = parse_config_args(['--config=exp.yaml'])
        self.assertEqual(yaml_path, 'exp.yaml')
        self.assertEqual(other, [])

    def test_config_space_only(self):
        """Test only --config path, no other args."""
        yaml_path, other = parse_config_args(['--config', 'exp.yaml'])
        self.assertEqual(yaml_path, 'exp.yaml')
        self.assertEqual(other, [])

    def test_duplicate_config_equals_raises(self):
        """Test duplicate --config= raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            parse_config_args(['--config=a.yaml', '--config=b.yaml'])
        self.assertIn('more than once', str(ctx.exception))

    def test_duplicate_config_space_raises(self):
        """Test duplicate --config (space form) raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            parse_config_args(['--config', 'a.yaml', '--config', 'b.yaml'])
        self.assertIn('more than once', str(ctx.exception))

    def test_duplicate_config_mixed_raises(self):
        """Test duplicate --config (mixed forms) raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            parse_config_args(['--config=a.yaml', '--config', 'b.yaml'])
        self.assertIn('more than once', str(ctx.exception))

    def test_config_missing_value_raises(self):
        """Test --config without a path raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            parse_config_args(['--config'])
        self.assertIn('requires a value', str(ctx.exception))

    def test_config_missing_value_with_other_args_raises(self):
        """Test --config at end without path raises ValueError."""
        with self.assertRaises(ValueError) as ctx:
            parse_config_args(['--trainer.batch_size=128', '--config'])
        self.assertIn('requires a value', str(ctx.exception))

    def test_config_path_with_equals(self):
        """Test --config=path with = in path."""
        yaml_path, other = parse_config_args(['--config=exp=debug.yaml'])
        self.assertEqual(yaml_path, 'exp=debug.yaml')
        self.assertEqual(other, [])

    def test_empty_args(self):
        """Test with no arguments at all."""
        yaml_path, other = parse_config_args([])
        self.assertIsNone(yaml_path)
        self.assertEqual(other, [])


class TestLoadConfig(unittest.TestCase):

    def test_no_args(self):
        """Test load_config with no arguments."""
        config = load_config(make_default_config, [])
        self.assertEqual(config.system.seed, 3407)
        self.assertEqual(config.trainer.batch_size, 64)

    def test_cli_only(self):
        """Test load_config with only CLI overrides."""
        config = load_config(make_default_config, [
            '--trainer.batch_size=256',
            '--system.seed=999'
        ])
        self.assertEqual(config.system.seed, 999)
        self.assertEqual(config.trainer.batch_size, 256)
        self.assertEqual(config.data.ndigit, 2)

    def test_yaml_only_equals_form(self):
        """Test load_config with only YAML (--config=path form)."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {'seed': 42},
                'trainer': {'batch_size': 128}
            }, f)
            yaml_path = f.name

        try:
            config = load_config(make_default_config, [f'--config={yaml_path}'])
            self.assertEqual(config.system.seed, 42)
            self.assertEqual(config.trainer.batch_size, 128)
            self.assertEqual(config.data.ndigit, 2)
        finally:
            os.unlink(yaml_path)

    def test_yaml_only_space_form(self):
        """Test load_config with only YAML (--config path form)."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {'seed': 42},
                'trainer': {'batch_size': 128}
            }, f)
            yaml_path = f.name

        try:
            config = load_config(make_default_config, ['--config', yaml_path])
            self.assertEqual(config.system.seed, 42)
            self.assertEqual(config.trainer.batch_size, 128)
        finally:
            os.unlink(yaml_path)

    def test_yaml_with_cli_override(self):
        """Test that CLI overrides take precedence over YAML."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {'seed': 42, 'work_dir': './out/yaml'},
                'trainer': {'batch_size': 128, 'learning_rate': 0.001}
            }, f)
            yaml_path = f.name

        try:
            config = load_config(make_default_config, [
                f'--config={yaml_path}',
                '--trainer.batch_size=256',
                '--system.seed=999'
            ])
            self.assertEqual(config.system.seed, 999)
            self.assertEqual(config.system.work_dir, './out/yaml')
            self.assertEqual(config.trainer.batch_size, 256)
            self.assertEqual(config.trainer.learning_rate, 0.001)
        finally:
            os.unlink(yaml_path)

    def test_duplicate_config_raises(self):
        """Test duplicate --config raises ValueError."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({}, f)
            yaml_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                load_config(make_default_config, [
                    f'--config={yaml_path}',
                    '--config', yaml_path
                ])
            self.assertIn('more than once', str(ctx.exception))
        finally:
            os.unlink(yaml_path)

    def test_unknown_yaml_key_raises(self):
        """Test unknown key in YAML raises ValueError."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({'unknown_key': 42}, f)
            yaml_path = f.name

        try:
            with self.assertRaises(ValueError) as ctx:
                load_config(make_default_config, [f'--config={yaml_path}'])
            self.assertIn('unknown_key', str(ctx.exception))
        finally:
            os.unlink(yaml_path)

    def test_config_prints_merged_values(self):
        """Test that print(config) in load_config reflects merged values."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump({
                'system': {'seed': 123},
                'trainer': {'batch_size': 512}
            }, f)
            yaml_path = f.name

        try:
            with mock.patch('builtins.print') as mock_print:
                config = load_config(make_default_config, [
                    f'--config={yaml_path}',
                    '--trainer.batch_size=1024'
                ])

            output = ''.join(str(call[0][0]) for call in mock_print.call_args_list)
            self.assertIn('seed: 123', output)
            self.assertIn('batch_size: 1024', output)
            self.assertIn('ndigit: 2', output)
            self.assertEqual(config.trainer.batch_size, 1024)
        finally:
            os.unlink(yaml_path)

    def test_get_config_fn_called_once(self):
        """Test that get_config_fn is called exactly once."""
        mock_fn = mock.MagicMock(side_effect=make_default_config)
        load_config(mock_fn, [])
        self.assertEqual(mock_fn.call_count, 1)


if __name__ == '__main__':
    unittest.main()
