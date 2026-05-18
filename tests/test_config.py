"""
配置模块测试用例：验证 ConfigLoader、load_config 和 CfgNode 兼容接口
"""

import unittest
import tempfile
import os
from mingpt.utils import CfgNode as CN
from mingpt.config import (
    ConfigLoader, load_config, ConfigError,
    set_nested_attr, merge_config_dict, merge_cli_args, validate_config,
    format_config_error
)


def get_test_config():
    """测试用的默认配置"""
    C = CN()
    C.system = CN()
    C.system.seed = 3407
    C.system.work_dir = './out/test'
    C.trainer = CN()
    C.trainer.learning_rate = 5e-4
    C.trainer.batch_size = 32
    C.model = CN()
    C.model.n_layer = 6
    C.model.n_head = 8
    return C


class TestPublicHelpers(unittest.TestCase):
    """公共 helper 函数单元测试"""

    def test_set_nested_attr_single(self):
        """测试 set_nested_attr 单层级属性设置"""
        config = get_test_config()
        set_nested_attr(config, 'system.seed', 9999, source="TEST")
        self.assertEqual(config.system.seed, 9999)

    def test_set_nested_attr_deep(self):
        """测试 set_nested_attr 多层级属性设置"""
        config = get_test_config()
        set_nested_attr(config, 'trainer.batch_size', 128, source="TEST")
        self.assertEqual(config.trainer.batch_size, 128)

    def test_set_nested_attr_type_conversion(self):
        """测试 set_nested_attr 自动类型转换"""
        config = get_test_config()
        set_nested_attr(config, 'trainer.batch_size', '64', source="TEST")
        self.assertEqual(config.trainer.batch_size, 64)
        self.assertIsInstance(config.trainer.batch_size, int)

    def test_set_nested_attr_invalid_key(self):
        """测试 set_nested_attr 无效键抛出 ConfigError"""
        config = get_test_config()
        with self.assertRaises(ConfigError):
            set_nested_attr(config, 'invalid.key', 'value', source="TEST")

    def test_set_nested_attr_type_mismatch(self):
        """测试 set_nested_attr 类型不匹配抛出 ConfigError"""
        config = get_test_config()
        with self.assertRaises(ConfigError):
            set_nested_attr(config, 'system.seed', 'not_a_number', source="TEST")

    def test_merge_config_dict_basic(self):
        """测试 merge_config_dict 基础合并"""
        config = get_test_config()
        merge_config_dict(config, {
            'system': {'seed': 8888},
            'trainer': {'batch_size': 256}
        }, source="TEST")
        self.assertEqual(config.system.seed, 8888)
        self.assertEqual(config.trainer.batch_size, 256)

    def test_merge_config_dict_flat(self):
        """测试 merge_config_dict 扁平字典合并"""
        config = get_test_config()
        merge_config_dict(config, {
            'system.seed': 7777,
            'trainer.batch_size': 512
        }, source="TEST")
        self.assertEqual(config.system.seed, 7777)
        self.assertEqual(config.trainer.batch_size, 512)

    def test_merge_cli_args(self):
        """测试 merge_cli_args 函数"""
        config = get_test_config()
        merge_cli_args(config, [
            '--trainer.batch_size=128',
            '--system.seed=5678'
        ])
        self.assertEqual(config.trainer.batch_size, 128)
        self.assertEqual(config.system.seed, 5678)

    def test_merge_cli_args_invalid_format(self):
        """测试 merge_cli_args 无效格式抛出 ConfigError"""
        config = get_test_config()
        with self.assertRaises(ConfigError):
            merge_cli_args(config, ['invalid-arg'])

    def test_validate_config_valid(self):
        """测试 validate_config 有效配置通过"""
        config = get_test_config()
        validate_config(config)

    def test_validate_config_invalid(self):
        """测试 validate_config 无效配置抛出 ConfigError"""
        config = get_test_config()
        config.trainer.batch_size = 0
        with self.assertRaises(ConfigError):
            validate_config(config)

    def test_yaml_and_cli_same_validation(self):
        """测试 YAML 和 CLI 使用同一套校验逻辑"""
        config1 = get_test_config()
        config2 = get_test_config()

        with self.assertRaises(ConfigError) as ctx1:
            set_nested_attr(config1, 'invalid.key', 'value', source="YAML")

        with self.assertRaises(ConfigError) as ctx2:
            merge_cli_args(config2, ['--invalid.key=value'])

        self.assertIn('不是一个有效的配置键', str(ctx1.exception))
        self.assertIn('不是一个有效的配置键', str(ctx2.exception))

    def test_format_config_error(self):
        """测试 format_config_error 统一格式化"""
        error = ConfigError("测试错误信息")
        formatted = format_config_error(error)
        self.assertEqual(formatted, "配置错误: 测试错误信息")

    def test_load_config_raises_structured_error(self):
        """测试 load_config 抛出结构化 ConfigError，不自行处理"""
        loader = ConfigLoader(get_test_config)
        with self.assertRaises(ConfigError):
            loader.load(cli_args=['--invalid.key=value'])


class TestConfigLoader(unittest.TestCase):
    """ConfigLoader 单元测试"""

    def test_default_config(self):
        """测试加载默认配置"""
        config = load_config(get_test_config)
        self.assertEqual(config.system.seed, 3407)
        self.assertEqual(config.trainer.batch_size, 32)
        self.assertEqual(config.model.n_layer, 6)

    def test_cli_override_single(self):
        """测试单个 CLI 参数覆盖"""
        config = load_config(get_test_config, cli_args=['--trainer.batch_size=64'])
        self.assertEqual(config.trainer.batch_size, 64)

    def test_cli_override_multiple(self):
        """测试多个 CLI 参数覆盖"""
        config = load_config(get_test_config, cli_args=[
            '--trainer.batch_size=128',
            '--system.seed=1234',
            '--model.n_layer=12'
        ])
        self.assertEqual(config.trainer.batch_size, 128)
        self.assertEqual(config.system.seed, 1234)
        self.assertEqual(config.model.n_layer, 12)

    def test_cli_override_float(self):
        """测试 CLI 浮点参数覆盖"""
        config = load_config(get_test_config, cli_args=['--trainer.learning_rate=0.001'])
        self.assertEqual(config.trainer.learning_rate, 0.001)

    def test_invalid_key_error(self):
        """测试无效配置键抛出 ConfigError"""
        loader = ConfigLoader(get_test_config)
        with self.assertRaises(ConfigError) as ctx:
            loader.load(cli_args=['--invalid.key=value'])
        self.assertIn('不是一个有效的配置键', str(ctx.exception))

    def test_invalid_arg_format_error(self):
        """测试无效参数格式抛出 ConfigError"""
        loader = ConfigLoader(get_test_config)
        with self.assertRaises(ConfigError) as ctx:
            loader.load(cli_args=['invalid-arg'])
        self.assertIn('无效的命令行参数格式', str(ctx.exception))

    def test_type_mismatch_error(self):
        """测试类型不匹配抛出 ConfigError"""
        loader = ConfigLoader(get_test_config)
        with self.assertRaises(ConfigError) as ctx:
            loader.load(cli_args=['--system.seed=not_a_number'])
        self.assertIn('类型不匹配', str(ctx.exception))

    def test_validation_work_dir_empty(self):
        """测试校验：空的 work_dir 抛出 ConfigError"""
        with self.assertRaises(ConfigError) as ctx:
            config = get_test_config()
            config.system.work_dir = ''
            validate_config(config)
        self.assertIn('work_dir', str(ctx.exception))

    def test_validation_learning_rate_negative(self):
        """测试校验：负学习率抛出 ConfigError"""
        with self.assertRaises(ConfigError) as ctx:
            config = get_test_config()
            config.trainer.learning_rate = -0.001
            validate_config(config)
        self.assertIn('learning_rate', str(ctx.exception))

    def test_validation_batch_size_zero(self):
        """测试校验：零 batch_size 抛出 ConfigError"""
        with self.assertRaises(ConfigError) as ctx:
            config = get_test_config()
            config.trainer.batch_size = 0
            validate_config(config)
        self.assertIn('batch_size', str(ctx.exception))

    def test_yaml_merge(self):
        """测试 YAML 文件配置合并"""
        yaml_content = """
system:
  seed: 9999
trainer:
  batch_size: 256
  learning_rate: 0.002
model:
  n_layer: 10
"""
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            yaml_path = f.name

        try:
            config = load_config(get_test_config, yaml_path=yaml_path)
            self.assertEqual(config.system.seed, 9999)
            self.assertEqual(config.trainer.batch_size, 256)
            self.assertEqual(config.trainer.learning_rate, 0.002)
            self.assertEqual(config.model.n_layer, 10)
        finally:
            os.unlink(yaml_path)

    def test_yaml_file_not_found(self):
        """测试 YAML 文件不存在抛出 ConfigError"""
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")

        loader = ConfigLoader(get_test_config)
        with self.assertRaises(ConfigError) as ctx:
            loader.load(yaml_path='/nonexistent/path/config.yaml')
        self.assertIn('不存在', str(ctx.exception))


class TestCfgNodeCompatibility(unittest.TestCase):
    """CfgNode 兼容接口测试"""

    def test_merge_from_args_compatibility(self):
        """测试 merge_from_args 兼容入口"""
        config = get_test_config()
        config.merge_from_args(['--trainer.batch_size=64', '--system.seed=5678'])
        self.assertEqual(config.trainer.batch_size, 64)
        self.assertEqual(config.system.seed, 5678)

    def test_merge_from_args_invalid_key(self):
        """测试 merge_from_args 无效键抛出异常"""
        config = get_test_config()
        with self.assertRaises(ConfigError):
            config.merge_from_args(['--invalid.key=value'])

    def test_merge_from_dict(self):
        """测试 merge_from_dict 基础功能"""
        config = CN()
        config.a = 1
        config.b = 2
        config.merge_from_dict({'b': 3, 'c': 4})
        self.assertEqual(config.a, 1)
        self.assertEqual(config.b, 3)
        self.assertEqual(config.c, 4)

    def test_to_dict(self):
        """测试 to_dict 转换"""
        config = get_test_config()
        config_dict = config.to_dict()
        self.assertIsInstance(config_dict, dict)
        self.assertEqual(config_dict['system']['seed'], 3407)
        self.assertEqual(config_dict['trainer']['batch_size'], 32)


class TestConfigFlow(unittest.TestCase):
    """完整配置流程集成测试"""

    def test_full_flow_default_only(self):
        """测试仅使用默认配置的完整流程"""
        config = load_config(get_test_config)
        self.assertIsNotNone(config)
        self.assertIsInstance(config, CN)

    def test_full_flow_cli_only(self):
        """测试默认配置 + CLI 覆盖的完整流程"""
        config = load_config(get_test_config, cli_args=['--trainer.batch_size=64'])
        self.assertEqual(config.trainer.batch_size, 64)
        self.assertEqual(config.system.seed, 3407)

    def test_full_flow_yaml_and_cli(self):
        """测试默认配置 + YAML + CLI 覆盖的完整流程（CLI 优先级更高）"""
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML not installed")

        yaml_content = """
trainer:
  batch_size: 128
system:
  seed: 1111
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write(yaml_content)
            yaml_path = f.name

        try:
            config = load_config(
                get_test_config,
                yaml_path=yaml_path,
                cli_args=['--trainer.batch_size=256']
            )
            self.assertEqual(config.trainer.batch_size, 256)
            self.assertEqual(config.system.seed, 1111)
        finally:
            os.unlink(yaml_path)


if __name__ == '__main__':
    unittest.main()
