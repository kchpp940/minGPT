"""
配置加载模块：提供统一的配置加载流程，支持默认配置、YAML 文件、命令行覆盖和字段校验。
"""

import os
import sys
from ast import literal_eval

from .utils import CfgNode


class ConfigError(Exception):
    """配置相关的自定义异常"""
    pass


def set_nested_attr(config, key, value, source=""):
    """
    设置嵌套配置属性，包含键存在性校验和类型转换。

    Args:
        config: 根配置 CfgNode 对象
        key: 点分隔的配置键路径，如 "trainer.batch_size"
        value: 要设置的值
        source: 配置来源标识，用于错误信息（如 "CLI", "YAML"）

    Raises:
        ConfigError: 键不存在或类型不匹配
    """
    keys = key.split('.')
    obj = config

    for k in keys[:-1]:
        if not hasattr(obj, k):
            raise ConfigError(
                f"{source} 配置错误: '{k}' 不是一个有效的配置键\n"
                f"完整路径: {key}"
            )
        obj = getattr(obj, k)

    leaf_key = keys[-1]
    if not hasattr(obj, leaf_key):
        raise ConfigError(
            f"{source} 配置错误: '{leaf_key}' 不是一个有效的配置键\n"
            f"完整路径: {key}"
        )

    current_val = getattr(obj, leaf_key)
    if type(current_val) != type(value) and current_val is not None:
        try:
            value = type(current_val)(value)
        except (TypeError, ValueError):
            raise ConfigError(
                f"{source} 配置类型不匹配: '{key}' 期望类型 {type(current_val).__name__}, "
                f"实际值 '{value}' 类型为 {type(value).__name__}"
            )

    print(f"{source} 覆盖配置: {key} = {value}")
    setattr(obj, leaf_key, value)


def merge_config_dict(config, config_dict, source="dict"):
    """
    从字典合并配置到 CfgNode，支持嵌套结构。

    Args:
        config: 根配置 CfgNode 对象
        config_dict: 要合并的配置字典
        source: 配置来源标识，用于错误信息
    """
    def _merge_sub_dict(sub_config, sub_dict, parent_key):
        for key, value in sub_dict.items():
            full_key = f"{parent_key}.{key}" if parent_key else key
            if isinstance(value, dict) and hasattr(sub_config, key):
                child_config = getattr(sub_config, key)
                if isinstance(child_config, CfgNode):
                    _merge_sub_dict(child_config, value, full_key)
                else:
                    raise ConfigError(f"{source} 配置错误: '{full_key}' 不是一个嵌套配置节点")
            else:
                set_nested_attr(config, full_key, value, source)

    for key, value in config_dict.items():
        if isinstance(value, dict) and hasattr(config, key):
            sub_config = getattr(config, key)
            if isinstance(sub_config, CfgNode):
                _merge_sub_dict(sub_config, value, key)
            else:
                raise ConfigError(f"{source} 配置错误: '{key}' 不是一个嵌套配置节点")
        else:
            set_nested_attr(config, key, value, source)


def merge_cli_args(config, args):
    """
    从命令行参数列表合并配置到 CfgNode。

    Args:
        config: 根配置 CfgNode 对象
        args: 命令行参数列表，如 sys.argv[1:]

    Raises:
        ConfigError: 参数格式无效或键不存在
    """
    for arg in args:
        if not arg.startswith('--'):
            raise ConfigError(
                f"无效的命令行参数格式: {arg}\n"
                f"期望格式: --key=value, 例如: --model.n_layer=10"
            )

        keyval = arg.split('=', 1)
        if len(keyval) != 2:
            raise ConfigError(
                f"无效的命令行参数格式: {arg}\n"
                f"期望格式: --key=value, 例如: --model.n_layer=10"
            )

        key, val_str = keyval
        key = key[2:]

        try:
            val = literal_eval(val_str)
        except (ValueError, SyntaxError):
            val = val_str

        set_nested_attr(config, key, val, source="CLI")


def validate_config(config):
    """
    执行配置字段校验。

    Args:
        config: 根配置 CfgNode 对象

    Raises:
        ConfigError: 校验失败，包含所有错误的详细信息
    """
    errors = []

    if hasattr(config, 'system'):
        if hasattr(config.system, 'work_dir'):
            work_dir = config.system.work_dir
            if not isinstance(work_dir, str) or not work_dir:
                errors.append("system.work_dir 必须是一个非空字符串")

        if hasattr(config.system, 'seed'):
            seed = config.system.seed
            if not isinstance(seed, int) or seed < 0:
                errors.append("system.seed 必须是非负整数")

    if hasattr(config, 'trainer'):
        if hasattr(config.trainer, 'learning_rate'):
            lr = config.trainer.learning_rate
            if not isinstance(lr, (int, float)) or lr <= 0:
                errors.append("trainer.learning_rate 必须是正数")

        if hasattr(config.trainer, 'batch_size'):
            bs = config.trainer.batch_size
            if not isinstance(bs, int) or bs <= 0:
                errors.append("trainer.batch_size 必须是正整数")

    if errors:
        error_msg = "\n".join(f"  - {e}" for e in errors)
        raise ConfigError(f"配置校验失败:\n{error_msg}")


class ConfigLoader:
    """
    配置加载器：负责完整的配置加载流程

    流程顺序：
    1. 加载默认配置 (从 get_config 函数获取)
    2. 从 YAML 文件加载配置覆盖 (可选)
    3. 从命令行参数加载配置覆盖 (可选)
    4. 执行字段校验
    """

    def __init__(self, get_default_config_fn):
        """
        Args:
            get_default_config_fn: 一个返回默认配置 CfgNode 的函数
        """
        self._get_default_config = get_default_config_fn
        self._config = None

    def load(self, yaml_path=None, cli_args=None):
        """
        执行完整的配置加载流程

        Args:
            yaml_path: YAML 配置文件路径 (可选)
            cli_args: 命令行参数列表，如 sys.argv[1:] (可选)

        Returns:
            加载并校验完成的 CfgNode 配置对象
        """
        self._config = self._get_default_config()

        if yaml_path:
            self._merge_from_yaml(yaml_path)

        if cli_args:
            merge_cli_args(self._config, cli_args)

        validate_config(self._config)

        return self._config

    def _merge_from_yaml(self, yaml_path):
        """从 YAML 文件加载配置覆盖"""
        if not os.path.exists(yaml_path):
            raise ConfigError(f"配置文件不存在: {yaml_path}")

        try:
            import yaml
        except ImportError:
            raise ConfigError("需要安装 PyYAML 才能加载 YAML 配置文件: pip install pyyaml")

        try:
            with open(yaml_path, 'r') as f:
                yaml_dict = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigError(f"YAML 文件解析错误: {e}") from e

        if not isinstance(yaml_dict, dict):
            raise ConfigError("YAML 配置文件必须是一个字典")

        merge_config_dict(self._config, yaml_dict, source="YAML")


def format_config_error(error):
    """
    统一格式化配置错误信息，供入口层输出使用。

    Args:
        error: ConfigError 异常对象

    Returns:
        格式化后的错误字符串
    """
    return f"配置错误: {error}"


def load_config(get_default_config_fn, yaml_path=None, cli_args=None):
    """
    便捷函数：创建 ConfigLoader 并加载配置。

    Args:
        get_default_config_fn: 返回默认配置的函数
        yaml_path: YAML 配置文件路径 (可选)
        cli_args: 命令行参数列表 (可选)

    Returns:
        加载完成的 CfgNode 配置对象

    Raises:
        ConfigError: 配置加载或校验失败时抛出，由调用方负责展示
    """
    loader = ConfigLoader(get_default_config_fn)
    return loader.load(yaml_path=yaml_path, cli_args=cli_args)
