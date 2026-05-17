
import os
import sys
import json
import random
from ast import literal_eval

import yaml
import numpy as np
import torch

# -----------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup_logging(config):
    """ monotonous bookkeeping """
    work_dir = config.system.work_dir
    # create the work directory if it doesn't already exist
    os.makedirs(work_dir, exist_ok=True)
    # log the args (if any)
    with open(os.path.join(work_dir, 'args.txt'), 'w') as f:
        f.write(' '.join(sys.argv))
    # log the config itself
    with open(os.path.join(work_dir, 'config.json'), 'w') as f:
        f.write(json.dumps(config.to_dict(), indent=4))


def parse_config_args(args):
    """
    Parse command line arguments to extract --config and other overrides.

    Supports both '--config=path' and '--config path' forms.
    Rejects duplicate --config and missing path.

    Returns:
        tuple: (yaml_path or None, list of remaining args)

    Raises:
        ValueError: if --config is provided without a path, or if --config
                    is specified more than once.
    """
    yaml_path = None
    other_args = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == '--config':
            if yaml_path is not None:
                raise ValueError("--config specified more than once; only one config file is allowed")
            if i + 1 >= len(args):
                raise ValueError("--config requires a value: --config=path/to/config.yaml or --config path/to/config.yaml")
            yaml_path = args[i + 1]
            i += 2
        elif arg.startswith('--config='):
            if yaml_path is not None:
                raise ValueError("--config specified more than once; only one config file is allowed")
            yaml_path = arg.split('=', 1)[1]
            i += 1
        else:
            other_args.append(arg)
            i += 1
    return yaml_path, other_args


def load_config(get_config_fn, args):
    """
    Full configuration loading workflow: parse args, load YAML if provided,
    apply CLI overrides, and print the final merged config.

    Args:
        get_config_fn: Callable that returns a default CfgNode instance.
        args: List of command line arguments (sys.argv[1:]).

    Returns:
        CfgNode: The fully merged configuration.

    Raises:
        ValueError: If --config is specified incorrectly or YAML contains
                    unknown attributes.
    """
    config = get_config_fn()

    yaml_path, other_args = parse_config_args(args)

    if yaml_path is not None:
        print(f"Loading config from YAML file: {yaml_path}")
        config.merge_from_yaml(yaml_path)

    config.merge_from_args(other_args)

    print(config)

    return config


class CfgNode:
    """ a lightweight configuration class inspired by yacs """
    # TODO: convert to subclass from a dict like in yacs?
    # TODO: implement freezing to prevent shooting of own foot
    # TODO: additional existence/override checks when reading/writing params?

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __str__(self):
        return self._str_helper(0)

    def _str_helper(self, indent):
        """ need to have a helper to support nested indentation for pretty printing """
        parts = []
        for k, v in self.__dict__.items():
            if isinstance(v, CfgNode):
                parts.append("%s:\n" % k)
                parts.append(v._str_helper(indent + 1))
            else:
                parts.append("%s: %s\n" % (k, v))
        parts = [' ' * (indent * 4) + p for p in parts]
        return "".join(parts)

    def to_dict(self):
        """ return a dict representation of the config """
        return { k: v.to_dict() if isinstance(v, CfgNode) else v for k, v in self.__dict__.items() }

    def merge_from_dict(self, d):
        self.__dict__.update(d)

    def merge_from_args(self, args):
        """
        update the configuration from a list of strings that is expected
        to come from the command line, i.e. sys.argv[1:].

        The arguments are expected to be in the form of `--arg=value`, and
        the arg can use . to denote nested sub-attributes. Example:

        --model.n_layer=10 --trainer.batch_size=32
        """
        for arg in args:

            keyval = arg.split('=')
            assert len(keyval) == 2, "expecting each override arg to be of form --arg=value, got %s" % arg
            key, val = keyval # unpack

            # first translate val into a python object
            try:
                val = literal_eval(val)
                """
                need some explanation here.
                - if val is simply a string, literal_eval will throw a ValueError
                - if val represents a thing (like an 3, 3.14, [1,2,3], False, None, etc.) it will get created
                """
            except ValueError:
                pass

            # find the appropriate object to insert the attribute into
            assert key[:2] == '--'
            key = key[2:] # strip the '--'
            keys = key.split('.')
            obj = self
            for k in keys[:-1]:
                obj = getattr(obj, k)
            leaf_key = keys[-1]

            # ensure that this attribute exists
            assert hasattr(obj, leaf_key), f"{key} is not an attribute that exists in the config"

            # overwrite the attribute
            print("command line overwriting config attribute %s with %s" % (key, val))
            setattr(obj, leaf_key, val)

    def merge_from_yaml(self, yaml_path):
        """
        update the configuration from a YAML file.

        The YAML file is expected to have a nested structure that matches
        the CfgNode hierarchy. Unknown keys will raise an error.
        """
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        if config_dict is None:
            print(f"YAML file {yaml_path} is empty, no config loaded")
            return

        self._merge_from_dict_recursive(config_dict, path="")

    def _merge_from_dict_recursive(self, d, path):
        """
        Recursively merge a dictionary into the config, checking for unknown keys.
        """
        for k, v in d.items():
            full_key = f"{path}.{k}" if path else k

            if not hasattr(self, k):
                raise ValueError(f"Unknown config attribute '{full_key}' in YAML file. "
                                 f"Valid attributes at this level are: {list(self.__dict__.keys())}")

            current_val = getattr(self, k)

            if isinstance(current_val, CfgNode):
                if not isinstance(v, dict):
                    raise ValueError(f"Expected a dict for config attribute '{full_key}', "
                                     f"but got {type(v).__name__}: {v}")
                current_val._merge_from_dict_recursive(v, full_key)
            else:
                print(f"YAML overwriting config attribute {full_key} with {v}")
                setattr(self, k, v)
