
import os
import sys
import json
import random
from ast import literal_eval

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

def format_config_error(error, script_name, example_args):
    """
    Build a consistent error message for configuration argument errors.
    Returns a formatted string with error details and usage help.
    """
    lines = [
        f"Error: Invalid configuration argument: {error}",
        f"Usage: python {script_name} --section.key=value ...",
        f"Example: python {script_name} {example_args}"
    ]
    return "\n".join(lines)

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
            if len(keyval) != 2:
                raise ValueError(f"Command line argument '{arg}' is not in the expected format --arg=value")
            key, val = keyval

            if not key.startswith('--'):
                raise ValueError(f"Command line argument '{arg}' does not start with '--'")
            key = key[2:]
            keys = key.split('.')

            obj = self
            for i, k in enumerate(keys[:-1]):
                if not hasattr(obj, k):
                    full_path = '.'.join(keys[:i+1])
                    raise ValueError(f"Nested config attribute '{full_path}' does not exist in the config")
                obj = getattr(obj, k)
            leaf_key = keys[-1]

            if not hasattr(obj, leaf_key):
                raise ValueError(f"Config attribute '{key}' does not exist in the config")

            try:
                val = literal_eval(val)
            except (ValueError, SyntaxError):
                pass

            print("command line overwriting config attribute %s with %s" % (key, val))
            setattr(obj, leaf_key, val)
