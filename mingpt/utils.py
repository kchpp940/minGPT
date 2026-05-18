
import os
import sys
import json
import random
import logging
from ast import literal_eval
from datetime import datetime

import numpy as np
import torch

# -----------------------------------------------------------------------------

_logger = None
_log_initialized = False

def get_logger():
    global _logger
    if _logger is None:
        _logger = logging.getLogger('mingpt')
        _logger.setLevel(logging.INFO)
        _logger.propagate = False
        if not _logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
            handler.setFormatter(formatter)
            _logger.addHandler(handler)
    return _logger

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device_info(device):
    info = f"device: {device}"
    if device == 'cuda':
        info += f" ({torch.cuda.get_device_name(0)})"
        info += f", mem: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}GB"
    return info

def get_model_num_params(model):
    return sum(p.numel() for p in model.parameters())

def format_params(num_params):
    if num_params >= 1e9:
        return f"{num_params / 1e9:.2f}B"
    elif num_params >= 1e6:
        return f"{num_params / 1e6:.2f}M"
    elif num_params >= 1e3:
        return f"{num_params / 1e3:.2f}K"
    else:
        return f"{num_params}"

def log_config_summary(config, logger=None):
    logger = logger or get_logger()
    logger.info("=" * 60)
    logger.info("Configuration Summary")
    logger.info("=" * 60)

    if hasattr(config, 'system'):
        logger.info(f"[System] seed: {config.system.seed}")
        logger.info(f"[System] work_dir: {os.path.abspath(config.system.work_dir)}")

    if hasattr(config, 'model'):
        model_cfg = config.model
        if hasattr(model_cfg, 'model_type') and model_cfg.model_type:
            logger.info(f"[Model] type: {model_cfg.model_type}")
        if hasattr(model_cfg, 'n_layer') and model_cfg.n_layer:
            logger.info(f"[Model] n_layer: {model_cfg.n_layer}, n_head: {model_cfg.n_head}, n_embd: {model_cfg.n_embd}")
        if hasattr(model_cfg, 'vocab_size') and model_cfg.vocab_size:
            logger.info(f"[Model] vocab_size: {model_cfg.vocab_size}")
        if hasattr(model_cfg, 'block_size') and model_cfg.block_size:
            logger.info(f"[Model] block_size: {model_cfg.block_size}")

    if hasattr(config, 'trainer'):
        trainer_cfg = config.trainer
        logger.info(f"[Trainer] batch_size: {trainer_cfg.batch_size}")
        logger.info(f"[Trainer] learning_rate: {trainer_cfg.learning_rate}")
        if hasattr(trainer_cfg, 'max_iters') and trainer_cfg.max_iters:
            logger.info(f"[Trainer] max_iters: {trainer_cfg.max_iters}")
        logger.info(f"[Trainer] gradient_accumulation_steps: {trainer_cfg.gradient_accumulation_steps}")

    if hasattr(config, 'data'):
        logger.info(f"[Data] config: {config.data}")

    logger.info("=" * 60)

def setup_logging(config, project_name="minGPT"):
    """
    Unified logging setup - adds file handler for the work directory.
    Called internally by setup_run().
    """
    global _log_initialized

    work_dir = config.system.work_dir
    os.makedirs(work_dir, exist_ok=True)

    logger = get_logger()

    if not _log_initialized:
        file_handler = logging.FileHandler(os.path.join(work_dir, 'run.log'))
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        _log_initialized = True

    with open(os.path.join(work_dir, 'args.txt'), 'w') as f:
        f.write(' '.join(sys.argv))
    with open(os.path.join(work_dir, 'config.json'), 'w') as f:
        f.write(json.dumps(config.to_dict(), indent=4))

    return logger

def setup_run(config, project_name="minGPT", args=None):
    """
    Unified entry point for all projects. Call this FIRST.
    Execution order ensures correct work_dir even if CLI overrides it:
    1. Silently merge CLI args to get final config (including work_dir)
    2. Create output dir and initialize file logging using FINAL work_dir
    3. Log CLI overrides summary
    4. Log full configuration summary
    5. Set random seed
    Returns the global logger for callback use.
    """
    # 1. FIRST: silently merge CLI args to get final config (including work_dir)
    overrides = []
    if args:
        overrides = config.merge_from_args(args, silent=True)

    # 2. Use FINAL work_dir to create output directory and initialize logging
    work_dir = config.system.work_dir
    os.makedirs(work_dir, exist_ok=True)
    logger = setup_logging(config, project_name)

    # 3. Now that logging is initialized, print run header and CLI overrides
    logger.info("=" * 60)
    logger.info(f"{project_name} Run Start - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)
    logger.info(f"[Output] Working directory: {os.path.abspath(work_dir)}")

    for key, val in overrides:
        logger.info(f"[Config] Command line override: {key} = {val}")

    # 4. Log full config summary with merged values
    log_config_summary(config, logger)

    # 5. Set seed
    set_seed(config.system.seed)
    logger.info(f"[System] Random seed set to {config.system.seed}")

    logger.info("=" * 60)
    return logger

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

    def merge_from_args(self, args, silent=False):
        """
        update the configuration from a list of strings that is expected
        to come from the command line, i.e. sys.argv[1:].

        The arguments are expected to be in the form of `--arg=value`, and
        the arg can use . to denote nested sub-attributes. Example:

        --model.n_layer=10 --trainer.batch_size=32

        If silent=True, do not log overrides (used internally by setup_run).
        Returns list of (key, val) overrides applied.
        """
        overrides = []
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
                - paths like ./out/xxx will raise SyntaxError, so keep them as strings
                """
            except (ValueError, SyntaxError):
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
            if not silent:
                logger = get_logger()
                logger.info(f"[Config] Command line override: {key} = {val}")
            setattr(obj, leaf_key, val)
            overrides.append((key, val))

        return overrides
