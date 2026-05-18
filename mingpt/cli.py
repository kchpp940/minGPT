"""
Shared CLI argument parsing and configuration mapping for minGPT projects.

This module only handles argument parsing and config override mapping.
Experiment setup (logging, seeding) is handled by utils.setup_experiment.
"""

import os
import sys
import argparse
import json

from .utils import CfgNode as CN, set_seed, setup_logging


def create_common_parser(description='minGPT Training'):
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument('--config', type=str, default=None,
                        help='Path to JSON config file to load')

    parser.add_argument('--work_dir', type=str, default=None,
                        help='Working directory for outputs')

    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed')

    parser.add_argument('--device', type=str, default=None,
                        choices=['auto', 'cpu', 'cuda'],
                        help='Device to use for training')

    parser.add_argument('--model_type', type=str, default=None,
                        help='GPT model type (e.g., gpt-nano, gpt-mini, gpt-micro)')

    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size for training')

    parser.add_argument('--learning_rate', type=float, default=None,
                        help='Learning rate')

    parser.add_argument('--max_iters', type=int, default=None,
                        help='Maximum number of iterations')

    return parser


def parse_common_args(parser, argv=None):
    if argv is None:
        argv = sys.argv[1:]
    return parser.parse_known_args(argv)


def load_config_file(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)


def apply_common_overrides(config, args):
    if args.config is not None:
        config_dict = load_config_file(args.config)
        config.merge_from_dict(config_dict)

    if args.work_dir is not None:
        config.system.work_dir = args.work_dir
    if args.seed is not None:
        config.system.seed = args.seed
    if args.device is not None:
        config.trainer.device = args.device
    if args.model_type is not None:
        config.model.model_type = args.model_type
    if args.batch_size is not None:
        config.trainer.batch_size = args.batch_size
    if args.learning_rate is not None:
        config.trainer.learning_rate = args.learning_rate
    if args.max_iters is not None:
        config.trainer.max_iters = args.max_iters


def apply_extra_args(config, extra_args):
    if extra_args:
        config.merge_from_args(extra_args)


def setup_experiment(config):
    print(config)
    setup_logging(config)
    set_seed(config.system.seed)


def run_with_common_cli(get_config_fn, run_training_fn, description='minGPT Training',
                        parser_extra=None, argv=None, args_hook=None):
    parser = create_common_parser(description)
    if parser_extra is not None:
        parser_extra(parser)

    args, extra_args = parse_common_args(parser, argv)

    if args_hook is not None:
        args_hook(args)

    try:
        config = get_config_fn(args)
    except TypeError:
        config = get_config_fn()
    apply_common_overrides(config, args)
    apply_extra_args(config, extra_args)

    setup_experiment(config)
    run_training_fn(config)
