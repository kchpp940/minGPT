"""
Unified CLI entry point for minGPT projects.

Usage:
    python projects/train.py --project adder [options]
    python projects/train.py --project chargpt [options]
"""

import os
import sys
import importlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mingpt.cli import run_with_common_cli


def main():
    project_module_holder = {}

    def _add_project_arg(parser):
        parser.add_argument('--project', type=str, required=True,
                            choices=['adder', 'chargpt'],
                            help='Project to train (adder or chargpt)')

    def _args_hook(args):
        project_module_holder['mod'] = importlib.import_module(
            f'projects.{args.project}.{args.project}')

    def _get_config(args):
        return project_module_holder['mod'].get_config()

    def _run_training(config):
        project_module_holder['mod'].run_training(config)

    run_with_common_cli(
        _get_config,
        _run_training,
        description='minGPT Training CLI',
        parser_extra=_add_project_arg,
        args_hook=_args_hook,
    )


if __name__ == '__main__':
    main()
