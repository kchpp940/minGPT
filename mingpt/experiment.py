
import os
import sys
import json
import time
import glob

from mingpt.utils import set_seed, setup_logging


class RunPaths:
    """
    Encapsulates all artifact paths for an experiment run.
    Projects use this object's properties/methods to get paths without
    knowing directory structure or file naming conventions.
    """

    def __init__(self, run_dir, run_id):
        self.run_dir = run_dir
        self.run_id = run_id
        self.checkpoints_dir = os.path.join(run_dir, 'checkpoints')
        self.logs_dir = os.path.join(run_dir, 'logs')
        self.samples_dir = os.path.join(run_dir, 'samples')
        self.model_ckpt = os.path.join(self.checkpoints_dir, 'model.pt')
        self.config_file = os.path.join(run_dir, 'config.json')
        self.args_file = os.path.join(run_dir, 'args.txt')
        self.log_file = os.path.join(self.logs_dir, 'train.log')

    def sample_file(self, iter_num=None, suffix=None):
        """
        Get path for a sample file.

        Args:
            iter_num: Optional iteration number for naming
            suffix: Optional suffix for the filename

        Returns:
            str: Full path to the sample file
        """
        name_parts = ['sample']
        if iter_num is not None:
            name_parts.append(f'iter_{iter_num:06d}')
        if suffix is not None:
            name_parts.append(suffix)
        filename = '_'.join(name_parts) + '.txt'
        return os.path.join(self.samples_dir, filename)

    def checkpoint_file(self, name='model'):
        """
        Get path for a checkpoint file.

        Args:
            name: Checkpoint name (default: 'model')

        Returns:
            str: Full path to the checkpoint file
        """
        return os.path.join(self.checkpoints_dir, f'{name}.pt')


def _create_unique_run_dir(base_dir, project_name):
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    existing_runs = sorted(glob.glob(os.path.join(base_dir, project_name, 'run_*')))
    next_id = len(existing_runs) + 1
    run_id = f'run_{next_id:04d}_{timestamp}'
    run_dir = os.path.join(base_dir, project_name, run_id)

    run_paths = RunPaths(run_dir, run_id)
    os.makedirs(run_paths.checkpoints_dir, exist_ok=False)
    os.makedirs(run_paths.logs_dir, exist_ok=False)
    os.makedirs(run_paths.samples_dir, exist_ok=False)

    return run_paths


def _save_snapshot(run_paths, config):
    with open(run_paths.args_file, 'w') as f:
        f.write(' '.join(sys.argv))
    with open(run_paths.config_file, 'w') as f:
        f.write(json.dumps(config.to_dict(), indent=4))


def setup_experiment(get_config_fn, project_name=None):
    """
    Unified experiment entry point:
    1. Calls get_config_fn() to get default config
    2. Merges command line args into config
    3. Creates unique run directory with checkpoints/logs/samples
    4. Saves config snapshot (post-merge)
    5. Configures Python logging to logs_dir
    6. Sets random seed

    Args:
        get_config_fn: Callable that returns a CfgNode with default config
        project_name: Optional project name, defaults to config.system.project

    Returns:
        tuple: (config, RunPaths)
    """
    config = get_config_fn()
    config.merge_from_args(sys.argv[1:])
    project = project_name if project_name is not None else config.system.project
    run_paths = _create_unique_run_dir(config.system.work_dir, project)
    _save_snapshot(run_paths, config)
    setup_logging(run_paths.logs_dir)
    set_seed(config.system.seed)
    print(f"Experiment run: {run_paths.run_id}")
    return config, run_paths
