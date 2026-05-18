"""
Shared experiment helpers for minGPT projects.

Provides unified configuration loading, setup, path utilities,
and model/trainer creation to avoid duplication across projects.
"""

import os
import sys
from typing import Tuple

from mingpt.model import GPT
from mingpt.trainer import Trainer
from mingpt.utils import set_seed, setup_logging, CfgNode as CN


def build_config(
    work_dir: str,
    data_config: CN,
    model_type: str = 'gpt-mini',
    learning_rate: float = 5e-4,
    seed: int = 3407,
) -> CN:
    """
    Build a complete experiment configuration with common defaults.

    Args:
        work_dir: Directory for checkpoints and logs
        data_config: Dataset-specific configuration node
        model_type: GPT model size variant (gpt-nano, gpt-mini, etc.)
        learning_rate: Optimizer learning rate
        seed: Random seed for reproducibility

    Returns:
        Complete CfgNode with system/data/model/trainer sections
    """
    C = CN()

    C.system = CN()
    C.system.seed = seed
    C.system.work_dir = work_dir

    C.data = data_config

    C.model = GPT.get_default_config()
    C.model.model_type = model_type

    C.trainer = Trainer.get_default_config()
    C.trainer.learning_rate = learning_rate

    return C


def setup(config: CN) -> None:
    """
    Run standard experiment setup: merge CLI args, print config,
    setup logging, and set random seed.

    Args:
        config: Configuration node to update and use
    """
    config.merge_from_args(sys.argv[1:])
    print(config)
    setup_logging(config)
    set_seed(config.system.seed)


def work_path(config: CN, *parts: str) -> str:
    """
    Build a path inside the work directory.

    Args:
        config: Configuration node with system.work_dir
        *parts: Additional path components

    Returns:
        Joined path inside the work directory
    """
    return os.path.join(config.system.work_dir, *parts)


def create_model_and_trainer(
    config: CN,
    train_dataset,
    test_dataset = None,
) -> Tuple[GPT, Trainer]:
    """
    Create model and trainer instances from config and datasets.

    Args:
        config: Complete experiment configuration
        train_dataset: Training dataset (must implement get_vocab_size and get_block_size)
        test_dataset: Optional test dataset (not used directly, but accepted for API symmetry)

    Returns:
        Tuple of (model, trainer) instances
    """
    config.model.vocab_size = train_dataset.get_vocab_size()
    config.model.block_size = train_dataset.get_block_size()
    model = GPT(config.model)
    trainer = Trainer(config.trainer, model, train_dataset)
    return model, trainer
