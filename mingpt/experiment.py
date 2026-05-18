"""
Experiment runtime module for minGPT.

This module contains the unified experiment entry point that handles
common setup tasks (config merging, cache resolution, logging, seed setup)
in a single place.

The key design principle:
- config.cache is the ONLY explicit source of truth for cache configuration.
- Environment variables are resolved ONLY as default values at config definition time.
- This module does NOT read environment variables directly.
"""

import sys

from mingpt.utils import Cache, set_seed, setup_logging


def setup_experiment(config_factory, args=None):
    """
    Unified experiment entry point.

    Performs all common setup tasks in one place:
    1. Creates default config from the factory function
    2. Merges command line arguments
    3. Creates Cache instance from config.cache
    4. Sets up logging
    5. Sets random seed

    This module does NOT read environment variables directly.
    Environment variable resolution happens at config definition time
    (in get_config() of each project), using the default_cache_dir()
    and default_offline() helpers from utils.

    Args:
        config_factory: Callable that returns a default CfgNode.
            The config must have a 'cache' attribute with
            'cache_dir' and 'offline' fields already populated
            (with defaults from environment variables if desired).
        args: List of command line args (default: sys.argv[1:])

    Returns:
        Tuple of (config, cache) where:
            - config: The fully resolved configuration
            - cache: A Cache instance to pass to all components

    Example:
        >>> from mingpt.experiment import setup_experiment
        >>> config, cache = setup_experiment(get_config)
        >>> tokenizer = BPETokenizer(cache)
        >>> model = GPT.from_pretrained('gpt2', cache)
    """
    if args is None:
        args = sys.argv[1:]

    # create default config and merge command line overrides
    config = config_factory()
    config.merge_from_args(args)

    # create Cache instance from config.cache (config is the single source of truth)
    cache = Cache(
        cache_dir=config.cache.cache_dir,
        offline=config.cache.offline
    )

    # setup logging and seed
    setup_logging(config)
    set_seed(config.system.seed)

    print(config)

    return config, cache
