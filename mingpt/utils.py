
import os
import sys
import json
import random
from ast import literal_eval

import numpy as np
import torch

# -----------------------------------------------------------------------------

DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser('~'), '.cache', 'mingpt')
ENV_CACHE_DIR = 'MINGPT_CACHE_DIR'
ENV_OFFLINE = 'MINGPT_OFFLINE'


def default_cache_dir():
    """Return the default cache directory, checking environment variables first."""
    return os.environ.get(ENV_CACHE_DIR, DEFAULT_CACHE_DIR)


def default_offline():
    """Return the default offline mode from environment variables."""
    env_offline = os.environ.get(ENV_OFFLINE, '').lower()
    return env_offline in ('1', 'true', 'yes', 'on')


def get_default_cache_config():
    """
    Shared cache section factory.

    Returns a pre-configured CfgNode for cache settings with defaults
    resolved from environment variables. All projects should use this
    to ensure consistent cache configuration.

    Example:
        >>> from mingpt.utils import get_default_cache_config
        >>> C = CN()
        >>> C.cache = get_default_cache_config()
    """
    C = CfgNode()
    C.cache_dir = default_cache_dir()
    C.offline = default_offline()
    return C


class Cache:
    """
    Resolved cache configuration.

    An instance of this class represents a fully-parsed cache configuration
    that can be passed down to all components needing cache access.

    Environment variable resolution happens at config definition time,
    not inside this class or scattered across modules.
    """

    def __init__(self, cache_dir, offline):
        self.cache_dir = cache_dir
        self.offline = bool(offline)
        os.makedirs(self.cache_dir, exist_ok=True)

    def resolve_path(self, filename, subdir=None):
        """Resolve the full path to a file in the cache."""
        base = self.cache_dir
        if subdir:
            base = os.path.join(base, subdir)
        return os.path.join(base, filename)

    def require(self, filename, url=None, subdir=None):
        """
        Ensure a file exists in the cache, downloading if allowed.

        Args:
            filename: Name of the file
            url: URL to download from if file is missing
            subdir: Optional subdirectory within the cache

        Returns:
            Full path to the cached file

        Raises:
            ResourceError: If file is missing and cannot be downloaded
        """
        local_path = self.resolve_path(filename, subdir)

        if os.path.isfile(local_path):
            return local_path

        if self.offline or url is None:
            raise ResourceError(
                f"Resource not found: {local_path}\n"
                f"Offline mode: {self.offline}\n"
                f"{'Download URL: ' + url if url else 'No download URL provided'}\n"
                f"To fix: place the resource in the cache directory or disable offline mode."
            )

        return self._download(url, local_path)

    @staticmethod
    def _download(url, local_path):
        """Download a file from url to local_path."""
        import requests

        try:
            print(f"Downloading {url} to {local_path}")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            with open(local_path, "wb") as f:
                f.write(response.content)
            return local_path
        except requests.exceptions.RequestException as e:
            raise ResourceError(
                f"Failed to download {url} to {local_path}: {e}\n"
                f"To fix: check your network connection or download the file manually."
            ) from e


class ResourceError(Exception):
    """
    Raised when a required resource is missing or cannot be downloaded.
    """
    pass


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
