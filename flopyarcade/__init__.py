"""
FloPyArcade.

Simulated groundwater flow environments to test reinforcement learning algorithms.
"""

__author__ = 'Philipp Hoehn'


def _resolve_version():
    """Report the installed distribution version.

    ``pyproject.toml`` stays the single source of truth; the literal below is
    only a fallback for source checkouts that carry no installation metadata.
    """
    try:
        from importlib.metadata import version
    except ImportError:  # Python < 3.8
        from importlib_metadata import version
    try:
        return version('flopyarcade')
    except Exception:
        return '0.8.10'


class _Unavailable:
    """Placeholder for a public name whose import failed.

    Using it raises an actionable message instead of the cryptic
    ``TypeError: 'NoneType' object is not callable``.
    """

    def __init__(self, symbol, reason=''):
        self._symbol = symbol
        self._reason = reason

    def _fail(self, *args, **kwargs):
        raise ImportError(
            f"flopyarcade: '{self._symbol}' is unavailable. Underlying error: "
            f"{self._reason or 'unknown import failure'}. Fix: reinstall the "
            'package in the interpreter you use (on Colab: '
            '%pip install -U "flopyarcade[solvers]" then Runtime > Restart '
            'runtime).'
        )

    def __call__(self, *args, **kwargs):
        return self._fail(*args, **kwargs)

    def __getattr__(self, item):
        if item.startswith('_'):
            raise AttributeError(item)
        return self._fail()


__version__ = _resolve_version()

# Native TensorFlow/absl logging knobs MUST be set before tensorflow is first
# imported (agent.py pulls it in below). TF_CPP_MIN_LOG_LEVEL=3 suppresses the
# TF C++ family (cpu_feature_guard, cuda_dnn/cuda_blas/computation_placer on
# GPU builds). The absl pre-init WARNING and cudart_stub lines are emitted by
# native code at library load and cannot be silenced from Python (measured).
import os as _os
_os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
_os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

from os import chdir, remove
from os.path import dirname, exists, join, realpath
from zipfile import ZipFile


# unarchiving simulators (skip on read-only installs)
wrkspc = dirname(realpath(__file__))
for _zip_name, _subfolder in [
    ('simulators_linux.zip', 'linux'),
    ('simulators_mac.zip', 'mac'),
    ('simulators_win32.zip', 'win32'),
    ('simulators_win64.zip', 'win64'),
]:
    _target = join(wrkspc, 'simulators', _subfolder)
    _zip_path = join(wrkspc, 'simulators', _zip_name)
    if not exists(_target) and exists(_zip_path):
        try:
            chdir(join(wrkspc, 'simulators'))
            with ZipFile(_zip_path, 'r') as zipObj:
                zipObj.extractall()
            remove(_zip_path)
        except (OSError, PermissionError) as e:
            print(f'flopyarcade: could not extract {_zip_name}: {e}')


from importlib import import_module

_UNAVAILABLE = {}


def _bind(symbol, module_name, attribute=None):
    """Import a public name, or bind a placeholder explaining the failure."""
    attribute = attribute or symbol
    try:
        return getattr(import_module(module_name), attribute)
    except Exception as error:
        reason = f'{type(error).__name__}: {error}'
        _UNAVAILABLE[symbol] = reason
        return _Unavailable(symbol, reason)


FloPyEnv = _bind('FloPyEnv', 'flopyarcade.flopyarcade')
FloPyArcade = _bind('FloPyArcade', 'flopyarcade.arcade')

# Solvers are optional: a dedicated package wins over the in-tree agent.
FloPyAgent = _bind('FloPyAgent', 'flopyarcade_solvers')
if isinstance(FloPyAgent, _Unavailable):
    FloPyAgent = _bind('FloPyAgent', 'flopyarcade.agent')

# In-process solvers (optional: require numba / scipy)
NumbaSolverMixin = _bind('NumbaSolverMixin', 'flopyarcade.numba_solver')
DirectSolverMixin = _bind('DirectSolverMixin', 'flopyarcade.direct_solver')

# Surrogate boost (optional)
SurrogateBoost = _bind('SurrogateBoost', 'flopyarcade.surrogate_boost')

__all__ = ['FloPyEnv', 'FloPyArcade', 'FloPyAgent', 'NumbaSolverMixin', 'DirectSolverMixin', 'SurrogateBoost']
