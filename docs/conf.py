import os
import sys
import types
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath('..'))

project = "FloPyArcade"
copyright = "2024-2026, Philipp Hoehn"
author = "Philipp Hoehn"
release = "0.8.3"
version = "0.8"

html_theme = "alabaster"
html_title = "FloPyArcade"
html_short_title = "FloPyArcade"
html_show_sphinx = False
html_copy_source = False

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

autodoc_typehints = "description"
apoleon_google_docstring = True
napoleon_numpy_docstring = True

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

# ── Proper mock classes so that `class X(Parent)` works in RTD ──
class _MockBase:
    """Minimal mock class that supports subclassing and instantiation."""
    def __init__(self, *a, **kw):
        pass
    def __call__(self, *a, **kw):
        return self

def _make_mock_module(name):
    """Create a mock module whose attributes are all _MockBase classes."""
    mod = types.ModuleType(name)
    mod.__getattr__ = lambda attr: _MockBase
    sys.modules[name] = mod
    return mod

# TensorFlow hierarchy
tf = _make_mock_module("tensorflow")
tf_keras = _make_mock_module("tensorflow.keras")
tf_keras.initializers = _make_mock_module("tensorflow.keras.initializers")
tf_keras.layers = _make_mock_module("tensorflow.keras.layers")
tf_keras.models = _make_mock_module("tensorflow.keras.models")
tf_keras.optimizers = _make_mock_module("tensorflow.keras.optimizers")
tf_keras.random = _make_mock_module("tensorflow.keras.random")
tf_compat = _make_mock_module("tensorflow.compat")
tf_compat.v1 = _make_mock_module("tensorflow.compat.v1")

# Make key attributes actual classes (not just _MockBase) so subclassing works
for _mod in [tf_keras, tf_keras.layers, tf_keras.models, tf_keras.optimizers]:
    _mod.Model = type("Model", (_MockBase,), {})
    _mod.Sequential = type("Sequential", (_MockBase,), {})
    _mod.Dense = type("Dense", (_MockBase,), {})
    _mod.Layer = type("Layer", (_MockBase,), {})

# flopy hierarchy
for _f in ["flopy", "flopy.modflow", "flopy.mf6", "flopy.mf6.modflow",
           "flopy.mf6.modflow.mfgwfwel", "flopy.modpath", "flopy.utils",
           "flopy.utils.binaryfile", "flopy.plot", "flopy.mf6.utils",
           "flopy.mf6.utils.binarygrid_util", "modpath"]:
    _make_mock_module(_f)

# Other heavy deps
for _m in ["ray", "ray.tune", "tune", "torch", "torch.nn",
           "numba", "cupy", "onnx", "onnxruntime", "plotly",
           "PIL", "PIL.Image", "h5py", "pathos"]:
    _make_mock_module(_m)

exclude_patterns = ["_build"]
