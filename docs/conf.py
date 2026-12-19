import os
import sys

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

# Only mock the HEAVY / optional dependencies. numpy, scipy, gymnasium and
# matplotlib are installed for real in the RTD build (see .readthedocs.yaml)
# so that env base classes can be imported and subclassed without error.
autodoc_mock_imports = [
    "tensorflow",
    "tensorflow.keras",
    "tensorflow.keras.initializers",
    "tensorflow.keras.layers",
    "tensorflow.keras.models",
    "tensorflow.keras.optimizers",
    "tensorflow.keras.random",
    "tensorflow.compat",
    "tensorflow.compat.v1",
    "flopy",
    "modpath",
    "ray",
    "ray.tune",
    "tune",
    "torch",
    "torch.nn",
    "numba",
    "cupy",
    "onnx",
    "onnxruntime",
    "plotly",
    "PIL",
    "h5py",
    "pathos",
]

exclude_patterns = ["_build"]
