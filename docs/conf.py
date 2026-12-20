import os
import sys

# Resolve repo root from this file's location (docs/conf.py -> repo root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    "inherited-members": True,
}

# Packages NOT installed in RTD (RTD installs: sphinx, numpy, scipy,
# gymnasium, matplotlib, Pillow, numba, imageio, joblib)
# Sphinx will create mock modules for these before importing flopyarcade.
autodoc_mock_imports = [
    "flopy",
    "flopy.modflow",
    "flopy.mf6",
    "flopy.mf6.modflow",
    "flopy.mf6.modflow.mfgwfwel",
    "flopy.mf6.utils",
    "flopy.mf6.utils.binarygrid_util",
    "flopy.modpath",
    "flopy.plot",
    "flopy.utils",
    "flopy.utils.binaryfile",
    "modpath",
    "tensorflow",
    "tensorflow.keras",
    "tensorflow.keras.initializers",
    "tensorflow.keras.layers",
    "tensorflow.keras.models",
    "tensorflow.keras.optimizers",
    "tensorflow.keras.random",
    "tensorflow.keras.backend",
    "tensorflow.compat",
    "tensorflow.compat.v1",
    "ray",
    "ray.tune",
    "ray.rllib",
    "ray.rllib.agents",
    "ray.rllib.agents.dqn",
    "tune",
    "torch",
    "torch.nn",
    "cupy",
    "onnx",
    "onnxruntime",
    "plotly",
    "plotly.graph_objects",
    "h5py",
    "pathos",
    "pathos.multiprocessing",
    "flopyarcade_solvers",
]

exclude_patterns = ["_build"]
