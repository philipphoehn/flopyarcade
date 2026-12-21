import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

project = "FloPyArcade"
copyright = "2020-2026, Philipp Hoehn"
author = "Philipp Hoehn"
# Version sourced from pyproject.toml (single source of truth)
try:
    import tomllib
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml"), "rb") as _f:
        release = tomllib.load(_f)["project"]["version"]
        version = ".".join(release.split(".")[:2])
except Exception:
    release = "0.8.8"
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
    "sphinx.ext.intersphinx",
    "myst_parser",
]

# Cross-project references (python/numpy/scipy/gymnasium)
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "gymnasium": ("https://gymnasium.farama.org", None),
}

# MyST (markdown) support so top-level project .md docs render
myst_enable_extensions = ["colon_fence", "deflist"]

html_theme_options = {
    "description": "Groundwater flow reinforcement-learning environments built on MODFLOW and Gymnasium",
}

autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "inherited-members": True,
}

autodoc_mock_imports = [
    "IPython", "cupy", "flopy",
    "flopy.mf6", "flopy.mf6.modflow", "flopy.mf6.modflow.mfgwfwel",
    "flopy.mf6.utils", "flopy.mf6.utils.binarygrid_util", "flopy.modflow",
    "flopy.modpath", "flopy.plot", "flopy.utils",
    "flopy.utils.binaryfile", "flopyarcade_solvers", "h5py",
    "mlflow", "modpath", "mpl_toolkits",
    "onnx", "onnxruntime", "optuna",
    "pandas", "pathos", "pathos.multiprocessing",
    "plotly", "plotly.graph_objects", "pygifsicle",
    "ray", "ray.rllib", "ray.rllib.agents",
    "ray.rllib.agents.dqn", "ray.tune", "render3d",
    "sklearn", "tensorflow", "tensorflow.compat",
    "tensorflow.compat.v1", "tensorflow.keras", "tensorflow.keras.backend",
    "tensorflow.keras.initializers", "tensorflow.keras.layers", "tensorflow.keras.models",
    "tensorflow.keras.optimizers", "tensorflow.keras.random", "torch",
    "torch.nn", "tqdm", "tune",
    "xmipy", "yaml",
]

exclude_patterns = ["_build", "__pycache__"]


# Hosts that reject bot requests (403) even though the pages resolve in a browser.
linkcheck_ignore = [
    r'https://stackoverflow\.com/.*',
    r'https://software\.intel\.com/.*',
]
