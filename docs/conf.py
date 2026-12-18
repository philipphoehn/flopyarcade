import os
import sys

sys.path.insert(0, os.path.abspath('..'))

project = "FloPyArcade"
copyright = "2024-2026, Philipp Hoehn"
author = "Philipp Hoehn"
release = "0.7.36"
version = "0.7"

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

autodoc_mock_imports = [
    "flopy", "numpy", "gymnasium", "matplotlib", "ray", "tune",
    "tensorflow", "keras", "torch", "modpath", "pathos", "PIL",
    "scipy", "pandas", "h5py", "numba", "joblib",
]

exclude_patterns = ["_build"]
