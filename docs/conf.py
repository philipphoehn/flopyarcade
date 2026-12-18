import os
import sys
from importlib.metadata import version, PackageNotFoundError

sys.path.insert(0, os.path.abspath('..'))

try:
    release = version("flopyarcade")
except PackageNotFoundError:
    release = "0.7.36"

version_short = ".".join(release.split(".")[:2])

project = "FloPyArcade"
copyright = "2024-2026, Philipp Hoehn"
author = "Philipp Hoehn"

html_theme = "sphinx_book_theme"
html_title = "FloPyArcade"
html_short_title = "FloPyArcade"
html_show_sphinx = False
html_copy_source = False

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]

autodoc_typehints = "description"
apoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "gymnasium": ("https://gymnasium.farama.org", None),
    "flopy": ("https://docs.flopy.org.dev", None),
}

exclude_patterns = ["_build"]
