import os
import sys
from importlib.metadata import version, PackageNotFoundError

sys.path.insert(0, os.path.abspath('..'))

try:
    release = version("flopyarcade")
except PackageNotFoundError:
    release = "0.7.36"

# Only the X.Y part for "current release" label
version_short = ".".join(release.split(".")[:2])

project = "FloPyArcade"
copyright = "2024-2026, Philipp Hoehn"
author = "Philipp Hoehn"

html_theme = "sphinx_book_theme"
html_title = "FloPyArcade"
html_short_title = "FloPyArcade"
html_logo = "_static/logo.png"
html_favicon = "_static/favicon.ico"
html_show_sphinx = False
html_copy_source = False

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_reredirects",
]

autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "gymnasium": ("https://www.gymlibrary.dev", None),
    "flopy": ("https://flopy.readthedocs.io/en/stable", None),
}

# Redirect old readthedocs links
redirects = {
    "index.html": "index.html",
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
