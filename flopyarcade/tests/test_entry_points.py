"""Console-script declarations must resolve to shipped, importable code.

``[project.scripts]`` is the package's contract with the shell. A declaration
whose implementation was never committed still builds, still installs, and
still passes its own suite -- it fails later, at the user's terminal, with
``ModuleNotFoundError``.

That is what happened here: ``pyproject.toml`` declared
``flopyarcade-view3d = 'flopyarcade.webgl_viewer:main'`` and listed
``webgl_viewer.html`` under ``[tool.setuptools.package-data]``, but neither the
module nor the template it serves was in the repository. The packaging half
shipped; the code half did not.
"""

import importlib
import tomllib
from pathlib import Path

import pytest

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _declared_scripts() -> dict:
    """Parse ``[project.scripts]``; empty outside a source checkout."""
    if not PYPROJECT.is_file():
        return {}
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    return project.get("scripts") or {}


# No skipif here on purpose: outside a source checkout `_declared_scripts()`
# returns {} and an empty parametrize list collects zero cases, which pytest
# reports as a skip without contributing a skip mark to the hygiene budget.
@pytest.mark.parametrize("name", sorted(_declared_scripts()))
def test_declared_console_script_resolves(name):
    """Every declared entry point must import and expose a callable."""
    spec = _declared_scripts()[name]
    module_name, _, attribute = spec.partition(":")
    module = importlib.import_module(module_name)
    target = getattr(module, attribute, None)
    assert callable(target), f"{name} = '{spec}' resolves to a non-callable"


def test_view3d_module_and_template_are_packaged():
    """The served asset must sit beside the module that serves it.

    This holds for an installed wheel as well, so it also catches a declaration
    repaired in the source tree but shipped without its template.
    """
    module = importlib.import_module("flopyarcade.webgl_viewer")
    assert callable(module.main)
    template = Path(module.__file__).with_name("webgl_viewer.html")
    assert template.is_file(), f"missing packaged template: {template}"
