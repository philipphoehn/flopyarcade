"""Simulator ABI gate: the installed xmipy must match the shipped MODFLOW 6 library.

xmipy 1.4.0 replaced the typed accessor surface (``get_value_ptr_double`` and
``get_value_ptr_int``) with unsuffixed ``get_value_ptr``/``get_value``/
``set_value``.  The MODFLOW 6 shared library published for Linux and macOS
exports only the typed surface, so ``pip`` resolving ``xmipy >= 1.4`` broke
every ``0s-c`` regression test with::

    AttributeError: .../simulators/linux/libmf6.so: undefined symbol: get_value_ptr

That failure lived only in the slow tier, so it cost a full environment build
plus roughly 38 minutes of simulation before anyone saw it.  This gate runs in
the fast tier: it reads the *installed* xmipy, decides which accessor family it
speaks, and requires the fetched library to export that family.  The next ABI
drift fails here in milliseconds, naming the missing symbol.
"""

import ctypes
import inspect
import re
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

import xmipy
import xmipy.xmiwrapper

from flopyarcade import fetch

# Accessor families xmipy has used, and the library symbols each one needs.
# ``pattern`` is matched against the installed wrapper source.  The families
# are mutually exclusive, so an unknown future surface is reported loudly
# instead of letting the gate pass on zero matches.
ACCESSOR_FAMILIES = {
    "typed": (
        r"self\.lib\.get_value_ptr_double",
        ("get_value_ptr_double", "get_value_ptr_int"),
    ),
    "unsuffixed": (
        r"self\.lib\.get_value_ptr(?!\w)",
        ("get_value_ptr", "get_value", "set_value"),
    ),
}


def _xmiwrapper_source() -> str:
    """Return the installed xmipy wrapper source, or skip when unreadable."""
    try:
        path = Path(inspect.getfile(xmipy.xmiwrapper))
    except (TypeError, OSError) as exc:  # compiled or frozen module
        pytest.skip(f"cannot read xmipy wrapper source: {exc}")
    return path.read_text(errors="replace")


def _accessor_family(source: str):
    """Decide which accessor family the installed xmipy speaks."""
    matches = [
        (name, required)
        for name, (pattern, required) in ACCESSOR_FAMILIES.items()
        if re.search(pattern, source)
    ]
    if len(matches) != 1:
        matched = ", ".join(sorted(name for name, _ in matches)) or "none"
        pytest.fail(
            f"xmipy {xmipy.__version__} uses {matched} known accessor "
            "surface(s), expected exactly one; the simulator ABI gate needs a "
            "new entry in ACCESSOR_FAMILIES before this library can be "
            "validated against it"
        )
    return matches[0]


def _mf6_library():
    """Return this platform's MODFLOW 6 shared library, or None when absent."""
    platform = fetch.platform_subdir()
    if platform is None:
        return None
    names = [n for n in fetch.REQUIRED_FILES[platform] if n.startswith("libmf6")]
    if not names:
        return None
    path = fetch.PACKAGE_DIR / "simulators" / platform / names[0]
    return path if path.is_file() else None


def test_xmipy_accessors_exist_in_simulator_library():
    """Every accessor the installed xmipy calls must be exported by the library."""
    family, required = _accessor_family(_xmiwrapper_source())

    lib_path = _mf6_library()
    if lib_path is None:
        pytest.skip("no MODFLOW 6 shared library installed for this platform")
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError as exc:
        pytest.skip(f"cannot load {lib_path.name}: {exc}")

    missing = []
    for symbol in required:
        try:
            getattr(lib, symbol)
        except AttributeError:
            missing.append(symbol)

    assert not missing, (
        f"xmipy {xmipy.__version__} uses the '{family}' accessor surface and "
        f"calls {', '.join(required)}, but {lib_path} does not export "
        f"{', '.join(missing)}. Pin xmipy to a release matching this library "
        "(see pyproject.toml) or publish a simulator build that exports the "
        "unsuffixed accessors."
    )


def test_installed_xmipy_satisfies_declared_constraint():
    """The runtime xmipy must obey the version range declared in pyproject."""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("pyproject.toml not available (non-editable install)")
    try:
        from packaging.requirements import Requirement
    except ImportError:
        pytest.skip("packaging is not installed")

    declared = None
    for dep in tomllib.loads(pyproject.read_text())["project"]["dependencies"]:
        if re.split(r"[<>=!~\s]", dep.strip(), maxsplit=1)[0].lower() == "xmipy":
            declared = dep.strip()
            break
    if declared is None:
        pytest.fail("pyproject.toml declares no xmipy dependency")

    installed = metadata.version("xmipy")
    assert Requirement(declared).specifier.contains(installed, prereleases=True), (
        f"installed xmipy {installed} violates the declared constraint "
        f"'{declared}'; the environment has drifted from pyproject.toml"
    )
