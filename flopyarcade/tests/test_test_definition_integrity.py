"""Structural guards against silently lost test definitions.

pytest binds module-level names in source order, so a second ``class TestFoo``
(or a second ``def test_foo`` inside one class) silently replaces the first
definition. The replaced tests are never collected and never run, which is
indistinguishable from "the suite is green" unless something compares the
number of tests defined in the source against the number pytest collects.

This is not hypothetical: ``test_cov_agent_bench.py`` defined twelve class
names twice, so twenty tests had never executed while the file reported a
clean pass. Renaming the shadowed definitions restored collection from 158 to
178 tests, and all 178 pass.

The checks below assert on source structure only. They read no simulation
code, launch no MODFLOW run, and depend on no environment state.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_TEST_DIR = _REPO_ROOT / "flopyarcade" / "tests"


def _test_files() -> list[Path]:
    """Every test module in the suite, sorted for deterministic output."""
    return sorted(_TEST_DIR.glob("test_*.py"))


def _shadowed_module_level_defs(source: str) -> list[tuple[str, list[int]]]:
    """Return ``[(name, [lineno, ...]), ...]`` for names bound more than once.

    Only module-level bindings are inspected; nested classes and helpers may
    legitimately repeat a name inside an enclosing scope.
    """
    tree = ast.parse(source)
    seen: dict[str, list[int]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            names: list[str] = [node.name]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            names = [node.name]
        else:
            continue
        for name in names:
            seen.setdefault(name, []).append(node.lineno)
    return sorted((name, linenos) for name, linenos in seen.items() if len(linenos) > 1)


def _shadowed_test_methods(source: str) -> list[tuple[str, str, list[int]]]:
    """Return ``[(class, method, [lineno, ...]), ...]`` for duplicate test methods.

    A repeated ``def test_x`` inside one class shadows the earlier body in the
    same way as a repeated module-level name.
    """
    tree = ast.parse(source)
    found: list[tuple[str, str, list[int]]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        seen: dict[str, list[int]] = {}
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name.startswith("test"):
                seen.setdefault(child.name, []).append(child.lineno)
        for name, linenos in seen.items():
            if len(linenos) > 1:
                found.append((node.name, name, linenos))
    return sorted(found)


def _describe_module_level(rows: list[tuple[str, list[int]]]) -> str:
    return "; ".join(f"{name} at lines {linenos}" for name, linenos in rows)


def _describe_methods(rows: list[tuple[str, str, list[int]]]) -> str:
    return "; ".join(f"{cls}.{method} at lines {linenos}" for cls, method, linenos in rows)


def test_the_suite_has_test_modules_to_check() -> None:
    """Guard against a vacuous pass if the test directory is ever not found.

    An empty scan would make every check below trivially true, which is the
    failure mode a structural guard must not have.
    """
    files = _test_files()
    assert _TEST_DIR.is_dir(), f"test directory missing: {_TEST_DIR}"
    assert len(files) > 100, f"suspiciously few test modules discovered: {len(files)}"


def test_every_test_module_parses() -> None:
    """A test module that cannot be parsed is a test module that cannot run."""
    unparsable: list[str] = []
    for path in _test_files():
        try:
            ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            unparsable.append(f"{path.relative_to(_REPO_ROOT)}:{exc.lineno}: {exc.msg}")
    assert not unparsable, "unparsable test modules:\n  " + "\n  ".join(unparsable)


def test_no_shadowed_module_level_test_definitions() -> None:
    """No test class or module-level test function may be defined twice."""
    offenders: list[str] = []
    for path in _test_files():
        rows = _shadowed_module_level_defs(path.read_text(encoding="utf-8"))
        if rows:
            offenders.append(f"{path.relative_to(_REPO_ROOT)}: {_describe_module_level(rows)}")
    assert not offenders, (
        "duplicate module-level test definitions shadow earlier ones, so those "
        "tests are never collected:\n  " + "\n  ".join(offenders)
    )


def test_no_shadowed_test_methods_within_a_class() -> None:
    """No two test methods inside one class may share a name."""
    offenders: list[str] = []
    for path in _test_files():
        rows = _shadowed_test_methods(path.read_text(encoding="utf-8"))
        if rows:
            offenders.append(f"{path.relative_to(_REPO_ROOT)}: {_describe_methods(rows)}")
    assert not offenders, (
        "duplicate test methods inside a class shadow earlier ones:\n  "
        + "\n  ".join(offenders)
    )


#: Line numbers asserted below refer to each fixture as written: the first
#: character of the string is the first code line, i.e. line 1. The first draft
#: of these fixtures began with a newline, which shifted every expectation by
#: one and made the guard fail on itself -- kept as a reminder that these
#: numbers are load-bearing.

#: A planted module-level class collision of exactly the shape that caused the
#: original silent test loss.
_DUPLICATE_CLASS_MODULE = """class TestWidget:
    def test_first(self):
        pass


class TestOther:
    def test_kept(self):
        pass


class TestWidget:
    def test_second(self):
        pass
"""

#: A planted collision between two module-level test functions of one name.
_FUNCTION_COLLISION_MODULE = """def test_alpha():
    pass


def test_beta():
    pass


def test_alpha():
    pass
"""

#: A planted duplicate test method inside one class.
_DUPLICATE_METHOD_MODULE = """class TestWidget:
    def test_first(self):
        pass

    def test_second(self):
        pass

    def test_first(self):
        pass
"""


def test_detector_catches_a_duplicate_class() -> None:
    """The class check must reject the defect it exists to prevent."""
    rows = _shadowed_module_level_defs(_DUPLICATE_CLASS_MODULE)
    assert rows == [("TestWidget", [1, 11])], rows


def test_detector_catches_a_duplicate_function() -> None:
    """The function check must reject a repeated module-level test name."""
    rows = _shadowed_module_level_defs(_FUNCTION_COLLISION_MODULE)
    assert rows == [("test_alpha", [1, 9])], rows


def test_detector_accepts_clean_modules() -> None:
    """Distinct test names must not be reported."""
    clean = """class TestWidget:
    def test_a(self):
        pass


class TestOther:
    def test_b(self):
        pass


def test_c():
    pass
"""
    assert _shadowed_module_level_defs(clean) == []
    assert _shadowed_test_methods(clean) == []


def test_duplicate_helper_classes_are_reported_too() -> None:
    """The check is name-based, not test-aware.

    A repeated module-level class name shadows the earlier binding exactly
    like a repeated test class, so it is reported even when neither
    definition holds tests. An earlier draft of this module used two
    ``class Helper`` fixtures inside a module asserted to be clean, which is
    what this test documents.
    """
    rows = _shadowed_module_level_defs(
        "class Helper:\n    pass\n\n\nclass Helper:\n    pass\n"
    )
    assert rows == [("Helper", [1, 5])], rows


def test_detector_catches_a_duplicate_method() -> None:
    """The method check must reject a repeated test method in one class."""
    rows = _shadowed_test_methods(_DUPLICATE_METHOD_MODULE)
    assert rows == [("TestWidget", "test_first", [2, 8])], rows


def test_duplicate_non_test_methods_are_ignored() -> None:
    """Only test methods are checked inside a class.

    Repeated private helpers do not lose coverage, so reporting them would
    be noise rather than a defect.
    """
    rows = _shadowed_test_methods(
        "class Helper:\n"
        "    def helper(self):\n"
        "        pass\n"
        "\n"
        "    def helper(self):\n"
        "        pass\n"
    )
    assert rows == [], rows


def test_messages_name_the_offending_lines() -> None:
    """A guard that only fails without a location is not actionable."""
    assert "TestWidget at lines [1, 11]" in _describe_module_level(
        _shadowed_module_level_defs(_DUPLICATE_CLASS_MODULE)
    )
    assert "TestWidget.test_first at lines [2, 8]" in _describe_methods(
        _shadowed_test_methods(_DUPLICATE_METHOD_MODULE)
    )