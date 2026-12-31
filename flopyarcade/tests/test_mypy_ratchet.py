"""The typing ratchet must never trust a checker that did not run.

``tools/mypy_ratchet.py`` turns the project's existing typing debt into a
one-way ratchet: lowering ``.mypy_baseline`` is always allowed, raising it is
an explicit reviewed change, and the baseline is only ever rewritten from a
mypy run that actually completed. The tool's own docstring records why that
distinction is the whole point -- a crashed checker used to emit a single
``: error:`` line, which the previous counter read as "one error" and happily
lowered the recorded debt to.

These tests drive ``classify`` and ``main`` through the seams the tool already
exposes for that reason, so they need neither mypy nor a second interpreter
and stay deterministic. ``run_mypy`` and ``BASE`` are replaced per case, which
also keeps them from touching the committed baseline.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
TOOL = _ROOT / "tools" / "mypy_ratchet.py"
BASELINE = _ROOT / ".mypy_baseline"


def _load_tool():
    """Load the tool by path; ``tools/`` is excluded from the installed package."""
    spec = importlib.util.spec_from_file_location("_mypy_ratchet_under_test", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _mypy_output(count):
    """A plausible mypy transcript carrying exactly ``count`` error lines."""
    body = "".join(f"mod{i}.py:1: error: boom  [misc]\n" for i in range(count))
    return body + f"Found {count} errors\n"


def _run(tmp_path, monkeypatch, capsys, output, exit_code, baseline):
    """Run ``main()`` against a stubbed mypy and a throwaway baseline file.

    Returns ``(returncode, recorded_baseline_or_None, stdout)``.
    """
    ratchet = _load_tool()
    base = tmp_path / ".mypy_baseline"
    if baseline is not None:
        base.write_text(f"{baseline}\n")
    monkeypatch.setattr(ratchet, "BASE", base)
    monkeypatch.setattr(ratchet, "run_mypy", lambda: (output, exit_code))
    returncode = ratchet.main()
    stdout = capsys.readouterr().out
    recorded = base.read_text().strip() if base.exists() else None
    return returncode, recorded, stdout


_TRACEBACK_ONLY = 'Traceback (most recent call last):\n  File "mypy", line 1\n'

# Guarded on the tool's presence rather than skipped: an installed tree with no
# ``tools/`` directory collects zero cases here instead of spending one of the
# suite's budgeted skip marks (the pattern test_entry_points.py already uses).
_CASES = []
if TOOL.is_file():
    _CASES = [
        pytest.param(
            _mypy_output(7), 1, 7, 0, "7", "stable at 7",
            id="stable-baseline",
        ),
        pytest.param(
            _mypy_output(8), 1, 7, 1, "7", "8 > baseline 7",
            id="regression-fails-and-never-raises-the-baseline",
        ),
        pytest.param(
            _mypy_output(5), 1, 7, 0, "5", "baseline lowered to 5",
            id="debt-may-fall",
        ),
        pytest.param(
            _mypy_output(3), 1, None, 0, "3", "initialised at 3",
            id="first-run-initialises",
        ),
        pytest.param(
            _TRACEBACK_ONLY, 2, 7, 2, "7", "ABORTED",
            id="unrunnable-exit-code",
        ),
        pytest.param(
            _mypy_output(1) + "errors prevented further checking\n", 1, 7, 2, "7", "ABORTED",
            id="unrunnable-checker-marker",
        ),
    ]


@pytest.mark.parametrize(
    "output, exit_code, baseline, expected_rc, expected_baseline, expected_text",
    [case.values for case in _CASES],
    ids=[case.id for case in _CASES],
)
def test_ratchet_outcomes(
    output, exit_code, baseline, expected_rc, expected_baseline, expected_text,
    tmp_path, monkeypatch, capsys,
):
    """The ratchet's four verdicts, plus both ways a checker can be untrustworthy."""
    returncode, recorded, stdout = _run(
        tmp_path, monkeypatch, capsys, output, exit_code, baseline
    )
    assert returncode == expected_rc
    assert recorded == expected_baseline
    assert expected_text in stdout


_CLASSIFY_CASES = []
if TOOL.is_file():
    _CLASSIFY_CASES = [
        pytest.param(
            "f.py:1: error: a\nf.py:2: error: b\nFound 2 errors\n", 1, None, 2,
            id="counts-error-lines",
        ),
        # Deliberately not fatal: a routine missing stub also appears in
        # healthy runs, and treating it as fatal aborted a valid measurement.
        pytest.param(
            'f.py:1: error: Cannot find implementation or library stub for "x"  '
            '[import-untyped]\nFound 1 error\n',
            1, None, 1,
            id="missing-stub-is-not-fatal",
        ),
        pytest.param(
            "Success: no issues found\n", 0, None, 0,
            id="clean-run",
        ),
        pytest.param(
            "Duplicate module named flopyarcade\n", 1,
            "Duplicate module named", 0,
            id="duplicate-module-is-fatal",
        ),
    ]


@pytest.mark.parametrize(
    "output, exit_code, expected_fatal, expected_count",
    [case.values for case in _CLASSIFY_CASES],
    ids=[case.id for case in _CLASSIFY_CASES],
)
def test_classify(output, exit_code, expected_fatal, expected_count):
    """Counting and fatality are decided together, before any baseline is read."""
    ratchet = _load_tool()
    fatal, count = ratchet.classify(output, exit_code)
    assert fatal == expected_fatal
    assert count == expected_count


def _committed_baseline() -> dict:
    """Map the baseline path to its text; empty outside a source checkout."""
    if not BASELINE.is_file():
        return {}
    return {BASELINE: BASELINE.read_text()}


@pytest.mark.parametrize("path", sorted(_committed_baseline()))
def test_committed_baseline_is_a_positive_integer(path):
    """``main()`` does ``int(raw)``, so a malformed baseline would crash the gate."""
    raw = _committed_baseline()[path].strip()
    assert raw.isdigit(), f".mypy_baseline must hold an integer, got {raw!r}"
    assert int(raw) > 0, "a zero budget would make the gate vacuous"
