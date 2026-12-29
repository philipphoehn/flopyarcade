#!/usr/bin/env python3
"""Test hygiene gate for the CI required check.

A suite can be green for the wrong reason. Two patterns hide real defects and
make an auto-merge gate meaningless:

* ``xfail`` that is not strict -- the test passes forever, so a bug that gets
  fixed is never noticed and the xfail becomes permanent furniture.
* ``skip``/``skipif`` with no budget -- a missing artifact or dependency
  silently deletes coverage instead of failing the run.

This script counts both surfaces and fails when they grow past an explicit
budget, and it fails when a test file is selected by no tier (silently
untested). Budgets are lowered when a defect closes; raising one is a
deliberate, review-visible act.

Usage:
    python tools/check_test_hygiene.py
    python tools/check_test_hygiene.py --report
"""

from __future__ import annotations

import argparse
import ast
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = REPO_ROOT / "flopyarcade" / "tests"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "test.yml"

# Budgets measured against this tree on 2026-12-28. Lower them when a defect
# closes. Do not raise them to silence a failure.
MAX_XFAIL_SITES = 4
MAX_NONSTRICT_XFAIL_SITES = 4
MAX_SKIP_MARKS = 58  # measured on this tree: 23 skipif + 35 pytest.skip call sites

# A non-strict xfail must name the thing being tracked, so it cannot rot.
# Only these jobs are the merge gate. ``flakes`` is advisory and
# ``post_merge`` runs after the merge, so neither may mask a gap.
REQUIRED_PYTEST_JOBS = ("fast", "isolated")

TRACKER_HINTS = ("PARITY_NOTES", "https://github.com", "http://")

MARKERS = {
    "xfail": "xfail",
    "skip": "skip",
    "skipif": "skip",
}


def _dotted(node: ast.AST) -> str:
    """Return ``pytest.mark.xfail`` as a dotted string, or an empty string."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _is_marker(node: ast.AST, leaf: str) -> bool:
    name = _dotted(node)
    return name == leaf or name.endswith("." + leaf) or name == "pytest.mark." + leaf


def _const_str(node: ast.AST | None) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        chunks = []
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                chunks.append(part.value)
        return "".join(chunks)
    return ""


def scan() -> tuple[list[dict], int]:
    """Return (xfail sites, skip-mark count) for the test tree."""
    xfail_sites: list[dict] = []
    skip_marks = 0
    for path in sorted(TEST_DIR.glob("test_*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for leaf, kind in MARKERS.items():
                if not _is_marker(node.func, leaf):
                    continue
                rel = f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
                if kind == "skip":
                    skip_marks += 1
                else:
                    kwargs = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                    strict_node = kwargs.get("strict")
                    strict = not isinstance(strict_node, ast.Constant) or bool(strict_node.value)
                    reason = _const_str(kwargs.get("reason"))
                    xfail_sites.append(
                        {
                            "where": rel,
                            "strict": strict,
                            "tracked": any(h in reason for h in TRACKER_HINTS),
                        }
                    )
    return xfail_sites, skip_marks


def _pytest_argv(run: str) -> list[str] | None:
    """Extract the pytest argv from a run block, tolerating shell wrappers."""
    try:
        tokens = shlex.split(run, comments=True, posix=False)
    except ValueError:
        return None
    if "pytest" not in tokens:
        return None
    argv = []
    for token in tokens[tokens.index("pytest") + 1:]:
        if token in {";", "|", "&&", "||"}:
            break
        argv.append(token.strip("\"'"))
    return argv


def _job_selection(run: str):
    """Parse one pytest invocation into (selects_dir, positional, ignores, marker).

    Directory selection must be a BARE directory token. Testing the raw run
    string for the substring ``flopyarcade/tests/`` also matches positional
    file paths, which made the isolated tier look like it selected everything
    and silently disabled this whole check.
    """
    argv = _pytest_argv(run)
    if argv is None:
        return None
    selects_dir = any(t.rstrip("/") == "flopyarcade/tests" for t in argv)
    positional = {
        t.split("/")[-1]
        for t in argv
        if t.startswith("flopyarcade/tests") and t.endswith(".py")
    }
    ignores = {
        t.split("=", 1)[1].rstrip("/").split("/")[-1]
        for t in argv
        if t.startswith("--ignore=")
    }
    marker = None
    for index, token in enumerate(argv):
        if token == "-m" and index + 1 < len(argv):
            marker = argv[index + 1]
    return selects_dir, positional, ignores, marker


def check_ignore_coverage() -> list[str]:
    """Every test file a required tier ignores must be run by another required tier.

    The fast tier ignores the render and env-base coverage tests because they
    need isolated execution; the isolated tier runs them positionally. A file
    that every gate tier ignores is silently untested on pull requests -- the
    failure mode that let the coverage badge sit stale for 40 runs.
    """
    try:
        import yaml
    except ImportError:
        return ["pyyaml is required for the ignore-coverage check (pip install pyyaml)"]

    if not WORKFLOW.is_file():
        return [f"missing workflow: {WORKFLOW.relative_to(REPO_ROOT)}"]

    jobs = (yaml.safe_load(WORKFLOW.read_text()) or {}).get("jobs") or {}
    all_tests = {p_.name for p_ in TEST_DIR.glob("test_*.py")}

    runs: dict[str, set[str]] = {name: set() for name in all_tests}
    ignored_by: dict[str, set[str]] = {}

    for job_id in REQUIRED_PYTEST_JOBS:
        job = jobs.get(job_id)
        if job is None:
            return [f"required pytest job '{job_id}' is missing from the workflow"]
        for step in job.get("steps") or []:
            run = step.get("run")
            if not isinstance(run, str):
                continue
            selection = _job_selection(run)
            if selection is None:
                continue
            selects_dir, positional, ignores, marker = selection
            chosen = set(all_tests) if selects_dir else set(positional)
            chosen -= ignores
            if marker is not None:
                slow = {n for n in all_tests if "pytest.mark.slow" in (TEST_DIR / n).read_text()}
                if marker.startswith("not "):
                    chosen -= slow
                else:
                    chosen &= slow
            for name in chosen:
                runs[name].add(job_id)
            for name in ignores & all_tests:
                ignored_by.setdefault(name, set()).add(job_id)

    problems = []
    for name in sorted(ignored_by):
        if not runs[name]:
            problems.append(
                f"{name} is ignored by {sorted(ignored_by[name])} and run by no "
                f"other required tier (silently untested on pull requests)"
            )
    return problems

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true", help="print counts, never fail")
    args = parser.parse_args()

    xfail_sites, skip_marks = scan()
    nonstrict = [s for s in xfail_sites if not s["strict"]]
    untracked = [s for s in nonstrict if not s["tracked"]]
    problems = check_ignore_coverage()

    print(f"xfail sites:        {len(xfail_sites)} / budget {MAX_XFAIL_SITES}")
    print(f"non-strict xfails:  {len(nonstrict)} / budget {MAX_NONSTRICT_XFAIL_SITES}")
    print(f"skip marks:         {skip_marks} / budget {MAX_SKIP_MARKS}")

    for site in nonstrict:
        flag = "tracked" if site["tracked"] else "UNTRACKED"
        print(f"  non-strict: {site['where']}  [{flag}]")

    if len(xfail_sites) > MAX_XFAIL_SITES:
        problems.append(f"{len(xfail_sites)} xfail sites exceeds budget {MAX_XFAIL_SITES}")
    if len(nonstrict) > MAX_NONSTRICT_XFAIL_SITES:
        problems.append(
            f"{len(nonstrict)} non-strict xfails exceeds budget {MAX_NONSTRICT_XFAIL_SITES}"
        )
    if untracked:
        problems.append(
            "non-strict xfail without a tracker reference: "
            + ", ".join(s["where"] for s in untracked)
            + " (add reason= citing PARITY_NOTES.md or an issue URL)"
        )
    if skip_marks > MAX_SKIP_MARKS:
        problems.append(f"{skip_marks} skip marks exceeds budget {MAX_SKIP_MARKS}")

    for problem in problems:
        print(f"::error::{problem}")

    if args.report or not problems:
        print("test hygiene OK")
        return 0
    print(f"test hygiene FAILED ({len(problems)} problem(s))")
    return 1


if __name__ == "__main__":
    sys.exit(main())
