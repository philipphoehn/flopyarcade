#!/usr/bin/env python
"""Fail only if the mypy error count rises above the recorded baseline.

The baseline lives in ``.mypy_baseline``. Lowering it is always allowed;
raising it must be an explicit, reviewed change. This turns the existing
typing debt into a one-way ratchet instead of an ignored failure.

Important: this tool must never lower the baseline when mypy *fails to run*.
A crashed checker used to produce one ': error:' line, which the old counter
read as "only 1 error" and happily lowered the baseline from 302 to 1 -- a
control that rewards a broken checker is worse than no control at all. Exit
codes >= 2 and the "errors prevented further checking" banner are now treated
as fatal: the baseline is left untouched and the process exits non-zero.

Excludes ``build/`` and ``_build/``: a stale packaging/docs tree contains a
duplicate ``flopyarcade/__init__.py``, which mypy rejects outright with
"Duplicate module named" and refuses to check anything.
"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = ROOT / ".mypy_baseline"

# mypy exit codes: 0 = no errors, 1 = errors found, >=2 = the run itself failed.
EXIT_OK = 0
EXIT_ERRORS_FOUND = 1

# Only signals that mypy did not finish type-checking. "Cannot find
# implementation" is deliberately NOT here: it is a routine missing-stub
# message that also appears in healthy runs, and treating it as fatal
# aborted a perfectly valid 302-error measurement.
FATAL_MARKERS = (
    "errors prevented further checking",
    "Duplicate module named",
)

# Stale generated trees; a duplicate package copy inside them aborts mypy.
EXCLUDES = ("^build/", "^_build/")

TARGETS = (".",)


def classify(output: str, exit_code: int):
    """Return ``(fatal_reason, error_count)`` from a mypy run.

    ``fatal_reason`` is a string when the run cannot be trusted as a count.
    Pure function so the failure modes are testable without running mypy.
    """
    count = sum(1 for line in output.splitlines() if ": error:" in line)

    for marker in FATAL_MARKERS:
        if marker in output:
            return marker, count
    if exit_code >= 2:
        return "mypy exited %d (internal failure)" % exit_code, count
    if exit_code not in (EXIT_OK, EXIT_ERRORS_FOUND):
        return "mypy exited %d" % exit_code, count
    return None, count


def run_mypy():
    cmd = [sys.executable, "-m", "mypy"]
    for pattern in EXCLUDES:
        cmd += ["--exclude", pattern]
    cmd += list(TARGETS)
    proc = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True,
    )
    return proc.stdout + proc.stderr, proc.returncode


def main():
    output, exit_code = run_mypy()
    fatal, count = classify(output, exit_code)

    if fatal:
        # Never mutate the baseline: an unrunnable checker is not evidence
        # that the debt fell.
        print("mypy ratchet ABORTED -- mypy did not complete: %s" % fatal)
        print("baseline left unchanged (%s); fix the mypy run before "
              "trusting any count" % (BASE.read_text().strip()
                                      if BASE.exists() else "unset"))
        print("last 5 lines of mypy output:")
        for line in [x for x in output.splitlines() if x.strip()][-5:]:
            print("  %s" % line)
        return 2

    if not BASE.exists():
        BASE.write_text(str(count) + "\n")
        print("mypy baseline initialised at %d errors" % count)
        return 0

    baseline = int(BASE.read_text().strip())
    if count > baseline:
        print("mypy errors increased: %d > baseline %d" % (count, baseline))
        return 1
    if count < baseline:
        BASE.write_text(str(count) + "\n")
        print("mypy errors decreased: baseline lowered to %d" % count)
    else:
        print("mypy errors stable at %d" % count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
