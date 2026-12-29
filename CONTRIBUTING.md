# Contributing to FloPyArcade

Thanks for your interest in improving FloPyArcade!

## Development Setup

```bash
# Clone and install in editable mode with dev tools
git clone https://github.com/philipphoehn/flopyarcade.git
cd flopyarcade
pip install -e ".[solvers,dev]"

# Extract MODFLOW binaries (Linux)
cd flopyarcade/simulators && unzip -o simulators_linux.zip && cd -
```

## Running Tests

```bash
# Fast tests (default, excludes slow tier)
pytest flopyarcade/tests/ -m "not slow" -v

# Slow / integration tests
pytest flopyarcade/tests/ -m "slow" -v

# With coverage
pytest flopyarcade/tests/ -m "not slow" --cov=flopyarcade --cov-report=term-missing

# Single test file
pytest flopyarcade/tests/test_actions_bar.py -v
```

## CI gate

Pull requests and pushes to `main` run the gate in `.github/workflows/test.yml`.
The status check literally named `test` is the only one `main` requires.

| Job | Trigger | Blocks merge | Purpose |
| --- | --- | --- | --- |
| Lint and static gate | PR, push | yes | `ruff` plus `tools/check_test_hygiene.py` |
| Tests (fast) | PR, push | yes | everything not marked `slow`, emits `coverage-fast.xml` |
| Tests (isolated mocks) | PR, push | yes | render and env-base coverage tests in isolation |
| `test` | PR, push | **yes, required check** | asserts every required job concluded `success` |
| Flake detection (advisory) | PR | no | runs the fast tier twice and compares failures |
| Coverage report | PR, push | no | verifies a real report exists, then uploads to Codecov |
| Post-merge gate (slow tier) | push, nightly, dispatch | no | runs `-m slow` on `main` after the merge |
| Post-merge alarm | push, nightly | no | files or updates an issue when `main` is red |

Rules this topology enforces:

- **A skip is a failure.** The `test` job fails unless every required job
  reported `success`. A skipped job once let the coverage badge sit stale at
  78% for 40 consecutive runs while every later step never executed.
- **Never gate the `test` job on `needs.<job>.result == 'success' &&`.** That
  condition silently skips the gate it exists to enforce.
- **Artifacts fail closed.** `FLOPYARCADE_NO_AUTO_FETCH=1` disables test-time
  downloading; a separate step verifies this platform's payload and probes the
  simulator ABI before any test runs, so a broken artifact fails in seconds
  instead of turning into skipped MODFLOW tests after a long simulation.
- **Each job caches only what it verifies.** Cache keys are per path set
  (`-full-`, `-lite-`). A shared key once let one job seed a partial cache that
  another job restored as a hit and then skipped fetching.

### xfail and skip discipline

`xfail_strict = true` is set globally in `pyproject.toml`, so an unexpected
XPASS fails the run. Deliberate exceptions must pass `strict=False` and cite a
tracker (`PARITY_NOTES.md` or an issue URL) in `reason=`.
`tools/check_test_hygiene.py` runs in the required lint job and enforces the
budgets:

```bash
python tools/check_test_hygiene.py            # gate: fails over budget
python tools/check_test_hygiene.py --report   # counts only, never fails
```

Lower a budget when a defect closes. Raising one to silence a failure defeats
the gate.

## Reverting a merged change

`main` requires linear history, so every merge is a single squash commit and is
independently revertible:

```bash
git checkout main && git pull
git revert <squash-sha>
git push && gh pr create --fill --base main
```

Do not force-push or rewrite `main`. When `main` is red the post-merge alarm
job files an issue containing the failing run link; revert first, diagnose
second.

## Code Style

- **Linter:** `ruff` (configured in `pyproject.toml`). Run `ruff check .` before committing.
- **Line length:** 120 characters (soft limit).
- **Naming:** Prefer `snake_case` for new code. Legacy `camelCase` / `SCREAMING_SNAKE` identifiers exist in older modules — do not rename them casually.
- **Imports:** Prefer importing from `flopyarcade._core` for shared dependencies to avoid duplication.

## Pull Request Guidelines

1. **Branch naming:** `feat/<short-desc>`, `fix/<short-desc>`, `chore/<short-desc>`.
2. **Tests:** Every bug fix must include a regression test. New features should add tests to `flopyarcade/tests/`.
3. **CI:** All fast tests must pass. Slow tests run on merge.
4. **Changelog:** Add a line to `CHANGELOG.md` under the appropriate version heading.
5. **No binaries:** Do not commit MODFLOW binaries, `.npz` tables, or model checkpoints. Use Git LFS or release artifacts.
6. **Version:** Do not bump `version` in `pyproject.toml` — the maintainer handles releases.

## Issue Reporting

- Use a descriptive title with a `[bug]`, `[feature]`, or `[docs]` prefix.
- Include: Python version, OS, `pip list` output, and minimal reproduction steps.

## License

By contributing, you agree that your contributions will be licensed under the **GNU GPLv3** (see `LICENSE`).
