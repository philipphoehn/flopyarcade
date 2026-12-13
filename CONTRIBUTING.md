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
