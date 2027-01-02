# FloPyArcade Roadmap

## v0.8.0 (Now)

| # | Item | Acceptance | Effort | Status |
|---|------|-----------|--------|--------|
| 1 | Eject binaries from Git (Git LFS / release artifacts) | Clone < 50 MB; `flopyarcade-fetch --all` works | M | **In progress** |
| 2 | Remove `pathos` dependency | `grep -r pathos flopyarcade/` returns 0; all tests pass | S | **Done** |
| 3 | Ruff CI gate | `ruff check .` exits 0 in CI; 0 new violations in PRs | S | **Done** |
| 4 | Full Sphinx docs + tutorials | `flopyarcade.readthedocs.io` builds; 3 tutorials render | M | **Done** |
| 5 | Sync `__version__` to single source | `import flopyarcade; flopyarcade.__version__` matches `pyproject.toml` | S | **Done** |
| 6 | Remove `__init__.py` import-time side effects | `import flopyarcade` in read-only env succeeds without unzip | M | Pending |

## v0.9.0 (Next)

| # | Item | Acceptance | Effort |
|---|------|-----------|--------|
| 7 | Split `env_base.py` further | No source file > 800 lines | L |
| 8 | Type hints on public API | `mypy --strict flopyarcade/__init__.py` passes | M |
| 9 | MyPy `--strict` on core modules (full strict migration) | `mypy --strict` exits 0 on every core module in CI | L |
| 10 | Migrate `test_cov_*` padding tests | All tests verify behaviour, not coverage % | M |
| 11 | Surrogate auto-download CLI | `flopyarcade-fetch --surrogates` + SHA-256 verify | S |
| 12 | `CONTRIBUTING.md` + issue templates | New contributor can run tests in < 10 min | S |
| 13 | Wire Numba PCG + SciPy LU solvers into dispatch | solver_backend=numba or direct routes correctly; 6/6 tests pass | M | Done (feat/solver-dispatch) |

## v1.0.0 (Later)

| # | Item | Acceptance | Effort |
|---|------|-----------|--------|
| 13 | `CODEOWNERS` + 2nd reviewer policy | PRs require 2 approvals | S |
| 14 | Full docs tutorials (5+ guides) | Each tutorial has runnable code | M |
| 15 | Auto-benchmark suite on PR | `bench.yml` runs; results posted as comment | L |
| 16 | Ray 2.x / RLlib API compat | `pip install ray[default]>=2.0` + tests pass | M |
| 17 | Gymnasium 1.x migration | Drop `gymnasium<1.0` support; tests pass | S |
| 18 | Drop Python 3.9/3.10 | CI matrix starts at 3.11; `pyproject.toml` updated | S |
