# Changelog

## [0.8.14] - 2026-12-31 - viewer-entry-point-and-parallel-slow-tier

### Fixed
- **`flopyarcade-view3d` was a dangling console script.** `pyproject.toml` declared
  `flopyarcade-view3d = 'flopyarcade.webgl_viewer:main'`, but `webgl_viewer.py` was not
  present, so every installed copy that ran the command failed with
  `ModuleNotFoundError`. This ships the module and its HTML asset, and adds
  `tests/test_entry_points.py` so an entry-point declaration cannot again outlive its
  target.

### Changed
- Slow-tier test workspaces are keyed per pytest worker (`tests/_wskeys.py`). Names are
  collision-free and truncation-safe inside the 15-character budget the model directory
  name is sliced to, which is a prerequisite for running that tier in parallel.
- The `post_merge` slow-tier job runs under `pytest-xdist -n 4`. **Measured gain is small:**
  1925.28 s serial vs 1796.79 s parallel on a 16-vCPU box. `test_play.py` is a single test
  that loops over environment types internally (~1472 s, about 77% of the tier) and cannot
  be split across workers, so parallelism only removes scheduling slack around it.

### Added
- A mypy baseline ratchet: `.mypy_baseline` plus `tools/mypy_ratchet.py`, enforced in
  the required `fast` job against a pinned checker (`mypy==2.4.1`) and with the baseline
  uploaded as an artifact. A checker that is not pinned can move the count on its own and
  defeat the ratchet. Baseline is 132 errors; newly introduced typing violations fail the
  gate instead of accumulating. 11 tests cover unchanged, regressed, updated and
  invalid baselines.

## [0.8.13] - 2026-12-31 - readme-rendering-surfaces

### Fixed
- **Coverage badge reported 0% while Codecov reported 78%.** The badge pinned a branch
  segment, so after the `master` -> `main` rename it stopped matching an uploading branch.
  Use the branch-agnostic endpoint, which has no branch segment that can go stale.
- **PyPI could not render the README images.** `pyproject.toml` already publishes
  `README.md`, so GitHub and PyPI share one source, but PyPI forwards repository-relative
  image paths to its Camo proxy unchanged and Camo returns 404 for them, while every
  absolute URL returns 200. Those targets now use absolute URLs on the rename-proof
  `HEAD` ref.
- **Relative License badge click-through.** Nested badge markup hid a relative target
  that PyPI cannot resolve.

### Added
- `tests/test_readme_status_surfaces.py` (12 tests) so these surfaces cannot regress.

## [0.8.12] - 2026-12-24 - simulator-artifact-autofetch

### Fixed
- **`flopyarcade-fetch` requested a release asset that does not exist.** It built
  `<name>_<tag>.tar.gz` while `tools/publish_artifacts.py` publishes
  `<tag>_<name>.tar.gz`, so every download failed with a 404. Verified: the
  published `v0.8.0_simulators.tar.gz` returns HTTP 200 while the old form 404s.
- **"Artifact already present" was answered per directory instead of per platform.**
  `fetch_artifact()` and `verify_artifact()` treated *any* file under
  `flopyarcade/simulators/` as present, but `win32/` and `win64/` are tracked in
  git. On Linux and macOS a fresh checkout therefore skipped the download while its
  own MODFLOW binaries were absent, and every MODFLOW-backed test died with
  `FileNotFoundError`. Presence is now resolved through `artifact_ready()`, which
  checks the current platform's required payload files.
- **Archives were unpacked one level too deep.** The release tarballs are built
  repo-root-relative (`flopyarcade/simulators/...`), so extracting at the target
  directory double-nested the payload under `simulators/flopyarcade/simulators/`.
  Extraction now stages into a temp directory and copies only the current
  platform's subtree, which also leaves the tracked `win32`/`win64` binaries
  untouched. `tarfile` is pinned to `filter="tar"` so the MODFLOW binaries keep
  their executable bits under Python 3.14.

### Changed
- `verify_artifact()` now reports whether the artifact is usable **on the current
  platform** instead of whether its directory holds any file.
- New `ensure_artifact()`: fetches an artifact on demand and never raises, so a
  network outage degrades to a skip instead of an error. Set
  `FLOPYARCADE_NO_AUTO_FETCH=1` to disable fetching entirely (offline runs, or CI
  that restores the binaries from its own cache).
- `flopyarcade/tests/conftest.py` fetches the simulator binaries at collection
  time, before `requires_modflow` skip markers are evaluated. This is what turns a
  bare checkout into a run that actually exercises MODFLOW.
- `test_convention_golden.py`: the binary guard delegates to `artifact_ready()`,
  and the six tests that construct `FloPyEnv` unguarded now carry `@requires_modflow`.

### Tested
- New `flopyarcade/tests/test_fetch_artifacts.py` — 17 offline tests locking all
  three defects (presence, asset naming, payload layout) without touching the
  network, and passing both with and without `FLOPYARCADE_NO_AUTO_FETCH=1`.
- Golden suite, measured in all three states: **20 passed / 2 skipped** with the
  binaries present; **10 passed / 12 skipped, 0 errors** with them absent and
  fetching disabled; and from a simulated fresh checkout the conftest hook
  downloads the payload (59 MB) and the suite then runs **20 passed / 2 skipped**.
- Whole `flopyarcade/tests` package still collects cleanly (3129 tests).

## [0.8.11] - 2026-12-23 - native-import-noise-guard

### Changed
- **Native TensorFlow/absl startup noise is now silenced at the file-descriptor level.**
  The 0.8.10 environment knobs are necessary but not sufficient: `TF_CPP_MIN_LOG_LEVEL` is read by
  TensorFlow's *absl logger*, which does not exist yet while the native shared libraries load. The
  `WARNING: All log messages before absl::InitializeLog() is called` line and the
  `cuda_dnn.cc` / `cuda_blas.cc` / `computation_placer.cc` / `cudart_stub` lines are written during
  library load, before that logger exists. Measured against TensorFlow 2.21, none of
  `TF_CPP_MIN_LOG_LEVEL`, `ABSL_MIN_LOG_LEVEL`, `TF_ENABLE_ONEDNN_OPTS` or `CUDA_VISIBLE_DEVICES`
  removes them, and a bare `import tensorflow` reproduces the duplicated registration on its own.
  `flopyarcade/__init__.py` now wraps its first TensorFlow import in `_silenceNativeStderr()`, the
  only level that reaches this output. Captured text is replayed when the import fails, when a core
  symbol binds to an `_Unavailable` placeholder, or when `FLOPYARCADE_VERBOSE_IMPORT=1` is set, so
  genuine errors are never hidden. Verified: `python -m flopyarcade.play --envtype 1s-d
  --surrogatesimulator greens --seedenv 42` now prints games with zero native noise lines.
- **Docs.** `docs/troubleshooting.rst` no longer claims `export TF_CPP_MIN_LOG_LEVEL=3` fixes these
  lines; it documents the guard and the `FLOPYARCADE_VERBOSE_IMPORT=1` opt-out instead.

### Tests
- `TestNativeImportNoiseGuard` (3 tests): runs the import in a subprocess and asserts no native
  TF/absl marker leaks, that fd 2 is restored afterwards, and that the verbose opt-out flag works.

## [0.8.10] - 2026-12-22 - cli-verdict-and-native-log-knobs

### Fixed
- **CLI win/loss verdict was wrong.** `arcade._finalize_game` prints
  `'won' if self.env.success else 'lost'`, but nothing in the game-outcome path ever set
  `success`; it stayed `False` from `env_base.__init__`, so every finished episode was
  announced as lost. For `1s-d` the documented objective is the particle reaching the
  EASTERN boundary, the only done-site that does not call `update_reward_on_fail()`.
  `_check_eastern_boundary` now sets `self.success = True`, and `reset()` clears it per
  episode so it cannot leak across games. Measured, `1s-d --seedenv 42 --ngames 1`:
  MODFLOW `lost ... 801 points` -> `won ... 801 points`, greens `lost ... 806` ->
  `won ... 806`; identical step counts (51), so verdict semantics only.
- **Native TensorFlow/absl log noise.** `TF_CPP_MIN_LOG_LEVEL=3` and
  `TF_ENABLE_ONEDNN_OPTS=0` are set at the top of `flopyarcade/__init__.py`, before
  tensorflow is first imported - the supported mechanism for the TF C++ family
  (cpu_feature_guard, cuda_dnn/cuda_blas/computation_placer). The absl pre-init WARNING
  and `cudart_stub` lines come from native code at library load and cannot be silenced
  from Python.

### Tests
- `test_convention_golden.py::TestCLIVerdictPredicate` (6 tests) locks the verdict
  predicate: the eastern-boundary done-site must claim success, and each failure
  done-site (western/northern/southern/max-steps) must terminate WITHOUT claiming it.

## [0.8.9] - 2026-12-21 - white-line-anchoring-and-continuous-envtypes

### Fixed
- **White best-travel-path line wandered under surrogate mode.** `render.py` draws the ideal
  trajectory as a horizontal line at the SCALAR `self.particleY` (x spans `minX .. minX+extentX`),
  and `modpath_runner` (the MODFLOW reference) fixes `particleX`/`particleY` once at particle
  release and never overwrites them. Both surrogate solvers overwrote those two attributes every
  step, so the white line moved with the particle. Surrogate solvers now keep `particleX`/`particleY`
  spawn-anchored exactly like MODFLOW.
- **numba advanced physics from a mirrored-X convention.** `numba_solver` fed `_advect_particle` the
  `particleX` value (`extentX - coords_x`, i.e. mirrored) instead of `particleCoords`. It now reads
  the live position from `particleCoords`, the convention `direct_solver` and MODFLOW use. Measured:
  pristine numba terminated at step 1 for every 1s-d seed (degenerate); it now runs real episodes
  (194-200 steps) and its 1-step heads match MODFLOW to max 2.2e-4 / rmse 1.0e-4.
- **`1s-c` / `1r-c` could not be constructed with a scalar action.** Their handler
  (`actions.update_action_1c`) indexes `action[0..n-1]`, so a scalar action raised
  `TypeError: 'int' object is not subscriptable`. Scalar actions are now normalized to the declared
  Box width at the single `setActionValue` dispatch boundary; vector actions are unchanged.

### Measured (1s-d, 100x100, action 0)
- White-line polyline data (`minX`, `minX+extentX`, `particleY`, `particleY`) max-abs-diff vs
  MODFLOW = 0.000e+00 for seeds 1/7/42/123 in `none`, `greens`, `numba` AND `direct`; unique
  `particleY` values per episode = 1 in every mode (was 10 in the surrogate modes)
- 1-step head parity vs MODFLOW: `greens` max 1.79e-4 .. 1.83e-4 (rmse 9.8e-5 .. 1.02e-4) for
  seeds 1/7/42/123 — identical to 0.8.8, so `none`/`greens` physics is untouched; numba max
  2.21e-4 .. 2.25e-4; `direct` == `greens`
- Episode steps: `none` 6/15/23/17, `greens` 6/16/23/17, `direct` 6/16/23/17 (unchanged from 0.8.8)
- `1s-c`/`1r-c` construct and step at 10x10 and 100x100 for `solver_backend` in
  {`mf2005`,`numba`,`direct`} with scalar AND vector actions; head std 1.14-25.7 (non-degenerate)
- Fast tier: 5 failed / 2667 passed / 2 skipped / 182 deselected — failures are exactly the
  documented pre-existing `test_solver_parity` set. Zero NEW failures.

### Tests
- `test_convention_golden.py`: +6 tests — white-line anchoring (`particleY` unique == 1 for
  numba/direct and equality with the MODFLOW reference), `1s-c`/`1r-c` scalar+vector
  construct-and-step with non-degenerate heads, and the numba live-position convention
  (`particleX`/`particleY` stay at the spawn value while `particleCoords` advances).

## [0.8.8] - 2026-12-21 - numba-convention-parity

### Fixed
- **CHD north/south array-row binding was inverted (numba solver).** `numba_solver.run_numba_solver`
  imposed `chd_n = actionValueNorth` / `chd_s = actionValueSouth` — the opposite of MODFLOW's
  array-row binding (row 0 = `actionValueSouth`, last row = `actionValueNorth`, see the `strt`
  setup in `env_base.py`). Now bound by array row, matching `run_direct_solver` (0.8.7) and MODFLOW.
- **WEL sink index off by one row AND column (numba solver).** `wellCellRow`/`wellCellColumn` are
  flopy 1-BASED cells; the PCG kernel indexes the INTERIOR array where interior `i` maps to
  full-grid row `i + 1`, so the interior index must be `wellCellRow - 2` (old code used
  `wellCellRow - 1`, displacing the pumping well by one row and one column). Helper wells fixed
  identically. Measured: numba-vs-direct max-abs-diff 107.08 (10x10) -> 1.2e-5; 100x100 -> 5.8e-5.

### Measured (1s-d, seed 42, 1 step, action 0)
- numba vs MODFLOW, 100x100: max-abs-diff 2.25e-4, rmse 1.0e-4; boundary rows agree to 3e-6
- direct vs MODFLOW, 100x100: max 1.80e-4, rmse 9.8e-5 (unchanged from 0.8.7)
- numba vs direct: 10x10 max 1.2e-5, 100x100 max 5.8e-5
- Fast tier: 7 failed / 2906 passed / 2 skipped / 182 deselected. Failures = documented
  pre-existing set (5 test_solver_parity + 1 test_c12_sphinx_docs) plus 1 test_cov_envbase
  failure verified identical on pristine ab3eabf. test_solvers_coverage: 0 failures.

### Tests
- `test_convention_golden.py`: +3 numba locks — head field numba-vs-direct < 1e-3,
  numba-vs-MODFLOW < 1e-3, and the 1-based wellCellRow/Column -> 0-based WEL index mapping.

## [0.8.7] - 2026-12-21 - well-index-and-chd-binding-parity

### Fixed
- **WEL6 sink was one cell off (direct solver).** `FloPyEnv.wellCellRow`/`wellCellColumn`
  are flopy 1-BASED cell numbers (same convention as `modflow_runner._createWellPackage`,
  which converts with `l-1, r-1, c-1`). `direct_solver._collect_wells` used them raw as
  0-based, displacing the pumping well by one row and one column. Now mapped with
  `wr = self.wellCellRow - 1`, `wc = self.wellCellColumn - 1`.
- **CHD north/south array-row binding was inverted (direct solver).** MODFLOW binds array
  row 0 to `actionValueSouth` and the last row to `actionValueNorth` (see the `strt` setup in
  `env_base.py`). `run_direct_solver` imposed the opposite pair, transposing the two
  Dirichlet edge values. `chd_north` now reads `actionValueSouth` and `chd_south` reads
  `actionValueNorth`; the local names are deliberately array-row-oriented and carry a comment.

### Verification
- 1s-d 100x100, 1 step, action 0, surrogate `none` vs `greens`: head max-abs-diff / rmse =
  0.000180/0.000099 (seed 1), 0.000183/0.000102 (7), 0.000180/0.000098 (42),
  0.000179/0.000098 (123). Before the fixes: max-diff 2.3047 / rmse 1.0879 (seed 42).
- New fast-tier golden test `flopyarcade/tests/test_convention_golden.py` (4 tests) locks both
  conventions: head-field surrogate-vs-MODFLOW max-abs-diff < 1e-3, CHD row binding, the
  1-based well index mapping, and the WEL6 cell MODFLOW actually writes.

## [0.8.6] - 2026-12-20 - surrogate-advection-porosity

### Fixed
- **Surrogate particle travel was n_e=1x too slow.** `direct_solver._direct_advect_particle`
  and `numba_solver._advect_particle` advected with the bare Darcy flux q = -K*grad(h)
  (specific discharge), while MODPATH advects the seepage (pore) velocity v = q / n_e
  with `prsity=0.2`. Both solvers now use the seepage velocity, so surrogate particle
  travel matches MODPATH per step. Ruled out as causes by measurement: time step (dt is
  1.0 in both paths; forcing dt=perlen=2.0 degraded alignment) and the well singularity.
- **CHD boundary gradient term.** The advection stencil clamped boundary cells to the
  nearest interior head, which zeroed the boundary-parallel gradient for particles sitting
  on a CHD boundary. The stencil now uses the true CHD head.

### Verification
- 1s-d seed 42: surrogate steps 33 -> 13-14 (MODFLOW 23), travel ratio 0.742 -> 0.787,
  trajectory RMSE (index-matched) 18.77 -> 9.88.
- 3s-d seed 42: surrogate 57 steps vs MODFLOW 57 (travel ratio 1.0031).
- 4s-d seed 42: surrogate 36 steps vs MODFLOW 33 (travel ratio 1.0212).
- Surrogate tests: 25 passed. Surrogate + regression suite: 165 passed.
  `test_solver_parity.py` failure set is unchanged from the pristine tree (pre-existing).

## [Unreleased] — solver-dispatch + cli + ci-deps

### Added
- **Numba PCG and Direct SuperLU solvers** wired into `FloPyEnv` dispatch (`solver_backend='numba'` or `'direct'`). Both are actual PDE solutions (not surrogates) that eliminate MODFLOW subprocess overhead. 35 tests, validation notebook included.
- **`--solver-backend` CLI flag** in `play.py` (choices: `numba`, `direct`) with full pass-through via `FloPyArcade` to `FloPyEnv`. 8 tests. (#150)
- **InMemoryFS** feature bullet + Performance Note section in README documenting the 3-layer I/O model and BMI/xmipy recommendation.

### Fixed
- **CHD coefficient bug** in `direct_solver.py`: transmissivity terms used `K*d` instead of `K/d^2`. Cross-solver agreement now < 0.5x scale on 10x10 grid.
- **PCG CHD double-counting** in `numba_solver.py`: residual now verified < b_norm.
- **`solver_backend=None`** from arcade no longer leaks into `env_config`; normalized to `'mf2005'` default.

### Changed
- **CI action bumps** (dependabot): `setup-python` 5 to 7, `download-artifact` 4 to 8, `checkout` 4 to 7, `upload-artifact` 4 to 7, `codecov-action` 4 to 7. (#145-#149)

### Verification
- Solver coverage: **35 passed** (0.52 s)
- CLI flag tests: **8 passed** (0.17 s)
- Dispatch routing: **6 passed**
- Full fast suite: **2422 passed, 1 skipped, 0 failed**

## [Previous] — fix/render-repaint-overlay

### Fixed
- **Canvas freeze in manual-control mode**: `renderUserInterAction()` never called `canvas.draw()` after `waitforbuttonpress()`, so the 2D window stayed on frame 0 forever. Added `canvas.draw()` + `canvas.flush_events()` per frame.
- **Duplicate key_press_event connections**: `mpl_connect` was called every frame, stacking N callbacks. Guarded with `_key_press_connected` flag so it connects exactly once.
- **O(n) Rectangle patches for inactive ibound cells**: `_plot_environment()` added one `Rectangle` artist per inactive cell (up to 10 000 on large grids) every frame. Replaced with a single masked `pcolormesh` QuadMesh overlay (O(1) artists).

### Verification
- Fast suite: **2420 passed, 1 skipped, 0 failed** (22.8 s)
- Repaint tests: **6 passed** (0.47 s)

## [Previous] — fix/main-test-failures

### Fixed
- **CI pipeline dead gate**: `test.yml` triggered on `branches: [master]` but the repo uses `main`. CI never ran on PRs. Fixed to `branches: [main]`. (#140)
- **Broken workflow YAML**: `build-standalone.yml` used heredoc-in-heredoc for entry-point creation, producing invalid shell. Replaced with `printf` one-liners. `build-mac-prototype.yml` checked out `ref: master` (nonexistent) — fixed to `ref: main`. (#140)
- **Stale surrogate test**: `test_setup_env_surrogate` in `test_cov_play_rl.py` passed a string name to `FloPyEnvSurrogate` (wrong path). Split into `test_setup_env_string_surrogate` and `test_setup_env_object_surrogate`. (#140)
- **Missing mock attribute**: `make_env()` in `test_cov_envbase.py` lacked the `surrogate` instance attribute that `_reset_other` reads. Added `'surrogate': 'none'` default. (#140)
- **Ray RLlib tests fail in constrained environments**: 4 tests in `test_rllib_cpu.py` crash with `ActorDiedError` when Ray workers are OOM-killed. Added memory guard and `_safe_tune_run()` wrapper. (#140)

### Verification
- Fast suite: **2414 passed, 1 skipped, 0 failed** (22.7 s)
- RLlib suite: **2 passed, 4 skipped** (graceful, 55.9 s)
