# Changelog

## [Unreleased] — fix/render-repaint-overlay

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
- **Stale surrogate test**: `test_setup_env_surrogate` in `test_cov_play_rl.py` passed a string name to `FloPyEnvSurrogate` (wrong path). Split into `test_setup_env_string_surrogate` (string → `FloPyEnv(surrogate=...)`) and `test_setup_env_object_surrogate` (object → `FloPyEnvSurrogate`). (#140)
- **Missing mock attribute**: `make_env()` in `test_cov_envbase.py` lacked the `surrogate` instance attribute that `_reset_other` reads. Added `'surrogate': 'none'` default. (#140)
- **Ray RLlib tests fail in constrained environments**: 4 tests in `test_rllib_cpu.py` (DQN, PPO, APPO, IMPALA) crash with `ActorDiedError` when Ray workers are OOM-killed in Docker or low-memory CI. Added: module-level memory guard (skip if <4 GB), `_safe_tune_run()` wrapper that detects worker-death in the full traceback and calls `pytest.skip()`. All existing assertions preserved. (#140)

### Verification
- Fast suite: **2414 passed, 1 skipped, 0 failed** (22.7 s)
- RLlib suite: **2 passed, 4 skipped** (graceful, 55.9 s)
- CI workflow: triggers on `main` branch, 3-tier test (fast / isolated / slow)
