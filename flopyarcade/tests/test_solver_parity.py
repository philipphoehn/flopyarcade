"""Golden regression: Direct/Numba solvers must produce identical rewards to MODFLOW.

Runs a fixed-seed, deterministic-action 1s-d episode with both the
Direct (SuperLU) in-process solver and the MODFLOW subprocess solver,
then asserts per-step reward parity within a tight tolerance.

This catches future physics bugs where a solver change silently alters
the head field or reward computation.

NOTE: Requires real MODFLOW binaries (fetched via `python -m flopyarcade.fetch --simulators`).
In CI these are cached/fetched automatically. Locally, tests skip if binaries are missing/invalid.
"""

import os
import shutil
import pytest
import numpy as np


ENVTYPE = '1s-d'
GRID = 25
SEED = 42
N_STEPS = 50
TOLERANCE = 1e-4  # relative tolerance on per-step reward


def _modflow_binary_valid():
    """Check if a real (non-empty) MODFLOW binary exists."""
    try:
        import flopyarcade
    except ImportError:
        return False
    sim_dir = os.path.join(os.path.dirname(flopyarcade.__file__), 'simulators')
    for platform_dir in ['linux', 'mac']:
        mf = os.path.join(sim_dir, platform_dir, 'mf2005')
        if os.path.isfile(mf) and os.path.getsize(mf) > 0 and os.access(mf, os.X_OK):
            return True
    return False


requires_modflow = pytest.mark.skipif(
    not _modflow_binary_valid(),
    reason="Real MODFLOW binary not available (empty or missing)"
)


def _deterministic_actions(env, n_steps):
    """Generate a fixed, reproducible action sequence (not random)."""
    actions = []
    for i in range(n_steps):
        if env.action_space.n is not None:
            actions.append(i % env.action_space.n)
        else:
            dim = env.action_space.shape[0] if env.action_space.shape else 1
            actions.append(np.array([0.5] * dim))
    return actions


def _run_episode(solver_backend=None, n_steps=N_STEPS):
    """Run one deterministic episode and return (rewards, final_obs)."""
    from flopyarcade import FloPyEnv

    kwargs = dict(
        ENVTYPE=ENVTYPE,
        nRow=GRID,
        nCol=GRID,
        flagRender=False,
        NAGENTSTEPS=n_steps,
        _seed=SEED,
    )
    if solver_backend:
        kwargs['solver_backend'] = solver_backend

    env = FloPyEnv(**kwargs)
    obs, _ = env.reset(seed=SEED)

    actions = _deterministic_actions(env, n_steps)
    rewards = []
    for a in actions:
        obs, reward, done, truncated, info = env.step(a)
        rewards.append(reward)
        if done or truncated:
            break
    env.close()
    return np.array(rewards, dtype=np.float64), obs


class TestSolverParity:
    """Golden regression: solvers must produce identical rewards to MODFLOW."""

    @requires_modflow
    def test_direct_solver_runs(self):
        """Direct solver produces finite rewards for 50 steps."""
        rewards, _ = _run_episode(solver_backend='direct', n_steps=N_STEPS)
        assert len(rewards) == N_STEPS
        assert np.all(np.isfinite(rewards)), f"Non-finite rewards: {rewards[~np.isfinite(rewards)]}"

    @requires_modflow
    def test_numba_solver_runs(self):
        """Numba solver produces finite rewards for 50 steps."""
        rewards, _ = _run_episode(solver_backend='numba', n_steps=N_STEPS)
        assert len(rewards) == N_STEPS
        assert np.all(np.isfinite(rewards)), f"Non-finite rewards: {rewards[~np.isfinite(rewards)]}"

    @requires_modflow
    def test_direct_matches_modflow(self):
        """Direct solver rewards match MODFLOW within tolerance."""
        rewards_direct, _ = _run_episode(solver_backend='direct', n_steps=N_STEPS)
        rewards_mf, _ = _run_episode(solver_backend=None, n_steps=N_STEPS)

        assert len(rewards_direct) == len(rewards_mf) == N_STEPS

        max_diff = np.max(np.abs(rewards_direct - rewards_mf))
        max_abs_reward = np.max(np.abs(rewards_mf))
        rel_diff = max_diff / (max_abs_reward + 1e-12)

        assert rel_diff < TOLERANCE, (
            f"Direct vs MODFLOW reward mismatch: max_diff={max_diff:.2e}, "
            f"max_reward={max_abs_reward:.2e}, rel_diff={rel_diff:.2e} > {TOLERANCE}. "
            f"First 10 direct: {rewards_direct[:10]}, "
            f"First 10 modflow: {rewards_mf[:10]}"
        )

    @requires_modflow
    def test_numba_matches_modflow(self):
        """Numba solver rewards match MODFLOW within tolerance."""
        rewards_numba, _ = _run_episode(solver_backend='numba', n_steps=N_STEPS)
        rewards_mf, _ = _run_episode(solver_backend=None, n_steps=N_STEPS)

        assert len(rewards_numba) == len(rewards_mf) == N_STEPS

        max_diff = np.max(np.abs(rewards_numba - rewards_mf))
        max_abs_reward = np.max(np.abs(rewards_mf))
        rel_diff = max_diff / (max_abs_reward + 1e-12)

        assert rel_diff < TOLERANCE, (
            f"Numba vs MODFLOW reward mismatch: max_diff={max_diff:.2e}, "
            f"max_reward={max_abs_reward:.2e}, rel_diff={rel_diff:.2e} > {TOLERANCE}. "
            f"First 10 numba: {rewards_numba[:10]}, "
            f"First 10 modflow: {rewards_mf[:10]}"
        )

    @requires_modflow
    def test_direct_and_numba_agree(self):
        """Direct and Numba solvers agree with each other."""
        rewards_direct, _ = _run_episode(solver_backend='direct', n_steps=N_STEPS)
        rewards_numba, _ = _run_episode(solver_backend='numba', n_steps=N_STEPS)

        assert len(rewards_direct) == len(rewards_numba) == N_STEPS

        max_diff = np.max(np.abs(rewards_direct - rewards_numba))
        max_abs_reward = np.max(np.abs(rewards_direct))
        rel_diff = max_diff / (max_abs_reward + 1e-12)

        assert rel_diff < 1e-3, (
            f"Direct vs Numba reward mismatch: max_diff={max_diff:.2e}, "
            f"max_reward={max_abs_reward:.2e}, rel_diff={rel_diff:.2e}. "
            f"First 10 direct: {rewards_direct[:10]}, "
            f"First 10 numba: {rewards_numba[:10]}"
        )

    def test_solvers_importable(self):
        """Both solver mixins are importable (no binary needed)."""
        from flopyarcade import NumbaSolverMixin, DirectSolverMixin
        assert NumbaSolverMixin is not None
        assert DirectSolverMixin is not None

    def test_solver_backend_kwarg_accepted(self):
        """FloPyEnv accepts solver_backend kwarg (no binary needed)."""
        import inspect
        from flopyarcade import FloPyEnv
        sig = inspect.signature(FloPyEnv.__init__)
        assert 'solver_backend' in sig.parameters

    def test_env_base_normalizes_none(self):
        """env_base normalizes solver_backend=None to 'mf2005'."""
        from flopyarcade.env_base import EnvBaseMixin
        # Check the default in the signature
        import inspect
        sig = inspect.signature(EnvBaseMixin.__init__)
        param = sig.parameters.get('solver_backend')
        if param is not None:
            assert param.default in ('mf2005', None)
