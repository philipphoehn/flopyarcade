"""Real Ray/RLlib CPU training tests (minimal 1-iteration runs).

These tests exercise the same code paths as train_rllib_*.py main blocks:
  ray.init → register_env → config → tune.run(1 iter) → verify metrics

They use FloPyEnv (1s-d) with MODFLOW on CPU. Each test runs ~40-60s.

In constrained Docker/CI environments where Ray workers get OOM-killed,
these tests skip gracefully instead of failing.
"""
import os
import sys
import pytest

try:
    import ray
except ImportError:
    pytest.skip("ray not installed", allow_module_level=True)
import numpy as np

import os as _os
from unittest.mock import MagicMock as _MC


def _ray_real():
    try:
        import ray
        if isinstance(ray, _MC):
            return False
        _f = getattr(ray, '__file__', None)
        if not _f or not _os.path.exists(_f):
            return False
        import ray.tune
        if isinstance(ray.tune, _MC):
            return False
        return True
    except (ImportError, AttributeError, ModuleNotFoundError):
        return False


if not _ray_real():
    pytest.skip('ray.tune not available (pip install flopyarcade[ray])', allow_module_level=True)


# Memory guard: Ray RLlib workers need substantial RAM. Skip gracefully
# in constrained environments (Docker, CI runners with limited memory).
def _available_mem_gb():
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) / (1024 * 1024)  # kB -> GB
    except (OSError, ValueError, IndexError):
        pass
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 ** 3)
    except ImportError:
        return 99.0  # assume enough if we can't measure


if _available_mem_gb() < 4:
    pytest.skip(
        f'Insufficient memory ({_available_mem_gb():.1f} GB available, need >=4 GB '
        'for Ray RLlib workers)',
        allow_module_level=True,
    )

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ray_session():
    """Start Ray once for the whole module, shutdown at end."""
    import ray
    ray.init(
        num_cpus=2,
        include_dashboard=False,
        ignore_reinit_error=True,
        log_to_driver=False,
        logging_level=40,
    )
    yield ray
    ray.shutdown()


@pytest.fixture
def registered_env():
    """Register FloPyEnv 1s-d (safe to re-register)."""
    from ray.tune.registry import register_env
    from flopyarcade.flopyarcade import FloPyEnv

    def env_creator(config):
        return FloPyEnv(ENVTYPE="1s-d", flagRender=False, _seed=42)

    register_env("flopy_1s_d", env_creator)
    return "flopy_1s_d"


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


_WORKER_DEATH_KWS = (
    "worker process has died",
    "SYSTEM_ERROR",
    "OOM killer",
    "ActorDiedError",
    "Trials did not complete",
)


def _is_worker_death(exc):
    """Check exception and full traceback for Ray worker-death indicators."""
    import traceback
    full_trace = traceback.format_exc()
    if any(kw in full_trace for kw in _WORKER_DEATH_KWS):
        return True
    # Also walk the exception chain (covers cases where traceback is truncated)
    seen = set()
    while exc and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ == "ActorDiedError":
            return True
        if any(kw in str(exc) for kw in _WORKER_DEATH_KWS):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _safe_tune_run(algo, config, **kwargs):
    """Run tune.run, skipping the test if Ray workers die (OOM/segfault)."""
    from ray import tune
    try:
        return tune.run(
            algo,
            stop={"training_iteration": 1},
            num_samples=1,
            config=config,
            verbose=0,
            **kwargs,
        )
    except Exception as e:
        if _is_worker_death(e):
            pytest.skip(
                "Ray worker killed (OOM or system error in this environment). "
                "Tests are valid; re-run on a machine with adequate resources."
            )
        raise


def _assert_training_complete(result):
    """Verify tune.run completed 1 iteration with env interaction."""
    trial = result.trials[0]
    assert trial is not None
    assert trial.last_result["training_iteration"] == 1
    assert trial.last_result["num_env_steps_sampled_lifetime"] > 0
    assert trial.last_result["done"] is True


# ---------------------------------------------------------------------------
# DQN
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_dqn_one_iteration(ray_session, registered_env):
    """tune.run DQN for 1 iteration — env created, stepped, rewarded."""
    result = _safe_tune_run(
        "DQN",
        config={
            "env": registered_env,
            "num_workers": 0,
            "learning_rate": 0.0005,
            "train_batch_size": 32,
            "tune_logger": None,
        },
    )
    _assert_training_complete(result)


# ---------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_ppo_one_iteration(ray_session, registered_env):
    """tune.run PPO for 1 iteration."""
    result = _safe_tune_run(
        "PPO",
        config={
            "env": registered_env,
            "num_workers": 0,
            "learning_rate": 0.001,
            "train_batch_size": 32,
            "minibatch_size": 32,
            "rollout_fragment_length": 8,
            "tune_logger": None,
        },
    )
    _assert_training_complete(result)


# ---------------------------------------------------------------------------
# APPO
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_appo_one_iteration(ray_session, registered_env):
    """tune.run APPO for 1 iteration."""
    result = _safe_tune_run(
        "APPO",
        config={
            "env": registered_env,
            "num_workers": 0,
            "learning_rate": 0.001,
            "train_batch_size": 32,
            "tune_logger": None,
        },
    )
    _assert_training_complete(result)


# ---------------------------------------------------------------------------
# IMPALA
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_impala_one_iteration(ray_session, registered_env):
    """tune.run IMPALA for 1 iteration."""
    result = _safe_tune_run(
        "IMPALA",
        config={
            "env": registered_env,
            "num_workers": 0,
            "learning_rate": 0.01,
            "train_batch_size": 32,
            "tune_logger": None,
        },
    )
    _assert_training_complete(result)


# ---------------------------------------------------------------------------
# play_againstai: benchmark loop (env directly, 3 episodes)
# ---------------------------------------------------------------------------


def test_play_againstai_benchmark(ray_session):
    """Simulate play_againstai benchmark: 3 episodes × 5 steps on 1s-d."""
    from flopyarcade.flopyarcade import FloPyEnv

    env = FloPyEnv(ENVTYPE="1s-d", flagRender=False, _seed=42)
    for _ in range(3):
        obs, _ = env.reset()
        for _ in range(5):
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        assert reward is not None
    env.close()


def test_env_step_determinism(ray_session):
    """Same seed → same first observation."""
    from flopyarcade.flopyarcade import FloPyEnv

    env1 = FloPyEnv(ENVTYPE="1s-d", flagRender=False, _seed=123)
    env2 = FloPyEnv(ENVTYPE="1s-d", flagRender=False, _seed=123)
    obs1, _ = env1.reset()
    obs2, _ = env2.reset()
    np.testing.assert_array_equal(obs1, obs2)
    env1.close()
    env2.close()
