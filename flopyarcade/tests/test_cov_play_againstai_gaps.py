"""Behaviour tests for ``flopyarcade/play_againstai.py``.

Why this module needs its own suite
-----------------------------------
``play_againstai`` imports ``ray`` at module level (line 16) and Ray is an
optional extra (``flopyarcade[ray]``). It is therefore unimportable in the
default environment, which is why every existing test that touches it
(``test_cov_final_push``, ``test_mock_rllib``, ``test_cov_play_rl``,
``test_coverage_push``) is guarded by ``skipif(not ray_available)`` and the
file sits at 0% in the default lane. This module supplies the minimal Ray
stubs the import needs and exercises the real module, following the stubbing
convention already established in ``test_mock_rllib.py``.

What is asserted
----------------
Behaviour only, never recorded output:

* argument parsing and the module-level state derived from it;
* the ``str_to_bool`` truth table including its documented rejection;
* ``env_creator``'s environment-construction contract;
* the manual-control episode loop in ``test()``: that both environments are
  stepped once per iteration, that a simulated key press is picked up on the
  following step, that a key outside the action space is ignored, and that the
  returned reward is the sum of the per-step rewards.

Isolation
---------
Importing the module has two process-wide side effects and both are restored:
``logging.disable(logging.WARNING)`` and ``os.chdir(<repo parent>)``. No Ray
cluster, no trainer, no TensorFlow and no solver is started. The ``__main__``
launcher block is deliberately not executed: it submits real Ray jobs and,
on the ``--playbenchmark --external False`` path, contains an unbounded loop.
No golden fixture, snapshot or reference dataset is read or written.
"""

import importlib
import logging
import os
import sys
import types
from unittest import mock

import matplotlib
import matplotlib.backend_bases
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODULE_NAME = "flopyarcade.play_againstai"


# ---------------------------------------------------------------------------
# Ray stubs: the minimal surface the module imports
# ---------------------------------------------------------------------------
def _ray_stub_modules():
    """Return ``{dotted_name: module}`` stubs sufficient for the import."""
    ray = types.ModuleType("ray")
    tune = types.ModuleType("ray.tune")
    tune.run = mock.MagicMock(name="tune.run")
    registry = types.ModuleType("ray.tune.registry")
    registry.register_env = mock.MagicMock(name="register_env")
    tune.registry = registry
    ray.tune = tune
    ray.init = mock.MagicMock(name="ray.init")

    rllib = types.ModuleType("ray.rllib")
    agents = types.ModuleType("ray.rllib.agents")
    agents_dqn = types.ModuleType("ray.rllib.agents.dqn")
    agents_dqn.ApexTrainer = mock.MagicMock(name="ApexTrainer")
    agents.dqn = agents_dqn
    rllib.agents = agents
    ray.rllib = rllib

    return {
        "ray": ray,
        "ray.tune": tune,
        "ray.tune.registry": registry,
        "ray.rllib": rllib,
        "ray.rllib.agents": agents,
        "ray.rllib.agents.dqn": agents_dqn,
    }


@pytest.fixture
def pa():
    """Yield an ``import_module(argv)`` helper that imports under Ray stubs."""
    saved_disable = logging.root.manager.disable
    saved_cwd = os.getcwd()
    saved_module = sys.modules.pop(MODULE_NAME, None)
    stubs = _ray_stub_modules()
    sys.modules.update(stubs)
    try:
        def _import(argv):
            sys.modules.pop(MODULE_NAME, None)
            with mock.patch.object(sys, "argv", argv):
                return importlib.import_module(MODULE_NAME)

        yield _import
    finally:
        os.chdir(saved_cwd)
        logging.root.manager.disable = saved_disable
        for name in stubs:
            sys.modules.pop(name, None)
        sys.modules.pop(MODULE_NAME, None)
        if saved_module is not None:
            sys.modules[MODULE_NAME] = saved_module
        for num in plt.get_fignums():
            plt.close(num)


# ---------------------------------------------------------------------------
# Module level: argument parsing and derived state
# ---------------------------------------------------------------------------
class TestModuleLevelParsing:
    def test_defaults_come_from_the_parser(self, pa):
        mod = pa(["play_againstai.py", "--envtype", "1s-d"])
        assert mod.ENVTYPE == "1s-d"
        assert mod.args.playbenchmark is False
        assert mod.args.external is True
        assert mod.args.cpus == 1
        assert mod.args.gpus == 0
        assert mod.args.suffix == ""

    def test_envtype_is_propagated_to_module_state(self, pa):
        mod = pa(["play_againstai.py", "--envtype", "3s-d"])
        assert mod.ENVTYPE == "3s-d"

    def test_benchmark_with_external_announces_it(self, pa, capsys):
        mod = pa([
            "play_againstai.py",
            "--envtype", "2s-c",
            "--playbenchmark", "True",
            "--external", "True",
        ])
        assert "Starting benchmark visualization" in capsys.readouterr().out
        assert mod.args.playbenchmark is True
        assert mod.args.external is True

    def test_benchmark_without_external_is_silent(self, pa, capsys):
        mod = pa([
            "play_againstai.py",
            "--envtype", "1s-d",
            "--playbenchmark", "True",
            "--external", "False",
        ])
        assert "Starting benchmark visualization" not in capsys.readouterr().out
        assert mod.args.playbenchmark is True
        assert mod.args.external is False

    def test_string_flags_are_converted_to_bool(self, pa):
        mod = pa([
            "play_againstai.py",
            "--cpus", "4",
            "--gpus", "2",
            "--playbenchmark", "yes",
            "--external", "no",
        ])
        assert mod.args.cpus == 4
        assert mod.args.gpus == 2
        assert mod.args.playbenchmark is True
        assert mod.args.external is False

    def test_ray_configs_expose_the_documented_keys(self, pa):
        mod = pa(["play_againstai.py", "--envtype", "1s-d"])
        assert mod.config_model["fcnet_hiddens"] == [512, 1024, 512]
        assert set(mod.config_stopCriteria) >= {
            "training_iteration",
            "timesteps_total",
            "episode_reward_mean",
        }

    def test_import_exposes_the_documented_callables(self, pa):
        mod = pa(["play_againstai.py", "--envtype", "1s-d"])
        assert callable(mod.str_to_bool)
        assert callable(mod.env_creator)
        assert callable(mod.test)


class TestStrToBool:
    @pytest.fixture
    def fn(self, pa):
        return pa(["play_againstai.py", "--envtype", "1s-d"]).str_to_bool

    @pytest.mark.parametrize("value", ["true", "True", "t", "1", "yes", "Y"])
    def test_truthy_spellings(self, fn, value):
        assert fn(value) is True

    @pytest.mark.parametrize("value", ["false", "False", "f", "0", "no", "N"])
    def test_falsy_spellings(self, fn, value):
        assert fn(value) is False

    def test_bool_passes_through_unchanged(self, fn):
        assert fn(True) is True
        assert fn(False) is False

    def test_invalid_value_is_rejected(self, fn):
        with pytest.raises(ValueError, match="not a valid boolean"):
            fn("maybe")


# ---------------------------------------------------------------------------
# env_creator
# ---------------------------------------------------------------------------
class TestEnvCreator:
    def test_builds_the_env_from_the_module_level_envtype(self, pa):
        mod = pa(["play_againstai.py", "--envtype", "6r-c"])
        created = {}

        class FakeEnv:
            def __init__(self, env_config, initWithSolution):
                created["env_config"] = env_config
                created["initWithSolution"] = initWithSolution

        mod.FloPyEnv = FakeEnv
        mod.env_creator({"ENVTYPE": "ignored"})
        assert created["initWithSolution"] is False
        # Documented quirk: the incoming config is deliberately discarded and
        # rebuilt from the module-level ENVTYPE.
        assert created["env_config"] == {"ENVTYPE": "6r-c"}


# ---------------------------------------------------------------------------
# test(): the manual-control episode loop
# ---------------------------------------------------------------------------
MANUAL_STEPS = []
PRESS = {"key": "up"}


class FakeEnv:
    """Deterministic stand-in that finishes after ``n_steps`` steps."""

    tag = "env"

    def __init__(self, n_steps=3, action_space=("up", "down", "keep")):
        self.remaining = n_steps
        self.observationsVectorNormalized = [0.0] * 4
        self.actionSpace = list(action_space)
        self.RENDER = True
        self.MANUALCONTROLTIME = 0.0

    @property
    def done(self):
        # ``test()`` reads ``done`` before stepping, so it must exist up front.
        return self.remaining <= 0

    def __deepcopy__(self, memo):
        # ``test()`` deep-copies the environment to model the human player, so
        # the clone is tagged to keep the two step streams distinguishable.
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.tag = "env_man"
        return clone

    def step(self, action):
        MANUAL_STEPS.append((self.tag, action))
        self.remaining -= 1
        done = self.remaining <= 0
        return [0.0] * 4, 0.5 if done else 0.25, done, {}

    def render(self, mode="rgb_array", dpi=100):
        return [[0.0, 0.0], [1.0, 1.0]]


class FakeTrainerAgent:
    """Stands in for the restored Ray trainer used for rendering only."""

    def multiprocessChunks_OLD(self, fn, envs, parallelProcesses=1, threadPool=False):
        return [fn(env) for env in envs]

    def compute_single_action(self, obs):
        return "down"


class _UnzoomableWindow:
    @staticmethod
    def state(_state):
        raise RuntimeError("no window state on the Agg backend")


class _FakeFigManager:
    @property
    def window(self):
        return _UnzoomableWindow()

    def full_screen_toggle(self):
        raise RuntimeError("no fullscreen on the Agg backend")


CONNECTED_KEY_HANDLERS = []

_real_mpl_connect = matplotlib.backend_bases.FigureCanvasBase.mpl_connect


def _recording_mpl_connect(self, event, func, *args, **kwargs):
    """Record the key handler the module connects to its figure."""
    default_handler = func is matplotlib.backend_bases.key_press_handler
    if event == "key_press_event" and not default_handler:
        # Matplotlib's own default binding is connected to every canvas; only
        # the handler the module registers is replayed here.
        CONNECTED_KEY_HANDLERS.append(func)
    return _real_mpl_connect(self, event, func, *args, **kwargs)


def _press_key(*args, **kwargs):
    """Deliver a simulated key press to the handlers registered by the module.

    Stands in for ``plt.waitforbuttonpress``, which the module calls with a
    ``timeout`` argument taken from the environment's manual-control time.
    """
    event = types.SimpleNamespace(name="key_press_event", key=PRESS["key"])
    for handler in CONNECTED_KEY_HANDLERS:
        handler(event)
    return False


@pytest.fixture
def loop_env(pa, monkeypatch):
    """Import the module with the interactive plotting surface neutralised."""
    mod = pa(["play_againstai.py", "--envtype", "1s-d"])
    MANUAL_STEPS.clear()
    CONNECTED_KEY_HANDLERS.clear()
    PRESS["key"] = "up"

    monkeypatch.setattr(plt, "switch_backend", lambda *a, **k: None)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    monkeypatch.setattr(plt, "pause", lambda *a, **k: None)
    monkeypatch.setattr(plt, "waitforbuttonpress", _press_key)
    monkeypatch.setattr(
        plt, "get_current_fig_manager", lambda *a, **k: _FakeFigManager()
    )
    monkeypatch.setattr(
        matplotlib.backend_bases.FigureCanvasBase,
        "mpl_connect",
        _recording_mpl_connect,
    )
    monkeypatch.setattr(mod, "FloPyAgent", FakeTrainerAgent)
    return mod


def _manual_actions():
    return [action for tag, action in MANUAL_STEPS if tag == "env_man"]


class TestManualControlLoop:
    def test_episode_reward_is_the_sum_of_step_rewards(self, loop_env):
        env = FakeEnv(n_steps=3)
        total = loop_env.test(FakeTrainerAgent(), env)
        # step 1 -> 0.25, step 2 -> 0.25, final step -> 0.5
        assert total == pytest.approx(1.0)
        assert env.remaining == 0

    def test_every_step_reaches_both_environments(self, loop_env):
        env = FakeEnv(n_steps=3)
        loop_env.test(FakeTrainerAgent(), env)
        tags = [tag for tag, _ in MANUAL_STEPS]
        assert tags.count("env") == 3
        assert tags.count("env_man") == 3

    def test_rendering_is_disabled_for_both_environments(self, loop_env):
        env = FakeEnv(n_steps=1)
        loop_env.test(FakeTrainerAgent(), env)
        assert env.RENDER is False

    def test_first_step_keeps_then_follows_the_key_press(self, loop_env):
        env = FakeEnv(n_steps=3)
        loop_env.test(FakeTrainerAgent(), env)
        manual = _manual_actions()
        # iteration 0 uses the reset key; later iterations use the key press
        # captured through the figure's key_press_event handler
        assert manual[0] == "keep"
        assert manual[1] == "up"

    def test_key_outside_the_action_space_is_ignored(self, loop_env):
        PRESS["key"] = "zoom"
        env = FakeEnv(n_steps=2, action_space=("up", "down"))
        total = loop_env.test(FakeTrainerAgent(), env)
        assert _manual_actions() == ["keep", "keep"]
        assert total == pytest.approx(0.75)

    def test_ai_actions_come_from_the_agent(self, loop_env):
        env = FakeEnv(n_steps=2)
        loop_env.test(FakeTrainerAgent(), env)
        ai = [action for tag, action in MANUAL_STEPS if tag == "env"]
        assert ai == ["down", "down"]
