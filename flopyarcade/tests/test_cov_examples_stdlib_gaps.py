"""Coverage task T2: behaviour tests for the dependency-light example trainers.

Exercises ``flopyarcade/examples/train_logging.py``, ``train_rllib_es.py``,
``train_cmaes.py`` and ``train_evotorch.py`` **without running any training
loop**. Heavy third-party trainers (Ray, CMA-ES) and the MODFLOW-backed
environment are replaced by fakes, and every write is directed to ``tmp_path``.

Assertions describe each helper's documented contract -- argument parsing,
configuration construction, weight round-trips, action mapping, reward
aggregation, log/summary structure -- rather than recorded current output.
No golden value, snapshot or reference dataset is involved or compared.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import flopyarcade
from flopyarcade.examples import (
    train_cmaes,
    train_evotorch,
    train_logging,
    train_rllib_es,
)

EXAMPLES_DIR = Path(train_cmaes.__file__).resolve().parent
DEFAULT_ACTIONS = ["keep", "up", "down", "left", "right"]


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


class _RecordingEnv:
    """Deterministic stand-in for ``FloPyEnv``.

    Records the constructor keyword arguments and every action it is asked to
    perform, and terminates after two steps so evaluation loops are bounded.
    """

    def __init__(self, envtype="x", seedenv=0, nrow=0, ncol=0, render=True, **kwargs):
        self.init_kwargs = {
            "envtype": envtype,
            "seedenv": seedenv,
            "nrow": nrow,
            "ncol": ncol,
            "render": render,
        }
        self.init_kwargs.update(kwargs)
        self.actions: list = []
        self.closed = False
        self.reset_calls = 0
        self._steps = 0
        self._obs = np.zeros((2, 2), dtype=np.float32)

    def reset(self, **kwargs):
        self.reset_calls += 1
        self._steps = 0
        return self._obs, {}

    def step(self, action):
        self.actions.append(action)
        self._steps += 1
        terminated = self._steps >= 2
        return self._obs, 1.0, terminated, False, {}

    def close(self):
        self.closed = True


class _EmptyObsEnv(_RecordingEnv):
    """Environment whose observation vector is empty (guards the size==0 break)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._obs = np.zeros((0,), dtype=np.float32)


class _FakeKerasModel:
    """Minimal Keras-like model: argmax predictions plus weight round-trip."""

    def __init__(self, action_idx: int = 1, n_weights: int = 3):
        self.action_idx = action_idx
        self.n_weights = n_weights
        self.predict_calls = 0
        self.set_weights_calls: list = []

    def predict(self, x, verbose=0):
        self.predict_calls += 1
        row = np.full(5, -1.0, dtype=np.float32)
        row[self.action_idx] = 1.0
        return row[np.newaxis, :]

    def get_weights(self):
        return [np.zeros(self.n_weights, dtype=np.float32)]

    def set_weights(self, weights):
        self.set_weights_calls.append([np.asarray(w).copy() for w in weights])


class _FakeAlgorithm:
    def __init__(self):
        self.train_calls = 0
        self.exported_to = None

    def train(self):
        self.train_calls += 1
        return {"iteration": self.train_calls}

    def export_api_to_path(self, path):
        self.exported_to = path
        return path


def _install_fake_ray(monkeypatch, algorithm: _FakeAlgorithm) -> dict:
    """Inject a recording fake ``ray`` module and return the captured calls."""
    calls: dict = {}

    ray = types.ModuleType("ray")
    tune = types.ModuleType("ray.tune")

    def get_trainer(name):
        calls["trainer_name"] = name
        return lambda config: algorithm

    tune.get_trainer = get_trainer
    ray.tune = tune
    ray.init = lambda **kwargs: calls.update(init_kwargs=kwargs)
    ray.register_env_creator = (
        lambda env_name, env_creator: calls.update(
            env_name=env_name, env_creator=env_creator
        )
    )
    ray.shutdown = lambda: calls.update(shutdown=True)

    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(sys.modules, "ray.tune", tune)
    return calls


def _patch_flopy_env(monkeypatch, created: list):
    """Replace ``flopyarcade.FloPyEnv`` with a recording fake."""

    class _FakeFloPyEnv(_RecordingEnv):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            created.append(self)

    monkeypatch.setattr(flopyarcade, "FloPyEnv", _FakeFloPyEnv)
    return _FakeFloPyEnv


# ---------------------------------------------------------------------------
# shared helper contract: str_to_bool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [train_cmaes, train_evotorch, train_rllib_es],
    ids=["cmaes", "evotorch", "rllib_es"],
)
@pytest.mark.parametrize("raw", ["true", "T", "1", "yes", "Y"])
def test_str_to_bool_accepts_truthy_spellings(module, raw):
    assert module.str_to_bool(raw) is True


@pytest.mark.parametrize(
    "module",
    [train_cmaes, train_evotorch, train_rllib_es],
    ids=["cmaes", "evotorch", "rllib_es"],
)
@pytest.mark.parametrize("raw", ["false", "F", "0", "no", "N"])
def test_str_to_bool_accepts_falsy_spellings(module, raw):
    assert module.str_to_bool(raw) is False


@pytest.mark.parametrize(
    "module",
    [train_cmaes, train_evotorch, train_rllib_es],
    ids=["cmaes", "evotorch", "rllib_es"],
)
@pytest.mark.parametrize("value", [True, False], ids=["true", "false"])
def test_str_to_bool_passes_booleans_through(module, value):
    # bool inputs are returned unchanged, independent of their spelling
    assert module.str_to_bool(value) is value


@pytest.mark.parametrize(
    "module",
    [train_cmaes, train_evotorch, train_rllib_es],
    ids=["cmaes", "evotorch", "rllib_es"],
)
def test_str_to_bool_rejects_unknown_token(module):
    with pytest.raises(ValueError, match="maybe is not a valid boolean value"):
        module.str_to_bool("maybe")


# ---------------------------------------------------------------------------
# train_logging.py
# ---------------------------------------------------------------------------


def test_get_output_dir_creates_and_returns_explicit_directory(tmp_path):
    target = tmp_path / "nested" / "results"
    resolved = train_logging.get_output_dir(str(target))
    assert resolved == target.resolve()
    assert target.is_dir()


def test_get_output_dir_falls_back_to_module_default(tmp_path, monkeypatch):
    default = tmp_path / "default_dir"
    monkeypatch.setattr(train_logging, "DEFAULT_OUTPUT_DIR", default)
    assert train_logging.get_output_dir() == default
    assert default.is_dir()


def test_training_logger_initialises_paths_and_empty_state(tmp_path):
    tl = train_logging.TrainingLogger(envtype="1s-d", output_dir=str(tmp_path))
    assert tl.envtype == "1s-d"
    assert tl.output_dir == tmp_path.resolve()
    assert tl.log_path.name.startswith("1s-d_") and tl.log_path.suffix == ".jsonl"
    assert tl.gif_path.name.endswith("_best.gif")
    assert tl.best_reward == float("-inf")
    assert tl.generations == []


def test_log_generation_appends_jsonl_and_tracks_best(tmp_path):
    tl = train_logging.TrainingLogger(envtype="3s-d", output_dir=str(tmp_path), save_gif=False)
    tl.log_generation(0, 1.23456, 2.0)
    tl.log_generation(1, 3.45678, 9.5, extra={"grid": "50x50"})

    lines = tl.log_path.read_text().strip().splitlines()
    assert len(lines) == 2
    first, second = json.loads(lines[0]), json.loads(lines[1])
    assert first["mean_reward"] == round(1.23456, 4)
    assert first["best_reward"] == round(2.0, 4)
    assert first["envtype"] == "3s-d"
    assert "grid" not in first
    assert second["grid"] == "50x50"

    assert tl.best_reward == 9.5
    assert tl.best_generation == 1
    assert [g["mean_reward"] for g in tl.generations] == [
        round(1.23456, 4),
        round(3.45678, 4),
    ]


def test_log_generation_does_not_lower_best(tmp_path):
    tl = train_logging.TrainingLogger(output_dir=str(tmp_path), save_gif=False)
    tl.log_generation(0, 5.0, 5.0)
    tl.log_generation(1, 1.0, 1.0)
    assert tl.best_reward == 5.0
    assert tl.best_generation == 0


def test_summary_reports_empty_run(tmp_path):
    tl = train_logging.TrainingLogger(output_dir=str(tmp_path), save_gif=False)
    assert tl.summary() == {"status": "empty"}


def test_summary_reports_populated_run(tmp_path):
    tl = train_logging.TrainingLogger(envtype="6r-c", output_dir=str(tmp_path), save_gif=False)
    tl.log_generation(0, 1.0, 3.0)
    tl.log_generation(1, 2.0, 4.0)
    summary = tl.summary()
    assert summary["envtype"] == "6r-c"
    assert summary["n_generations"] == 2
    assert summary["best_reward"] == 4.0
    # best_generation is a 0-based index; the summary reports it 1-based
    assert summary["best_generation"] == 2
    assert summary["final_mean_reward"] == round(2.0, 4)
    assert summary["log_path"] == str(tl.log_path)
    assert summary["gif_path"] is None


def test_save_best_gif_returns_none_when_disabled(tmp_path):
    tl = train_logging.TrainingLogger(output_dir=str(tmp_path), save_gif=False)
    assert tl.save_best_gif([np.zeros((2, 2, 3), dtype=np.uint8)]) is None


def test_save_best_gif_returns_none_without_frames(tmp_path):
    tl = train_logging.TrainingLogger(output_dir=str(tmp_path), save_gif=True)
    assert tl.save_best_gif([]) is None


def test_save_best_gif_writes_only_uint8_frames(tmp_path, monkeypatch):
    imageio = pytest.importorskip("imageio")
    recorded = {}

    def fake_mimsave(path, frames, fps=None):
        recorded["path"] = path
        recorded["frames"] = frames
        recorded["fps"] = fps

    monkeypatch.setattr(imageio, "mimsave", fake_mimsave)
    tl = train_logging.TrainingLogger(output_dir=str(tmp_path), save_gif=True, gif_fps=7)

    result = tl.save_best_gif(
        [np.zeros((2, 2, 3), dtype=np.uint8), "not-an-array", np.ones((2, 2, 3))]
    )

    assert result == tl.gif_path
    assert recorded["path"] == str(tl.gif_path)
    assert recorded["fps"] == 7
    # only ndarray frames are convertible; the float array becomes uint8
    assert [type(f) for f in recorded["frames"]] == [np.ndarray, np.ndarray]
    assert recorded["frames"][1].dtype == np.uint8


def test_save_best_gif_swallows_writer_failure(tmp_path, monkeypatch):
    imageio = pytest.importorskip("imageio")

    def boom(path, frames, fps=None):
        raise RuntimeError("encoder unavailable")

    monkeypatch.setattr(imageio, "mimsave", boom)
    tl = train_logging.TrainingLogger(output_dir=str(tmp_path), save_gif=True)
    assert tl.save_best_gif([np.zeros((2, 2, 3), dtype=np.uint8)]) is None


def test_wrap_training_loop_logs_every_generation_and_saves_best(tmp_path, monkeypatch):
    imageio = pytest.importorskip("imageio")
    written = []
    monkeypatch.setattr(
        imageio, "mimsave", lambda path, frames, fps=None: written.append(path)
    )

    seen = []

    def train_fn(gen, tag=None):
        seen.append((gen, tag))
        mean = 1.0 * gen
        frames = [np.zeros((2, 2, 3), dtype=np.uint8)]
        return mean, mean + 0.5, frames

    summary = train_logging.wrap_training_loop(
        train_fn, envtype="1s-d", n_generations=3, output_dir=str(tmp_path),
        save_gif=True, tag="x",
    )

    assert seen == [(0, "x"), (1, "x"), (2, "x")]
    assert summary["n_generations"] == 3
    assert summary["best_reward"] == round(2.5, 4)
    assert len(written) == 1


def test_wrap_training_loop_skips_gif_when_disabled(tmp_path, monkeypatch):
    imageio = pytest.importorskip("imageio")
    written = []
    monkeypatch.setattr(
        imageio, "mimsave", lambda path, frames, fps=None: written.append(path)
    )

    summary = train_logging.wrap_training_loop(
        lambda gen: (float(gen), float(gen), [np.zeros((2, 2, 3), np.uint8)]),
        envtype="1s-d", n_generations=2, output_dir=str(tmp_path), save_gif=False,
    )

    assert summary["gif_path"] is None
    assert written == []


# ---------------------------------------------------------------------------
# train_rllib_es.py
# ---------------------------------------------------------------------------


def _es_argv(*extra):
    return [
        "train_rllib_es.py",
        "--envtype", "3s-d",
        "--nrow", "4",
        "--ncol", "5",
        *extra,
    ]


def test_rllib_es_parse_args_applies_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", _es_argv())
    args = train_rllib_es.parse_args()
    assert args.envtype == "3s-d"
    assert args.nrow == 4 and args.ncol == 5
    assert args.seedenv == 1 and args.nlay == 2
    assert args.hidden == [64, 64]
    assert args.popsize == 64 and args.maxiters == 100
    assert args.use_es is True
    assert args.output is None


def test_rllib_es_parse_args_parses_overrides(monkeypatch):
    monkeypatch.setattr(sys, "argv", _es_argv(
        "--seedenv", "7", "--nlay", "1", "--hidden", "8,16",
        "--popsize", "9", "--maxiters", "2", "--num-gpus", "3",
        "--num-threads", "5", "--render", "yes", "--nagents", "4",
        "--use-es", "false", "--output", "out",
    ))
    args = train_rllib_es.parse_args()
    assert args.seedenv == 7
    assert args.nlay == 1
    assert args.hidden == [8, 16]
    assert args.popsize == 9 and args.maxiters == 2
    assert args.num_gpus == 3 and args.num_threads == 5
    assert args.render is True
    assert args.nagents == 4
    assert args.use_es is False
    assert args.output == "out"


def test_rllib_es_build_env_config_mirrors_namespace(monkeypatch):
    monkeypatch.setattr(sys, "argv", _es_argv("--render", "no"))
    args = train_rllib_es.parse_args()
    cfg = train_rllib_es.build_env_config(args)
    assert cfg == {
        "envtype": "3s-d", "seedenv": 1, "nrow": 4, "ncol": 5, "nlay": 2,
        "hidden": [64, 64], "render": False, "nagents": 10,
    }


def test_rllib_es_es_config_disables_learning(monkeypatch):
    monkeypatch.setattr(sys, "argv", _es_argv("--num-gpus", "0", "--popsize", "8"))
    config = train_rllib_es.get_rl_config(train_rllib_es.parse_args())
    assert config["env"] == "FloPyArcade"
    assert config["framework"] == "tf"
    assert config["lr"] == 0.0
    assert config["trainable"] is False
    assert config["train_batch_size"] == 1
    assert config["use_gpu"] is False
    assert config["timesteps_per_iteration"] == 8 * 128
    assert config["exploration_config"]["attributes"]["explorer"] == "GaussianExplorer"


def test_rllib_es_ppo_fallback_config_uses_gradient_training(monkeypatch):
    monkeypatch.setattr(sys, "argv", _es_argv("--use-es", "false", "--num-gpus", "2", "--popsize", "8"))
    config = train_rllib_es.get_rl_config(train_rllib_es.parse_args())
    assert config["lr"] == 0.0003
    assert config["use_gae"] is True
    assert config["vf_loss_coeff"] == 0.5
    assert config["train_batch_size"] == 8 * 128
    assert config["use_gpu"] is True
    assert "exploration_config" not in config


def test_rllib_es_main_runs_trainer_and_writes_results(tmp_path, monkeypatch):
    algorithm = _FakeAlgorithm()
    calls = _install_fake_ray(monkeypatch, algorithm)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", _es_argv("--maxiters", "3", "--popsize", "4", "--output", "runs/es")
    )

    train_rllib_es.main()

    output_dir = tmp_path / "runs" / "es"
    assert calls["trainer_name"] == "ES"
    assert calls["init_kwargs"]["num_gpus"] == 0
    assert calls["init_kwargs"]["ignore_reinit_error"] is True
    assert calls["env_name"] == "FloPyArcade"
    assert algorithm.train_calls == 3
    assert algorithm.exported_to == "runs/es"  # path used as given, relative to cwd
    assert calls["shutdown"] is True

    results = json.loads((output_dir / "results.json").read_text())
    assert results == {
        "trainer": "ES", "envtype": "3s-d", "popsize": 4,
        "maxiters": 3, "nrow": 4, "ncol": 5,
    }


def test_rllib_es_main_selects_ppo_trainer_without_es(tmp_path, monkeypatch):
    algorithm = _FakeAlgorithm()
    calls = _install_fake_ray(monkeypatch, algorithm)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", _es_argv("--use-es", "false", "--maxiters", "1", "--output", "o")
    )

    train_rllib_es.main()

    assert calls["trainer_name"] == "PPO"
    assert algorithm.train_calls == 1


def test_rllib_es_registered_env_creator_builds_gym_style_wrapper(tmp_path, monkeypatch):
    from gymnasium import spaces

    created: list = []
    _patch_flopy_env(monkeypatch, created)

    # reach the wrapper the module registers, without starting Ray
    algorithm = _FakeAlgorithm()
    calls = _install_fake_ray(monkeypatch, algorithm)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", _es_argv("--nrow", "4", "--ncol", "5"))
    train_rllib_es.main()

    env = calls["env_creator"]({"envtype": "3s-d", "seedenv": 1, "nrow": 4, "ncol": 5})
    assert isinstance(env.observation_space, spaces.Box)
    assert env.observation_space.shape == (4 * 5,)
    assert env.action_space == spaces.Discrete(5)

    obs, info = env.reset()
    assert obs.ndim == 1 and obs.dtype == np.float32
    assert info == {}

    _, reward, terminated, info2 = env.step(2)
    assert created[0].actions[-1] == "down"
    assert reward == 1.0
    assert terminated is False
    assert info2 == {}

    _, _, terminated, _ = env.step(2)
    assert terminated is True

    env.step(7)  # 7 % 5 == 2 -> "down"
    assert created[0].actions[-1] == "down"

    env.close()
    assert created[0].closed is True


# ---------------------------------------------------------------------------
# train_cmaes.py
# ---------------------------------------------------------------------------


def test_cmaes_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_cmaes.py"])
    args = train_cmaes.parse_args()
    assert args.envtype == "3s-d"
    assert args.nrow == 50 and args.ncol == 50
    assert args.nlay == 2 and args.hidden == [64, 64]
    assert args.popsize == 60 and args.maxiter == 100


def test_cmaes_parse_args_overrides(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "train_cmaes.py", "--envtype", "1s-d", "--nrow", "3", "--ncol", "2",
        "--nlay", "1", "--hidden", "6", "--popsize", "5", "--maxiter", "2",
        "--render", "1", "--output", "runs/x", "--nagents", "2",
    ])
    args = train_cmaes.parse_args()
    assert args.envtype == "1s-d"
    assert (args.nrow, args.ncol) == (3, 2)
    assert args.nlay == 1 and args.hidden == [6]
    assert args.popsize == 5 and args.maxiter == 2
    assert args.render is True
    assert args.output == "runs/x"
    assert args.nagents == 2


@pytest.mark.parametrize("envtype", ["3s-d", "1s-c"])
def test_cmaes_action_space_size(envtype):
    assert train_cmaes.get_action_space_size(envtype) == 5


def test_cmaes_build_env_forwards_configuration(monkeypatch):
    created: list = []
    _patch_flopy_env(monkeypatch, created)
    env = train_cmaes.build_env("1s-d", seed=11, nrow=7, ncol=3)
    assert len(created) == 1
    assert created[0].init_kwargs == {
        "envtype": "1s-d", "seedenv": 11, "nrow": 7, "ncol": 3, "render": False,
    }
    assert env is created[0]


def test_cmaes_build_model_layer_shape_and_round_trip():
    pytest.importorskip("tensorflow")
    model = train_cmaes.build_model(nrow=2, ncol=3, nlay=2, hidden=[4, 5], action_size=7, seed=3)

    hidden_units = [layer.units for layer in model.layers if hasattr(layer, "units")]
    assert hidden_units == [4, 5, 7]

    flat = train_cmaes.flatten_weights(model)
    assert flat.ndim == 1
    assert flat.size == sum(int(np.prod(w.shape)) for w in model.get_weights())

    perturbed = flat + 1.0
    train_cmaes.set_weights_from_flat(model, perturbed)
    restored = train_cmaes.flatten_weights(model)
    assert np.allclose(restored, perturbed)


def test_cmaes_evaluate_agent_aggregates_episode_rewards():
    model = _FakeKerasModel(action_idx=1)
    env = _RecordingEnv()

    reward = train_cmaes.evaluate_agent(model, env, n_agents=3)

    # each episode terminates after two +1.0 rewards, so the mean is 2.0
    assert reward == pytest.approx(2.0)
    assert env.reset_calls == 3
    assert env.actions == ["up"] * 6
    assert model.predict_calls == 6


def test_cmaes_evaluate_agent_uses_env_action_space():
    model = _FakeKerasModel(action_idx=2)

    class _WithActionSpace(_RecordingEnv):
        actionSpace = ["a", "b", "c"]

    env = _WithActionSpace()
    train_cmaes.evaluate_agent(model, env, n_agents=1)
    # the environment's own action list replaces the module default
    assert env.actions == ["c", "c"]


def test_cmaes_evaluate_agent_stops_on_empty_observation():
    model = _FakeKerasModel()
    env = _EmptyObsEnv()

    reward = train_cmaes.evaluate_agent(model, env, n_agents=2)

    assert reward == 0.0
    assert model.predict_calls == 0
    assert env.actions == []


def test_cmaes_objective_is_negative_mean_reward_and_applies_weights():
    model = _FakeKerasModel(action_idx=0)
    env = _RecordingEnv()
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    value = train_cmaes.cmaes_objective(x, model, env, n_agents=1)

    assert value == pytest.approx(-2.0)
    assert model.set_weights_calls, "objective must install the candidate weights"
    assert np.allclose(model.set_weights_calls[-1][0], x)


@pytest.mark.xfail(
    strict=True,
    reason="T2 defect D1: train_cmaes.main() raises NameError for the undefined "
           "name 'result' while building its results dict (line 208), so results "
           "are never persisted. Tracked for a separate, authorized one-line fix.",
)
def test_cmaes_main_drives_cma_and_persists_results(tmp_path, monkeypatch):
    pytest.importorskip("tensorflow")
    created: list = []
    _patch_flopy_env(monkeypatch, created)

    captured = {}
    cma = types.ModuleType("cma")

    class _Result:
        fbest = -3.5

        @property
        def xopt(self):
            # a best candidate must have the same length as the initial vector
            return captured["x0"] + 1.0

    def fmin(objective, x0, sigma0, args=(), **kwargs):
        captured.update(x0=x0, sigma0=sigma0, args=args, kwargs=kwargs)
        return _Result()

    cma.fmin = fmin
    monkeypatch.setitem(sys.modules, "cma", cma)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "train_cmaes.py", "--nrow", "2", "--ncol", "2", "--nlay", "1",
        "--hidden", "3", "--maxiter", "2", "--popsize", "4",
        "--nagents", "1", "--output", "out",
    ])

    train_cmaes.main()

    out = tmp_path / "out"
    assert captured["kwargs"]["maxiter"] == 2
    assert captured["kwargs"]["popsize"] == 4
    assert captured["kwargs"]["seed"] == 1
    assert captured["sigma0"] == 0.1
    assert len(captured["args"]) == 3
    assert (out / "best_model.keras").exists()

    results = json.loads((out / "results.json").read_text())
    assert results["best_reward"] == pytest.approx(3.5)
    assert results["envtype"] == "3s-d"
    assert results["popsize"] == 4
    assert results["weight_dim"] == len(captured["x0"])
    assert results["iterations"] == 2


# ---------------------------------------------------------------------------
# train_evotorch.py (torch-optional: only dependency-free paths run by default)
# ---------------------------------------------------------------------------


def test_evotorch_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_evotorch.py"])
    args = train_evotorch.parse_args()
    assert args.envtype == "3s-d"
    assert args.hidden == [64, 64]
    assert args.popsize == 64 and args.maxiter == 100
    assert args.lr == 0.0
    assert args.noise_std == 0.1
    assert args.device == "cpu"


def test_evotorch_parse_args_overrides(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "train_evotorch.py", "--seedenv", "5", "--seedagent", "6", "--nrow", "2",
        "--ncol", "3", "--nlay", "1", "--hidden", "4", "--popsize", "7",
        "--maxiter", "2", "--lr", "0.5", "--noise-std", "0.25", "--render",
        "true", "--output", "runs/e", "--nagents", "3", "--device", "cpu",
    ])
    args = train_evotorch.parse_args()
    assert args.seedenv == 5 and args.seedagent == 6
    assert (args.nrow, args.ncol) == (2, 3)
    assert args.nlay == 1 and args.hidden == [4]
    assert args.popsize == 7 and args.maxiter == 2
    assert args.lr == 0.5 and args.noise_std == 0.25
    assert args.render is True
    assert args.output == "runs/e" and args.nagents == 3


def test_evotorch_build_env_forwards_configuration(monkeypatch):
    created: list = []
    _patch_flopy_env(monkeypatch, created)
    env = train_evotorch.build_env("3s-d", seed=2, nrow=9, ncol=9)
    assert created[0].init_kwargs == {
        "envtype": "3s-d", "seedenv": 2, "nrow": 9, "ncol": 9, "render": False,
    }
    assert env is created[0]


