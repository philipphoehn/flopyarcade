"""T4 - behaviour tests for the surrogate-math cores (coverage task T4).

Targets
-------
``flopyarcade/surrogates/surrogate_boost.py`` (the package twin),
``flopyarcade/surrogate_boost.py`` (the top-level twin) and
``flopyarcade/surrogate_bayes_opt.py``. The existing
``test_surrogate_boost.py`` imports the *top-level* ``flopyarcade.surrogate_boost``
only, so the package twin was exercised by a bare import and 179 of its 202
statements never ran.

Golden-value safety
-------------------
Every numeric assertion here is derived from an **independent** reference:

* the closed-form Darcy velocity of a linear head field, ``v = -(K/n) * grad(h)``;
* exactness of RK4 when the velocity field is spatially constant;
* bound and direction invariants (particle stays inside the domain and moves
  down-gradient);
* an identity ONNX stand-in, for which the min-max round trip must return the
  input field unchanged.

Nothing below reads, writes, regenerates or compares against
``golden_outputs.json``, any snapshot, fixture, expected output or reference
dataset, and no production code is modified.
"""

import sys

import numpy as np
import pytest

import flopyarcade.surrogate_bayes_opt as bo
import flopyarcade.surrogate_boost as tb
from flopyarcade.surrogates import surrogate_boost as sb


# ---------------------------------------------------------------------------
# Deterministic mock env with an analytically known head field
# ---------------------------------------------------------------------------

class LinearHeadEnv:
    """Env whose head field is ``h[r, c] = base + gradient * x[c]``.

    The head varies linearly in x and not at all in y, so the central
    difference reproduces the exact gradient everywhere in the domain and the
    Darcy velocity is spatially constant:

        vx = -(K / n) * gradient
        vy =  0.0

    That yields an exact, independently derivable expected displacement.
    """

    def __init__(self, nrow=7, ncol=9, K=4.0, n=0.25, gradient=0.1, base=1.0,
                 start=(2.0, 3.5, 0.0), max_steps=5):
        self.nrow = nrow
        self.ncol = ncol
        self.nRow = nrow
        self.nCol = ncol
        self.nlay = 1
        self.dRow = 2.0
        self.dCol = 3.0
        self.extentX = ncol * self.dCol
        self.extentY = nrow * self.dRow
        self.ENVTYPE = "1s-d"
        self.K = K
        self.nPor = n
        # head in physical x units, so d(head)/dx == gradient exactly
        cols = np.arange(ncol, dtype=float) * self.dCol
        self.heads = base + gradient * cols[None, :] + 0.0 * np.ones((nrow, 1))
        self._start = list(start)
        self.particleCoords = list(start)
        self.trajectories = {"x": [], "y": [], "z": []}
        self.timeStep = 1
        self.maxSteps = max_steps
        self.done = False
        self.truncated = False
        self.reward = 0.0
        self.rewardCurrent = 0.0
        self.observations = np.zeros(4)
        self.observationsVectorNormalized = np.zeros(4)
        self.info = {"timestep": 1, "max_steps": max_steps, "action": "up"}
        self.state = {}
        self.mf = None
        self.last_action = None
        self.last_obs_hash = None
        self.n_apply_action = 0
        self.n_runmodflow = 0
        self.n_runmp = 0
        self.n_ept = 0
        self.n_envhash = 0

    # --- pipeline hooks ----------------------------------------------------
    def _step_apply_action(self, action):
        self.last_action = action
        self.n_apply_action += 1

    def runMODFLOW(self, check=False):
        self.n_runmodflow += 1

    def runMODPATH(self):
        self.n_runmp += 1

    def evaluateParticleTracking(self):
        self.n_ept += 1

    def calculate_reward(self):
        self.reward = 1.0

    def update_state(self):
        self.state["particleX"] = self.particleCoords[0]

    def get_normalized_observations(self):
        self.observationsVectorNormalized = np.array([
            self.particleCoords[0],
            self.particleCoords[1],
            self.reward,
            self.timeStep,
        ])

    def get_normalized_stresses(self):
        pass

    def check_particle_state(self):
        pass

    def _feed_obs_hash(self, obs):
        self.last_obs_hash = np.asarray(obs)

    def update_envhash(self):
        self.n_envhash += 1

    def step(self, action, teardownOnFinish=True):
        self._step_apply_action(action)
        self.runMODFLOW()
        self.runMODPATH()
        self.evaluateParticleTracking()
        self.calculate_reward()
        self.update_state()
        self.get_normalized_observations()
        self.timeStep += 1
        self.info = {
            "timestep": self.timeStep,
            "max_steps": self.maxSteps,
            "action": action,
        }
        return self.observations, self.reward, self.done, self.truncated, self.info

    def reset(self, **kwargs):
        """FloPyEnv-style two-tuple reset."""
        self.particleCoords = list(self._start)
        self.trajectories = {"x": [], "y": [], "z": []}
        self.timeStep = 1
        self.done = False
        self.truncated = False
        self.rewardCurrent = 0.0
        return self.observations, {"timestep": 1}


class FiveTupleEnv(LinearHeadEnv):
    """Env whose ``reset`` already returns the full five-tuple."""

    def reset(self, **kwargs):
        super().reset(**kwargs)
        return self.observations, 0.0, False, False, {"timestep": 1}


class NonDictInfoEnv(LinearHeadEnv):
    """Env whose ``step`` returns a non-dict ``info``."""

    def step(self, action, teardownOnFinish=True):
        super().step(action, teardownOnFinish=teardownOnFinish)
        return self.observations, self.reward, self.done, self.truncated, "no-info"


class IdentityOnnxSession:
    """ONNX stand-in mapping the normalized head back onto itself.

    For an identity model the min-max normalise / predict / denormalise round
    trip must reproduce the input field exactly. That is an invariant of any
    correct implementation, independent of this module's current output.
    """

    def __init__(self):
        self.feeds = None

    def get_inputs(self):
        return [type("_In", (), {"name": "head"})()]

    def run(self, output_names, feeds):
        self.feeds = feeds["head"]
        return [np.asarray(feeds["head"], dtype=np.float32).copy()]


# ---------------------------------------------------------------------------
# Attribute extraction helpers
# ---------------------------------------------------------------------------

class TestGetters:
    def test_conductivity_reads_direct_attribute(self):
        assert sb._get_hydraulic_conductivity(LinearHeadEnv(K=7.5)) == pytest.approx(7.5)

    def test_conductivity_falls_back_to_lpf(self):
        env = LinearHeadEnv()
        del env.K
        lpf = type("_L", (), {"hk": np.full((1, 3, 3), 12.0)})()
        env.mf = type("_M", (), {"lpf": lpf})()
        assert sb._get_hydraulic_conductivity(env) == pytest.approx(12.0)

    def test_conductivity_skips_mock_values_and_defaults(self):
        from unittest.mock import MagicMock

        env = LinearHeadEnv()
        del env.K
        env.mf = type("_M", (), {"lpf": type("_L", (), {"hk": MagicMock})()})()
        assert sb._get_hydraulic_conductivity(env) == pytest.approx(10.0)

    def test_conductivity_defaults_when_absent(self):
        assert sb._get_hydraulic_conductivity(type("_Empty", (), {})()) == pytest.approx(10.0)

    def test_conductivity_ignores_unparseable_direct_value(self):
        env = LinearHeadEnv()
        env.K = "not-a-number"
        assert sb._get_hydraulic_conductivity(env) == pytest.approx(10.0)

    def test_porosity_reads_npor(self):
        assert sb._get_porosity(LinearHeadEnv(n=0.3)) == pytest.approx(0.3)

    def test_porosity_reads_alternate_names(self):
        assert sb._get_porosity(type("_E", (), {"porosity": 0.4})()) == pytest.approx(0.4)
        assert sb._get_porosity(
            type("_E", (), {"effective_porosity": 0.5})()) == pytest.approx(0.5)

    def test_porosity_defaults(self):
        assert sb._get_porosity(type("_Empty", (), {})()) == pytest.approx(0.2)

    def test_head_field_two_dimensional_passthrough(self):
        env = LinearHeadEnv()
        out = sb._get_head_field(env)
        assert out.shape == (env.nrow, env.ncol)
        assert np.allclose(out, env.heads)

    def test_head_field_collapses_first_layer(self):
        env = LinearHeadEnv()
        env.heads = env.heads[None, :, :]
        out = sb._get_head_field(env)
        assert out.ndim == 2
        assert np.allclose(out, env.heads[0])

    def test_grid_prefers_drow_dcol(self):
        env = LinearHeadEnv()
        assert sb._get_grid(env) == (2.0, 3.0, env.nrow, env.ncol)

    def test_grid_falls_back_to_delr_delc(self):
        env = LinearHeadEnv()
        del env.dRow
        del env.dCol
        env.delr = 5.0
        env.delc = 6.0
        assert sb._get_grid(env) == (5.0, 6.0, env.nrow, env.ncol)

    def test_grid_defaults_cell_size_to_one(self):
        env = LinearHeadEnv()
        del env.dRow
        del env.dCol
        assert sb._get_grid(env)[:2] == (1.0, 1.0)


# ---------------------------------------------------------------------------
# Darcy velocity against the closed-form solution
# ---------------------------------------------------------------------------

class TestDarcyVelocity:
    """Reference: for ``h[r, c] = base + gradient * c`` the central difference
    reproduces the exact gradient, so ``vx = -(K/n) * gradient`` and ``vy = 0``.
    """

    def test_velocity_matches_closed_form(self):
        env = LinearHeadEnv(K=4.0, n=0.25, gradient=0.1)
        head = sb._get_head_field(env)
        vx, vy = sb._darcy_velocity(head, 12.0, 6.0, 4.0, 0.25, 3.0, 3.0, env.nrow, env.ncol)
        assert vx == pytest.approx(-(4.0 / 0.25) * 0.1)
        assert vy == pytest.approx(0.0)

    def test_flow_follows_gradient_downhill(self):
        env = LinearHeadEnv(gradient=0.2)
        head = sb._get_head_field(env)
        vx, _ = sb._darcy_velocity(head, 9.0, 6.0, 4.0, 0.25, 3.0, 3.0, env.nrow, env.ncol)
        assert vx < 0.0, "head increases eastward, so flow must go west"

        reversed_head = head[:, ::-1]
        vx_rev, _ = sb._darcy_velocity(
            reversed_head, 9.0, 6.0, 4.0, 0.25, 3.0, 3.0, env.nrow, env.ncol)
        assert vx_rev > 0.0, "reversing the gradient must reverse the flow"

    def test_magnitude_scales_linearly_with_conductivity(self):
        env = LinearHeadEnv()
        head = sb._get_head_field(env)
        vx_slow, _ = sb._darcy_velocity(head, 9.0, 6.0, 1.0, 0.25, 3.0, 3.0, env.nrow, env.ncol)
        vx_fast, _ = sb._darcy_velocity(head, 9.0, 6.0, 4.0, 0.25, 3.0, 3.0, env.nrow, env.ncol)
        assert vx_slow != 0.0
        assert vx_fast == pytest.approx(4.0 * vx_slow)

    def test_clipping_keeps_query_inside_domain(self):
        env = LinearHeadEnv()
        head = sb._get_head_field(env)
        interior = sb._darcy_velocity(head, 12.0, 6.0, 4.0, 0.25, 3.0, 3.0, env.nrow, env.ncol)
        outside = sb._darcy_velocity(head, 1e6, -1e6, 4.0, 0.25, 3.0, 3.0, env.nrow, env.ncol)
        assert all(np.isfinite(v) for v in outside)
        assert outside[0] == pytest.approx(interior[0])


# ---------------------------------------------------------------------------
# Analytical Darcy step: RK4 exactness, bounds, bookkeeping
# ---------------------------------------------------------------------------

class TestAnalyticalDarcyStep:
    def test_displacement_matches_exact_constant_velocity_solution(self):
        env = LinearHeadEnv(K=4.0, n=0.25, gradient=0.1, start=(12.0, 6.0, 0.0))
        expected_vx = -(4.0 / 0.25) * 0.1
        sb.analytical_darcy_step(env, dt=1.0)
        assert env.particleCoords[0] == pytest.approx(12.0 + expected_vx * 1.0)
        assert env.particleCoords[1] == pytest.approx(6.0)

    def test_result_independent_of_substep_count_for_constant_velocity(self):
        coarse = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        fine = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        sb.analytical_darcy_step(coarse, dt=1.0, n_substeps=1)
        sb.analytical_darcy_step(fine, dt=1.0, n_substeps=8)
        assert coarse.particleCoords == pytest.approx(fine.particleCoords)

    def test_displacement_scales_linearly_in_time(self):
        one = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        two = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        sb.analytical_darcy_step(one, dt=1.0)
        sb.analytical_darcy_step(two, dt=2.0)
        assert two.particleCoords[0] - 12.0 == pytest.approx(2.0 * (one.particleCoords[0] - 12.0))

    def test_particle_moves_downgradient(self):
        env = LinearHeadEnv(gradient=0.1, start=(12.0, 6.0, 0.0))
        x0 = env.particleCoords[0]
        sb.analytical_darcy_step(env, dt=1.0)
        assert env.particleCoords[0] < x0

    def test_particle_stays_within_bounds(self):
        env = LinearHeadEnv(start=(1.0, 1.0, 0.0))
        for _ in range(200):
            sb.analytical_darcy_step(env, dt=1.0)
            assert 0.0 <= env.particleCoords[0] <= env.extentX
            assert 0.0 <= env.particleCoords[1] <= env.extentY

    def test_depth_is_preserved(self):
        env = LinearHeadEnv(start=(12.0, 6.0, -3.25))
        sb.analytical_darcy_step(env, dt=1.0)
        assert env.particleCoords[2] == pytest.approx(-3.25)

    def test_trajectory_records_the_full_segment(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        sb.analytical_darcy_step(env, dt=1.0)
        seg_x = env.trajectories["x"][-1]
        seg_y = env.trajectories["y"][-1]
        assert len(seg_x) == 2
        assert seg_x[0] == pytest.approx(12.0)
        assert seg_x[1] == pytest.approx(env.particleCoords[0])
        assert seg_y[0] == pytest.approx(6.0)
        assert np.allclose(env.trajectories["z"][-1], [0.0, 0.0])

    def test_missing_trajectory_container_is_created(self):
        env = LinearHeadEnv()
        env.trajectories = None
        sb.analytical_darcy_step(env, dt=1.0)
        assert set(env.trajectories) == {"x", "y", "z"}
        assert len(env.trajectories["x"]) == 1


# ---------------------------------------------------------------------------
# SurrogateBoost wrapper
# ---------------------------------------------------------------------------

class TestSurrogateBoostInit:
    def test_defaults_derive_real_every_from_fast_steps(self):
        boost = sb.SurrogateBoost(LinearHeadEnv(), fast_steps=4)
        assert boost.real_every == 5
        assert boost._step_count == 0
        assert boost._onnx_session is None
        assert boost.dt == 1.0

    def test_real_every_can_be_overridden(self):
        boost = sb.SurrogateBoost(LinearHeadEnv(), fast_steps=4, real_every=2)
        assert boost.real_every == 2

    def test_repr_names_the_configuration(self):
        text = repr(sb.SurrogateBoost(LinearHeadEnv(), fast_steps=3))
        assert "SurrogateBoost" in text
        assert "fast_steps=3" in text
        assert "real_every=4" in text
        assert "1s-d" in text

    def test_repr_tolerates_env_without_type(self):
        env = LinearHeadEnv()
        del env.ENVTYPE
        assert "env=?" in repr(sb.SurrogateBoost(env))


class TestSurrogateBoostReset:
    def test_normalizes_two_tuple_reset_into_five_tuple(self):
        out = sb.SurrogateBoost(LinearHeadEnv()).reset()
        assert len(out) == 5
        obs, reward, done, truncated, info = out
        assert isinstance(obs, np.ndarray)
        assert reward == 0.0
        assert done is False
        assert truncated is False
        assert info == {"timestep": 1}

    def test_passes_through_five_tuple_reset(self):
        out = sb.SurrogateBoost(FiveTupleEnv()).reset()
        assert len(out) == 5
        assert out[4] == {"timestep": 1}

    def test_clears_counters_and_timing(self):
        boost = sb.SurrogateBoost(LinearHeadEnv(), fast_steps=2)
        boost.step("up")
        assert boost._step_count == 1
        assert boost.timing["n_fast"] == 1
        boost.reset()
        assert boost._step_count == 0
        assert boost.timing["n_fast"] == 0
        assert boost.timing["n_real"] == 0


class TestSurrogateBoostStepRouting:
    def test_steps_alternate_between_fast_and_real(self):
        boost = sb.SurrogateBoost(LinearHeadEnv(), fast_steps=2)
        modes = [boost.step("up")[4]["boost_mode"] for _ in range(4)]
        assert modes == ["fast", "fast", "real", "fast"]

    def test_info_carries_mode_and_step_index(self):
        _, _, _, _, info = sb.SurrogateBoost(LinearHeadEnv(), fast_steps=1).step("down")
        assert info["boost_step"] == 1
        assert info["boost_mode"] == "fast"
        assert info["action"] == "down"

    def test_fast_step_applies_action_and_advances_advection(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        sb.SurrogateBoost(env, fast_steps=9).step("up")
        assert env.n_apply_action == 1
        assert env.last_action == "up"
        assert env.particleCoords[0] < 12.0

    def test_fast_step_never_invokes_the_solver(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        sb.SurrogateBoost(env, fast_steps=9).step("up")
        assert env.n_runmodflow == 0
        assert env.n_runmp == 0
        assert env.n_ept == 0

    def test_fast_step_bookkeeping_and_observation_sync(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        obs, reward, _, _, _ = sb.SurrogateBoost(env, fast_steps=9).step("up")
        assert np.allclose(obs, env.observationsVectorNormalized)
        assert np.allclose(obs, env.last_obs_hash)
        assert reward == pytest.approx(1.0)
        assert env.rewardCurrent == pytest.approx(1.0)
        assert env.timeStep == 2
        assert env.n_envhash == 1
        assert env.state["particleX"] == pytest.approx(env.particleCoords[0])

    def test_real_step_bypasses_modpath_with_advection(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        boost = sb.SurrogateBoost(env, fast_steps=1)
        boost.step("up")  # fast step warms the cycle
        env.n_runmp = 0
        traj_before = len(env.trajectories["x"])
        x0 = env.particleCoords[0]
        _, _, _, _, info = boost.step("up")
        assert info["boost_mode"] == "real"
        assert env.n_runmp == 0, "MODPATH must be replaced by the analytical step"
        assert len(env.trajectories["x"]) == traj_before + 1, "Darcy advection must run"
        assert env.particleCoords[0] < x0, "advection must move the particle downgradient"

    def test_real_step_restores_original_env_methods(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        mp_fn = type(env).runMODPATH
        ept_fn = type(env).evaluateParticleTracking
        boost = sb.SurrogateBoost(env, fast_steps=1)
        boost.step("up")
        boost.step("up")
        assert env.runMODPATH.__func__ is mp_fn
        assert env.evaluateParticleTracking.__func__ is ept_fn
        env.runMODPATH()
        assert env.n_runmp == 1, "restored method must be callable again"

    def test_real_step_wraps_non_dict_info(self):
        env = NonDictInfoEnv(start=(12.0, 6.0, 0.0))
        boost = sb.SurrogateBoost(env, fast_steps=1)
        boost.step("up")
        _, _, _, _, info = boost.step("up")
        assert info == {"boost_mode": "real", "boost_step": 2}

    def test_real_step_restores_methods_even_when_pipeline_raises(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        mp_fn = type(env).runMODPATH
        ept_fn = type(env).evaluateParticleTracking

        def exploding_step(action, teardownOnFinish=True):
            raise RuntimeError("pipeline failure")

        env.step = exploding_step
        boost = sb.SurrogateBoost(env, fast_steps=1)
        boost.step("up")
        with pytest.raises(RuntimeError):
            boost.step("up")
        assert env.runMODPATH.__func__ is mp_fn
        assert env.evaluateParticleTracking.__func__ is ept_fn


class TestSurrogateBoostOnnx:
    def test_predict_without_session_returns_current_heads(self):
        env = LinearHeadEnv()
        assert sb.SurrogateBoost(env)._predict_head_onnx() is env.heads

    def test_fast_step_keeps_steady_state_heads_without_session(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        before = np.array(env.heads, copy=True)
        sb.SurrogateBoost(env, fast_steps=9).step("up")
        assert np.allclose(env.heads, before)

    def test_identity_model_round_trips_the_head_field(self):
        env = LinearHeadEnv(gradient=0.1, base=2.5)
        boost = sb.SurrogateBoost(env)
        session = IdentityOnnxSession()
        boost._onnx_session = session
        before = np.array(env.heads, copy=True)
        out = boost._predict_head_onnx()
        assert np.allclose(out, before, atol=1e-6)
        assert session.feeds.dtype == np.float32
        assert session.feeds.min() == pytest.approx(0.0, abs=1e-6)
        assert session.feeds.max() == pytest.approx(1.0, abs=1e-6)

    def test_identity_model_handles_three_dimensional_heads(self):
        env = LinearHeadEnv()
        env.heads = env.heads[None, :, :]
        boost = sb.SurrogateBoost(env)
        boost._onnx_session = IdentityOnnxSession()
        out = boost._predict_head_onnx()
        assert out.shape == (env.nrow, env.ncol)
        assert np.allclose(out, env.heads[0], atol=1e-6)

    def test_flat_head_field_does_not_divide_by_zero(self):
        env = LinearHeadEnv()
        env.heads = np.full((env.nrow, env.ncol), 3.0)
        boost = sb.SurrogateBoost(env)

        class ConstantSession(IdentityOnnxSession):
            def run(self, output_names, feeds):
                self.feeds = feeds["head"]
                return [np.zeros_like(feeds["head"])]

        session = ConstantSession()
        boost._onnx_session = session
        out = boost._predict_head_onnx()
        assert np.isfinite(out).all()
        assert session.feeds.min() == pytest.approx(0.0, abs=1e-6)

    def test_fast_step_queries_a_loaded_model(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0), gradient=0.1)
        boost = sb.SurrogateBoost(env, fast_steps=9)
        session = IdentityOnnxSession()
        boost._onnx_session = session
        boost.step("up")
        assert session.feeds is not None, "a loaded model must be queried each fast step"

    def test_load_onnx_warns_and_falls_back_on_failure(self, monkeypatch):
        class BrokenOrt:
            @staticmethod
            def InferenceSession(path):
                raise RuntimeError("onnxruntime unavailable in this environment")

        monkeypatch.setitem(sys.modules, "onnxruntime", BrokenOrt)
        env = LinearHeadEnv()
        with pytest.warns(UserWarning, match="could not be loaded"):
            boost = sb.SurrogateBoost(env, surrogate_model="missing.onnx")
        assert boost.surrogate_model == "missing.onnx"
        assert boost._onnx_session is None
        assert np.isfinite(boost._predict_head_onnx()).all()


class TestSurrogateBoostTiming:
    def test_timing_is_zeroed_before_any_step(self):
        timing = sb.SurrogateBoost(LinearHeadEnv()).timing
        assert timing["n_fast"] == 0
        assert timing["n_real"] == 0
        assert timing["total_fast_s"] == 0.0
        assert timing["avg_fast_ms"] == 0.0
        assert timing["speedup"] == float("inf")

    def test_counts_accumulate_per_mode(self):
        boost = sb.SurrogateBoost(LinearHeadEnv(), fast_steps=1)
        for _ in range(4):
            boost.step("up")
        timing = boost.timing
        assert timing["n_fast"] == 2
        assert timing["n_real"] == 2
        assert timing["total_fast_s"] > 0.0
        assert timing["avg_real_ms"] > 0.0
        assert np.isfinite(timing["speedup"])



# ===========================================================================
# Part 2 - the top-level twin module: flopyarcade/surrogate_boost.py
# ===========================================================================
# This is a separate module, not an alias: it advances the particle with a
# single Euler step instead of the package twin's RK4 integration, and it is
# the module the public ``flopyarcade.surrogate_boost`` name resolves to. Only
# the statements it still misses are exercised below, and every assertion is
# still an independent reference or a stated invariant.


class TestSurrogateBoostTwinGetters:
    def test_unparseable_direct_conductivity_falls_through(self):
        env = LinearHeadEnv()
        env.K = "not-a-number"
        assert tb._get_hydraulic_conductivity(env) == pytest.approx(10.0)

    def test_lpf_without_known_attributes_defaults(self):
        env = LinearHeadEnv()
        del env.K
        env.mf = type("_M", (), {"lpf": type("_L", (), {})()})()
        assert tb._get_hydraulic_conductivity(env) == pytest.approx(10.0)

    def test_lpf_mock_values_are_skipped(self):
        from unittest.mock import MagicMock

        env = LinearHeadEnv()
        del env.K
        env.mf = type("_M", (), {"lpf": type("_L", (), {"hk": MagicMock()})()})()
        assert tb._get_hydraulic_conductivity(env) == pytest.approx(10.0)

    def test_lpf_non_numeric_values_are_skipped(self):
        env = LinearHeadEnv()
        del env.K
        env.mf = type("_M", (), {"lpf": type("_L", (), {"hk": object()})()})()
        assert tb._get_hydraulic_conductivity(env) == pytest.approx(10.0)

    def test_unparseable_porosity_is_ignored(self):
        env = LinearHeadEnv()
        env.nPor = "deep"
        assert tb._get_porosity(env) == pytest.approx(0.2)

    def test_grid_falls_back_to_delr_and_delc(self):
        env = LinearHeadEnv()
        del env.dRow
        del env.dCol
        env.delr = 5.0
        env.delc = 6.0
        assert tb._get_grid(env)[:2] == (5.0, 6.0)

    def test_grid_defaults_missing_cell_size_to_one(self):
        env = LinearHeadEnv()
        del env.dRow
        del env.dCol
        assert tb._get_grid(env)[:2] == (1.0, 1.0)


class TestSurrogateBoostTwinStep:
    """Reference: with a linear head field the velocity is spatially constant,
    so the twin's single Euler step is exact and displacement scales with dt.
    """

    def test_euler_displacement_matches_the_closed_form(self):
        env = LinearHeadEnv(K=4.0, n=0.25, gradient=0.1, start=(12.0, 6.0, 0.0))
        vx = -(4.0 / 0.25) * 0.1
        tb.analytical_darcy_step(env, dt=1.0)
        assert env.particleCoords[0] == pytest.approx(12.0 + vx)
        assert env.particleCoords[1] == pytest.approx(6.0)

    def test_displacement_scales_linearly_in_time(self):
        one = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        two = LinearHeadEnv(start=(12.0, 6.0, 0.0))
        tb.analytical_darcy_step(one, dt=1.0)
        tb.analytical_darcy_step(two, dt=2.0)
        assert two.particleCoords[0] - 12.0 == pytest.approx(2.0 * (one.particleCoords[0] - 12.0))

    def test_trajectory_container_is_created_when_missing(self):
        env = LinearHeadEnv()
        env.trajectories = None
        tb.analytical_darcy_step(env, dt=1.0)
        assert set(env.trajectories) == {"x", "y", "z"}
        assert len(env.trajectories["x"]) == 1

    def test_particle_is_clipped_to_the_domain(self):
        env = LinearHeadEnv(start=(0.5, 6.0, 0.0))
        for _ in range(500):
            tb.analytical_darcy_step(env, dt=1.0)
            assert 0.0 <= env.particleCoords[0] <= env.extentX


class TestSurrogateBoostTwinOnnx:
    def test_reset_normalizes_a_two_tuple(self):
        out = tb.SurrogateBoost(LinearHeadEnv()).reset()
        assert len(out) == 5
        obs, reward, done, truncated, info = out
        assert isinstance(obs, np.ndarray)
        assert reward == 0.0
        assert done is False
        assert truncated is False
        assert info == {"timestep": 1}

    def test_predict_without_a_session_returns_the_current_heads(self):
        env = LinearHeadEnv()
        assert tb.SurrogateBoost(env)._predict_head_onnx() is env.heads

    def test_identity_model_round_trips_the_head_field(self):
        env = LinearHeadEnv(gradient=0.1, base=2.5)
        boost = tb.SurrogateBoost(env)
        session = IdentityOnnxSession()
        boost._onnx_session = session
        before = np.array(env.heads, copy=True)
        assert np.allclose(boost._predict_head_onnx(), before, atol=1e-6)
        assert session.feeds.dtype == np.float32
        assert session.feeds.min() == pytest.approx(0.0, abs=1e-6)
        assert session.feeds.max() == pytest.approx(1.0, abs=1e-6)

    def test_three_dimensional_heads_are_collapsed(self):
        env = LinearHeadEnv()
        env.heads = env.heads[None, :, :]
        boost = tb.SurrogateBoost(env)
        boost._onnx_session = IdentityOnnxSession()
        out = boost._predict_head_onnx()
        assert out.shape == (env.nrow, env.ncol)
        assert np.allclose(out, env.heads[0], atol=1e-6)

    def test_fast_step_queries_a_loaded_model(self):
        env = LinearHeadEnv(start=(12.0, 6.0, 0.0), gradient=0.1)
        boost = tb.SurrogateBoost(env, fast_steps=9)
        session = IdentityOnnxSession()
        boost._onnx_session = session
        boost.step("up")
        assert session.feeds is not None, "a loaded model must be queried each fast step"
        assert np.isfinite(boost._predict_head_onnx()).all()

    def test_load_onnx_wires_up_the_runtime_session(self, monkeypatch):
        class FakeOrt:
            @staticmethod
            def InferenceSession(path):
                return IdentityOnnxSession()

        monkeypatch.setitem(sys.modules, "onnxruntime", FakeOrt)
        env = LinearHeadEnv()
        boost = tb.SurrogateBoost(env, surrogate_model="model.onnx")
        assert boost._onnx_session is not None
        assert np.isfinite(boost._predict_head_onnx()).all()


class TestSurrogateBoostTwinRealStep:
    def test_real_step_wraps_a_non_dict_info(self):
        env = NonDictInfoEnv(start=(12.0, 6.0, 0.0))
        boost = tb.SurrogateBoost(env, fast_steps=1)
        boost.step("up")
        _, _, _, _, info = boost.step("up")
        assert info == {"boost_mode": "real", "boost_step": 2}


# ===========================================================================
# Part 3 - flopyarcade/surrogate_bayes_opt.py
# ===========================================================================
# scikit-learn is not declared as a dependency anywhere in this project (it is
# only excluded from the standalone builds and muted in mypy), so _HAS_SKLEARN
# is False in every supported environment and the Gaussian-process branches are
# unreachable here. The tests below cover what is genuinely reachable without
# it and assert properties of the acquisition function, not recorded output.


class TestExpectedImprovementInvariants:
    def test_zero_uncertainty_collapses_to_the_improvement_gap(self):
        # sigma -> 0: EI degenerates to the pure improvement term
        assert bo.expected_improvement(mu=0.5, sigma=0.0, best_value=1.0, xi=0.01) == pytest.approx(0.49)
        assert bo.expected_improvement(mu=2.0, sigma=1e-15, best_value=1.0, xi=0.0) == pytest.approx(0.0)

    def test_is_never_negative(self):
        for mu in (-1.0, 0.0, 0.5, 1.0, 3.0):
            for sigma in (1e-9, 0.01, 1.0, 5.0):
                assert bo.expected_improvement(mu, sigma, 0.0) >= 0.0

    def test_decreases_monotonically_with_a_worse_prediction(self):
        values = [bo.expected_improvement(mu, 0.5, 0.0) for mu in (-0.5, 0.0, 0.5, 2.0)]
        assert values == sorted(values, reverse=True)

    def test_uncertainty_bonus_grows_with_sigma_at_the_incumbent(self):
        low = bo.expected_improvement(0.0, 0.01, 0.0)
        high = bo.expected_improvement(0.0, 2.0, .0)
        assert high > low

    def test_exploration_weight_lowers_expected_improvement(self):
        base = bo.expected_improvement(0.4, 0.5, 0.0, xi=0.0)
        shifted = bo.expected_improvement(0.4, 0.5, 0.0, xi=1.0)
        assert shifted <= base


class TestSurrogateBayesOptimizerGaps:
    def test_get_best_requires_at_least_one_observation(self):
        opt = bo.SurrogateBayesOptimizer({"x": (0.0, 1.0)}, n_cheap_runs=2, seed=3)
        with pytest.raises(ValueError, match="No observations"):
            opt.get_best()

    def test_report_covers_categorical_spaces_and_empty_history(self):
        opt = bo.SurrogateBayesOptimizer(
            {"algo": ["sgd", "adam"], "lr": (0.001, 0.1)}, n_cheap_runs=0, seed=1
        )
        assert opt.get_history() == []
        report = bo.format_bayes_opt_report(opt)
        assert "categorical" in report
        assert "sgd" in report
        assert "No observations recorded." in report
