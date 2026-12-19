"""Tests for flopyarcade.surrogate_boost — C1 hybrid surrogate boost."""
import sys
import os
import time
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Lightweight mock env (no flopy / MODFLOW needed)
# ---------------------------------------------------------------------------
class MockEnv:
    """Minimal env mimicking the FloPyEnv attributes needed by surrogate_boost."""

    def __init__(self, nrow=25, ncol=25, K=10.0, n=0.2, maxSteps=10):
        self.nrow = nrow
        self.ncol = ncol
        self.nRow = nrow
        self.nCol = ncol
        self.nlay = 1
        self.dRow = 1.0
        self.dCol = 1.0
        self.delr = 1.0
        self.delc = 1.0
        self.extentX = ncol * self.dCol
        self.extentY = nrow * self.dRow
        self.ENVTYPE = '1s-d'
        self.K = K
        self.nPor = n
        # Linear head field: h[r, c] = c * 0.1 (increases eastward)
        self.heads = np.tile(np.linspace(0, 1, ncol), (nrow, 1))
        # Particle starts at (1.0, nrow/2, 0)
        self.particleCoords = [1.0, float(nrow / 2), 0.0]
        self.trajectories = {'x': [], 'y': [], 'z': []}
        self.timeStep = 1
        self.maxSteps = maxSteps
        self.done = False
        self.truncated = False
        self.reward = 0.0
        self.rewardCurrent = 0.0
        self.observations = np.zeros(5)
        self.observationsVectorNormalized = np.zeros(5)
        self.info = {'timestep': 1, 'max_steps': maxSteps, 'action': 'up'}
        self._last_action = 'up'
        self.state = {}
        # Simple mf mock with known K
        self.mf = type('M', (), {'lpf': type('L', (), {'hk': np.full((1, nrow, ncol), K)})})()
        self._mf_real_call_count = 0

    # Pipeline methods that SurrogateBoost calls
    def _step_apply_action(self, action):
        self._last_action = action

    def runMODFLOW(self, check=False):
        """Simulate a real MODFLOW solve (just bumps the call count)."""
        self._mf_real_call_count += 1

    def runMODPATH(self):
        """No-op MODPATH (mock)."""
        pass

    def evaluateParticleTracking(self):
        """No-op particle tracking (mock)."""
        pass

    def step(self, action, teardownOnFinish=True):
        """Minimal step pipeline for mock env."""
        self._step_apply_action(action)
        self.runMODFLOW()
        from flopyarcade.surrogate_boost import analytical_darcy_step
        analytical_darcy_step(self, dt=1.0)
        self.calculate_reward()
        self.update_state()
        self.get_normalized_observations()
        self.timeStep += 1
        self.done = self.timeStep >= self.maxSteps
        self.info = {'timestep': self.timeStep, 'max_steps': self.maxSteps, 'action': action}
        return self.observations, self.reward, self.done, False, self.info

    def calculate_reward(self):
        x = self.particleCoords[0]
        self.reward = max(0.0, 100.0 - abs(x - 50.0))
        self.gameReward = self.reward

    def update_state(self):
        self.state['particleX'] = self.particleCoords[0]

    def get_normalized_observations(self):
        self.observationsVectorNormalized = np.array([
            self.particleCoords[0] / self.extentX,
            self.particleCoords[1] / self.extentY,
            self.particleCoords[2],
            self.reward / 100.0,
            self.timeStep / self.maxSteps,
        ])

    def get_normalized_stresses(self):
        pass

    def check_particle_state(self):
        pass

    def _feed_obs_hash(self, obs):
        pass

    def update_envhash(self):
        pass

    def reset(self, **kw):
        self.timeStep = 1
        self.done = False
        self.truncated = False
        self.rewardCurrent = 0.0
        self.particleCoords = [1.0, float(self.nrow / 2), 0.0]
        self.trajectories = {'x': [], 'y': [], 'z': []}
        self._mf_real_call_count = 0
        return self.observations, 0.0, False, False, {}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAnalyticalDarcyStep:
    def test_particle_moves_west(self):
        """With head increasing eastward, Darcy flow goes west (high to low)."""
        from flopyarcade.surrogate_boost import analytical_darcy_step
        env = MockEnv()
        x0 = env.particleCoords[0]
        analytical_darcy_step(env, dt=1.0)
        x1 = env.particleCoords[0]
        assert x1 < x0, f"Particle should move west (high->low): {x0} -> {x1}"

    def test_particle_stays_in_bounds(self):
        """Particle must remain within [0, extentX] x [0, extentY]."""
        from flopyarcade.surrogate_boost import analytical_darcy_step
        env = MockEnv()
        for _ in range(200):
            analytical_darcy_step(env, dt=1.0)
            assert 0.0 <= env.particleCoords[0] <= env.extentX
            assert 0.0 <= env.particleCoords[1] <= env.extentY

    def test_trajectory_appended(self):
        """Each analytical step appends to trajectories."""
        from flopyarcade.surrogate_boost import analytical_darcy_step
        env = MockEnv()
        n0 = len(env.trajectories['x'])
        analytical_darcy_step(env, dt=1.0)
        assert len(env.trajectories['x']) == n0 + 1

    def test_darcy_velocity_direction(self):
        """Velocity should point from high to low head (west, since head increases east)."""
        from flopyarcade.surrogate_boost import _darcy_velocity
        head = np.tile(np.linspace(0, 1, 25), (25, 1))
        vx, vy = _darcy_velocity(head, 5.0, 12.0, K=10.0, n=0.2,
                                  cell_r=1.0, cell_c=1.0, nrow=25, ncol=25)
        assert vx < 0, f"Expected westward velocity (high->low), got vx={vx}"
        assert abs(vy) < 1e-6, f"Expected zero vy, got vy={vy}"

    def test_darcy_boundary_handling(self):
        """Velocity computation should not crash at grid boundaries."""
        from flopyarcade.surrogate_boost import _darcy_velocity
        head = np.random.randn(10, 10)
        vx, vy = _darcy_velocity(head, 0.0, 0.0, 1.0, 0.2, 1.0, 1.0, 10, 10)
        assert np.isfinite(vx) and np.isfinite(vy)
        vx, vy = _darcy_velocity(head, 9.0, 9.0, 1.0, 0.2, 1.0, 1.0, 10, 10)
        assert np.isfinite(vx) and np.isfinite(vy)

    def test_get_hydraulic_conductivity_from_mf(self):
        """K should be extracted from mf.lpf.hk."""
        from flopyarcade.surrogate_boost import _get_hydraulic_conductivity
        env = MockEnv(K=25.0)
        assert _get_hydraulic_conductivity(env) == pytest.approx(25.0)

    def test_get_porosity(self):
        """Porosity should default to 0.2."""
        from flopyarcade.surrogate_boost import _get_porosity
        env = MockEnv()
        assert _get_porosity(env) == pytest.approx(0.2)


class TestSurrogateBoost:
    def test_init_defaults(self):
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv()
        boost = SurrogateBoost(env)
        assert boost.fast_steps == 9
        assert boost.real_every == 10
        assert boost.surrogate_model is None
        assert boost.dt == 1.0

    def test_reset_resets_counter(self):
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv()
        boost = SurrogateBoost(env)
        boost._step_count = 42
        boost.reset()
        assert boost._step_count == 0

    def test_fast_step_mode(self):
        """Steps 1-9 should use fast analytical mode."""
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv()
        boost = SurrogateBoost(env, fast_steps=9)
        boost.reset()
        for i in range(9):
            obs, rew, done, trunc, info = boost.step('up')
            assert info['boost_mode'] == 'fast', f"Step {i+1} should be fast"
        # No real MODFLOW calls during fast steps
        assert env._mf_real_call_count == 0

    def test_real_step_mode(self):
        """Step 10 should use real mode (calls runMODFLOW)."""
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv(maxSteps=20)
        boost = SurrogateBoost(env, fast_steps=9)
        boost.reset()
        for i in range(9):
            boost.step('up')
        obs, rew, done, trunc, info = boost.step('up')
        assert info['boost_mode'] == 'real', f"Step 10 should be real, got {info['boost_mode']}"
        assert env._mf_real_call_count == 1

    def test_reward_computed(self):
        """Reward should be finite after each step."""
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv()
        boost = SurrogateBoost(env)
        boost.reset()
        for _ in range(5):
            obs, rew, done, trunc, info = boost.step('up')
            assert np.isfinite(rew)

    def test_obs_shape(self):
        """Observation should be a 5-element array."""
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv()
        boost = SurrogateBoost(env)
        boost.reset()
        obs, _, _, _, _ = boost.step('up')
        assert obs.shape == (5,)

    def test_timing_stats(self):
        """Timing property should return valid stats."""
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv()
        boost = SurrogateBoost(env)
        boost.reset()
        for _ in range(10):
            boost.step('up')
        t = boost.timing
        assert t['n_fast'] == 9
        assert t['n_real'] == 1
        assert t['speedup'] > 0

    def test_repr(self):
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv()
        boost = SurrogateBoost(env, fast_steps=5)
        r = repr(boost)
        assert 'SurrogateBoost' in r
        assert 'fast_steps=5' in r
        assert '1s-d' in r

    def test_hybrid_cycle_20(self):
        """20 steps: should be 18 fast + 2 real."""
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv(maxSteps=25)
        boost = SurrogateBoost(env, fast_steps=9)
        boost.reset()
        for _ in range(20):
            boost.step('up')
        assert boost.timing['n_fast'] == 18
        assert boost.timing['n_real'] == 2
        assert env._mf_real_call_count == 2

    def test_real_step_count_30(self):
        """30 steps: should be 27 fast + 3 real."""
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv(maxSteps=40)
        boost = SurrogateBoost(env, fast_steps=9)
        boost.reset()
        for _ in range(30):
            boost.step('up')
        assert boost.timing['n_fast'] == 27
        assert boost.timing['n_real'] == 3

    def test_onnx_fallback(self):
        """If ONNX model cannot be loaded, should warn but not crash."""
        import warnings
        from flopyarcade.surrogate_boost import SurrogateBoost
        env = MockEnv()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            boost = SurrogateBoost(env, surrogate_model='/nonexistent/model.onnx')
        assert boost._onnx_session is None
        boost.reset()
        obs, rew, done, trunc, info = boost.step('up')
        assert np.isfinite(rew)


class TestImport:
    def test_import_from_package(self):
        """SurrogateBoost should be importable from flopyarcade."""
        from flopyarcade import SurrogateBoost
        assert SurrogateBoost is not None

    def test_in_all(self):
        import flopyarcade
        assert 'SurrogateBoost' in flopyarcade.__all__


# ---------------------------------------------------------------------------
# Integration test with real FloPyEnv (marked slow)
# ---------------------------------------------------------------------------

@pytest.mark.slow

@pytest.mark.skipif(
    not (lambda p: __import__('os').path.isfile(p) and __import__('os').path.getsize(p) > 0)(
        __import__('os').path.join(__import__('os').path.dirname(__import__('flopyarcade').__file__), 'simulators', 'linux', 'mf2005')
    ),
    reason='Real MODFLOW binary not available'
)
class TestIntegrationRealEnv:
    """Integration test with actual FloPyEnv (1s-d 25x25).
    
    Note: env is created with initWithSolution=True so it's ready to step.
    We do NOT call boost.reset() (which would re-init the model workspace).
    """

    def test_boost_runs_9_fast_steps(self):
        """Run 9 fast steps with SurrogateBoost on a real env."""
        from flopyarcade import FloPyEnv, SurrogateBoost
        env = FloPyEnv(
            ENVTYPE='1s-d', nRow=25, nCol=25,
            flagRender=False, flagSavePlot=False,
            initWithSolution=True, _seed=42
        )
        x0 = env.particleCoords[0]
        boost = SurrogateBoost(env, fast_steps=9)
        actions = ['up', 'up', 'down', 'left', 'right', 'up', 'down', 'up', 'up']
        for i, a in enumerate(actions):
            obs, rew, done, trunc, info = boost.step(a)
            assert info['boost_mode'] == 'fast', f"Step {i+1} should be fast"
            assert np.isfinite(rew)
            assert obs is not None
        x1 = env.particleCoords[0]
        t = boost.timing
        assert t['n_fast'] == 9
        assert t['n_real'] == 0
        # Particle should have moved (Darcy advection)
        assert abs(x1 - x0) > 0.01, f"Particle should move: {x0} -> {x1}"
        print(f"  Particle moved: {x0:.2f} -> {x1:.2f} (dx={x1-x0:.3f}m)")

    def test_boost_step10_is_real_mode(self):
        """Step 10 should be identified as real mode (calls runMODFLOW)."""
        from flopyarcade import FloPyEnv, SurrogateBoost
        env = FloPyEnv(
            ENVTYPE='1s-d', nRow=25, nCol=25,
            flagRender=False, flagSavePlot=False,
            initWithSolution=True, _seed=42
        )
        boost = SurrogateBoost(env, fast_steps=9)
        # 9 fast steps
        for _ in range(9):
            boost.step('up')
        # Step 10: should be real mode
        # Patch runMODPATH to no-op, evaluateParticleTracking to analytical
        from flopyarcade.surrogate_boost import analytical_darcy_step
        _orig_mp = env.runMODPATH
        _orig_ept = env.evaluateParticleTracking
        env.runMODPATH = lambda: None
        env.evaluateParticleTracking = lambda: analytical_darcy_step(env, dt=1.0)
        
        obs, rew, done, trunc, info = boost.step('up')
        
        env.runMODPATH = _orig_mp
        env.evaluateParticleTracking = _orig_ept
        
        assert info['boost_mode'] == 'real', f"Step 10 should be real, got {info['boost_mode']}"
        assert boost.timing['n_real'] == 1
        assert np.isfinite(rew)
        print(f"  Real step succeeded, reward={rew:.2f}")

    def test_speedup_fast_vs_real(self):
        """Verify both fast and real modes execute correctly and report timing.

        Note: On small grids (25x25), MODFLOW is so fast that speedup is
        marginal. The real advantage appears on 100x100+ grids (>20ms MF).
        This test validates correctness, not speedup at this scale.
        """
        from flopyarcade import FloPyEnv, SurrogateBoost
        from flopyarcade.surrogate_boost import analytical_darcy_step
        import time

        env = FloPyEnv(
            ENVTYPE='1s-d', nRow=25, nCol=25,
            flagRender=False, flagSavePlot=False,
            initWithSolution=True, _seed=42
        )
        boost = SurrogateBoost(env, fast_steps=9)

        # Time 9 fast steps (steps 1-9)
        t0 = time.perf_counter()
        for _ in range(9):
            obs, rew, done, trunc, info = boost.step('up')
            assert info['boost_mode'] == 'fast'
            assert np.isfinite(rew)
        t_fast = (time.perf_counter() - t0) / 9

        # Step 10: real mode (MODFLOW solve + analytical Darcy)
        t0 = time.perf_counter()
        obs, rew, done, trunc, info = boost.step('up')
        t_real = time.perf_counter() - t0
        assert info['boost_mode'] == 'real'
        assert np.isfinite(rew)

        print(f"  Fast: {t_fast*1000:.2f}ms, Real: {t_real*1000:.2f}ms")
        print(f"  Both modes produced finite rewards and valid observations")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-m', 'not slow'])
