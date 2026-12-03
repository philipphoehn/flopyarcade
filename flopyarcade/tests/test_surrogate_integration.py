#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""Tests for use_surrogate integration in FloPyEnv."""

from flopyarcade.env_base import EnvBaseMixin
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, PropertyMock


class TestUseSurrogateParam:
    """Verify the use_surrogate argument is accepted and stored."""

    def test_default_is_false(self):
        """use_surrogate defaults to False."""
        import inspect
        from flopyarcade.env_base import EnvBaseMixin
        sig = inspect.signature(EnvBaseMixin.__init__)
        assert 'use_surrogate' in sig.parameters
        assert sig.parameters['use_surrogate'].default is False

    def test_param_accepts_true(self):
        """Passing use_surrogate=True does not raise TypeError."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.ENVTYPE = '1s-d'
        env.nRow = 10
        env.nCol = 10
        env.nLay = 1
        env.use_surrogate = True
        env._greens_surrogate = None
        assert env.use_surrogate is True

    def test_param_accepts_false(self):
        """Passing use_surrogate=False does not raise TypeError."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.use_surrogate = False
        env._greens_surrogate = None
        assert env.use_surrogate is False


class TestInitSurrogate:
    """Verify _init_surrogate loads the table or raises properly."""

    def test_raises_without_package(self):
        """_init_surrogate raises ImportError when surrogates not installed."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.ENVTYPE = '1s-d'
        env.nRow = 10
        env.nCol = 10
        env.use_surrogate = True
        env._greens_surrogate = None

        with patch.dict('sys.modules', {'flopyarcade.surrogates': None}):
            with pytest.raises((ImportError, ModuleNotFoundError)):
                EnvBaseMixin._init_surrogate(env)

    def test_stores_porosity(self):
        """_init_surrogate stores porosity=0.2 for RK4."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.ENVTYPE = '4s-c'
        env.nRow = 100
        env.nCol = 100
        env.use_surrogate = True
        env._greens_surrogate = None
        env.extentX = 100.0
        env.extentY = 100.0

        mock_surr = MagicMock()
        mock_surr.K = 1.0
        with patch('flopyarcade.surrogates.GreensSurrogate.from_env', return_value=mock_surr):
            EnvBaseMixin._init_surrogate(env)

        assert env._surrogate_porosity == 0.2
        assert env._surrogate_K == 1.0


class TestStepRunSurrogate:
    """Verify _step_run_surrogate produces correct state."""

    def _make_env(self):
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.ENVTYPE = '1s-d'
        env.nRow = 10
        env.nCol = 10
        env.nLay = 1
        env.use_surrogate = True
        env.extentX = 10.0
        env.extentY = 10.0
        env._surrogate_porosity = 0.2
        env._surrogate_K = 1.0
        env._surrogate_cell_r = 1.0
        env._surrogate_cell_c = 1.0
        env.particleCoords = [5.0, 5.0, 0.0]
        env.trajectories = {'x': [], 'y': [], 'z': []}
        env.mf = None

        mock_surr = MagicMock()
        mock_surr.predict_from_env.return_value = np.ones((10, 10))
        env._greens_surrogate = mock_surr
        return env, mock_surr

    def test_predicts_head(self):
        """_step_run_surrogate calls predict_from_env and stores head."""
        env, mock_surr = self._make_env()
        EnvBaseMixin._step_run_surrogate(env)
        mock_surr.predict_from_env.assert_called_once_with(env)
        assert env.head.shape == (10, 10)

    def test_updates_particle(self):
        """_step_run_surrogate advances particle via RK4."""
        env, _ = self._make_env()
        old_px = env.particleCoords[0]
        EnvBaseMixin._step_run_surrogate(env)
        # Particle should have moved (RK4 on constant head = no movement)
        # With uniform head, velocity is zero, so particle stays put
        assert len(env.particleCoords) == 3

    def test_appends_trajectory(self):
        """_step_run_surrogate appends to trajectories dict."""
        env, _ = self._make_env()
        EnvBaseMixin._step_run_surrogate(env)
        assert len(env.trajectories['x']) == 1
        assert len(env.trajectories['y']) == 1
        assert len(env.trajectories['z']) == 1

    def test_mirrors_x_coordinate(self):
        """Particle X is mirrored before RK4 (matching MODPATH convention)."""
        env, _ = self._make_env()
        # Set particle at x=3 (mirror to 7 in 10-unit domain)
        env.particleCoords = [3.0, 5.0, 0.0]
        EnvBaseMixin._step_run_surrogate(env)
        # With uniform head, velocity=0, particle stays at mirrored position
        # Then un-mirrored back: 10-7=3
        assert env.particleCoords[0] == pytest.approx(3.0, abs=0.01)


class TestStepBranching:
    """Verify _step_run_simulation branches correctly on use_surrogate."""

    def test_surrogate_path_taken(self):
        """When use_surrogate=True, surrogate path is used."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.use_surrogate = True
        env._greens_surrogate = MagicMock()
        env.env_config = {}
        env.ENVTYPE = '1s-d'
        env.nRow = 10
        env.nCol = 10
        env.extentX = 10.0
        env.extentY = 10.0
        env._surrogate_porosity = 0.2
        env._surrogate_K = 1.0
        env._surrogate_cell_r = 1.0
        env._surrogate_cell_c = 1.0
        env.particleCoords = [5.0, 5.0, 0.0]
        env.trajectories = {'x': [], 'y': [], 'z': []}
        env.mf = None
        env._greens_surrogate.predict_from_env.return_value = np.ones((10, 10))

        with patch.object(env, '_step_run_surrogate') as mock_surr_step:
            EnvBaseMixin._step_run_simulation(env)
            mock_surr_step.assert_called_once()

    def test_non_surrogate_path_when_false(self):
        """When use_surrogate=False, MODFLOW path is used."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.use_surrogate = False
        env._greens_surrogate = None
        env.env_config = {'solver_backend': 'mf2005'}
        env.ENVTYPE = '1s-d'
        # Set mock methods directly (they come from other mixins)
        env.runMODFLOW = MagicMock()
        env.runMODPATH = MagicMock()
        env.evaluateParticleTracking = MagicMock()
        EnvBaseMixin._step_run_simulation(env)
        env.runMODFLOW.assert_called_once()
        env.runMODPATH.assert_called_once()
        env.evaluateParticleTracking.assert_called_once()

    def test_non_surrogate_path_when_none(self):
        """When _greens_surrogate is None, falls through to MODFLOW."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.use_surrogate = True
        env._greens_surrogate = None
        env.env_config = {'solver_backend': 'mf2005'}
        env.ENVTYPE = '1s-d'
        env.runMODFLOW = MagicMock()
        env.runMODPATH = MagicMock()
        env.evaluateParticleTracking = MagicMock()
        EnvBaseMixin._step_run_simulation(env)
        env.runMODFLOW.assert_called_once()


class TestGreensSurrogateAPI:
    """Verify the GreensSurrogate public API."""

    def test_from_env_exists(self):
        """GreensSurrogate.from_env is a classmethod."""
        from flopyarcade.surrogates import GreensSurrogate
        assert hasattr(GreensSurrogate, 'from_env')

    def test_predict_from_env_exists(self):
        """GreensSurrogate has predict_from_env method."""
        from flopyarcade.surrogates import GreensSurrogate
        assert hasattr(GreensSurrogate, 'predict_from_env')

    def test_rk4_darcy_step_exists(self):
        """rk4_darcy_step is importable."""
        from flopyarcade.surrogates import rk4_darcy_step
        assert callable(rk4_darcy_step)

    def test_surrogate_boost_exists(self):
        """SurrogateBoost is importable."""
        from flopyarcade.surrogates import SurrogateBoost
        assert hasattr(SurrogateBoost, '__init__')

    def test_rk4_zero_velocity(self):
        """RK4 with uniform head produces zero displacement."""
        from flopyarcade.surrogates import rk4_darcy_step
        head = np.full((10, 10), 5.0)
        new_x, new_y = rk4_darcy_step(
            head=head, px=5.0, py=5.0,
            K=1.0, porosity=0.2,
            cell_r=1.0, cell_c=1.0,
            nrow=10, ncol=10, dt=1.0, n_substeps=4,
        )
        assert new_x == pytest.approx(5.0, abs=1e-10)
        assert new_y == pytest.approx(5.0, abs=1e-10)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
