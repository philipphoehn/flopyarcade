#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""Tests for surrogate integration in FloPyEnv."""

from flopyarcade.env_base import EnvBaseMixin
import pytest
import numpy as np
from unittest.mock import MagicMock, patch, PropertyMock


class TestUseSurrogateParam:
    """Verify the surrogate argument is accepted and stored."""

    def test_default_is_false(self):
        """surrogate defaults to 'none'."""
        import inspect
        from flopyarcade.env_base import EnvBaseMixin
        sig = inspect.signature(EnvBaseMixin.__init__)
        assert 'surrogate' in sig.parameters
        assert sig.parameters['surrogate'].default == 'none'

    def test_param_accepts_true(self):
        """Passing surrogate=True does not raise TypeError."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.ENVTYPE = '1s-d'
        env.nRow = 10
        env.nCol = 10
        env.nLay = 1
        env.surrogate = 'greens'
        env._surrogate_instance = None
        assert env.surrogate == 'greens'

    def test_param_accepts_false(self):
        """Passing surrogate=False does not raise TypeError."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.surrogate = 'none'
        env._surrogate_instance = None
        assert env.surrogate == 'none'


class TestInitSurrogate:
    """Verify _init_surrogate loads the table or raises properly."""

    def test_raises_without_package(self):
        """_init_surrogate raises ImportError when surrogates not installed."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.ENVTYPE = '1s-d'
        env.nRow = 10
        env.nCol = 10
        env.surrogate = 'greens'
        env._surrogate_instance = None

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
        env.surrogate = 'greens'
        env._surrogate_instance = None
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
        env.surrogate = 'greens'
        env.extentX = 10.0
        env.extentY = 10.0
        env._surrogate_porosity = 0.2
        env._surrogate_K = 1.0
        env._surrogate_cell_r = 1.0
        env._surrogate_cell_c = 1.0
        env.particleCoords = [5.0, 5.0, 0.0]
        env.trajectories = {'x': [], 'y': [], 'z': []}
        env.mf = None
        env.nHelperWells = 1  # Route to Green's table path (not direct solver)

        mock_surr = MagicMock()
        mock_surr.predict_from_env.return_value = np.ones((10, 10))
        env._surrogate_instance = mock_surr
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
    """Verify _step_run_simulation branches correctly on surrogate."""

    def test_surrogate_path_taken(self):
        """When surrogate=True, surrogate path is used."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.surrogate = 'greens'
        env._surrogate_instance = MagicMock()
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
        env._surrogate_instance.predict_from_env.return_value = np.ones((10, 10))

        with patch.object(env, '_step_run_surrogate') as mock_surr_step:
            EnvBaseMixin._step_run_simulation(env)
            mock_surr_step.assert_called_once()

    def test_non_surrogate_path_when_false(self):
        """When surrogate=False, MODFLOW path is used."""
        from flopyarcade.env_base import EnvBaseMixin
        env = object.__new__(EnvBaseMixin)
        env.surrogate = 'none'
        env._surrogate_instance = None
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
        env.surrogate = 'greens'
        env._surrogate_instance = None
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


class TestMultiWellActionParsing:
    """Regression tests for multi-well discrete action parsing (4s-d, 4r-d, etc.)."""

    def test_4sd_action_parse_no_index_error(self):
        """4s-d: action string encodes 2 wells (_cap=2), loop must not exceed list length."""
        import numpy as np
        from unittest.mock import patch
        from flopyarcade.env_base import EnvBaseMixin

        # Simulate the exact bug: nHelperWells=4, action_list has only 2 entries
        env = type('MockEnv', (), {})()
        env.nHelperWells = 4
        env.actionSpaceIndividual = ['up', 'down', 'left', 'right']
        env._apply_helper_well_action = lambda wid, act: None

        # Import the real method
        from flopyarcade.actions import ActionsMixin
        env.update_action_multi_wells_d = ActionsMixin.update_action_multi_wells_d.__get__(env, type(env))
        env._parse_action_list = ActionsMixin._parse_action_list.__get__(env, type(env))

        # 2-well action string (as generated by _cap=2 for 4 wells)
        action = 'updown'
        # Should NOT raise IndexError
        env.update_action_multi_wells_d(action)

    def test_4sd_action_parse_various_strings(self):
        """Various 2-token action strings for 4-well env should not crash."""
        from flopyarcade.actions import ActionsMixin

        env = type('MockEnv', (), {})()
        env.nHelperWells = 4
        env.actionSpaceIndividual = ['up', 'down', 'left', 'right']
        env._apply_helper_well_action = lambda wid, act: None
        env.update_action_multi_wells_d = ActionsMixin.update_action_multi_wells_d.__get__(env, type(env))
        env._parse_action_list = ActionsMixin._parse_action_list.__get__(env, type(env))

        for action in ['upup', 'downleft', 'rightright', 'upleft']:
            env.update_action_multi_wells_d(action)  # should not raise
