"""Test solver_backend dispatch routing in _step_run_simulation.

Uses mocks to verify the correct solver method is called
depending on the solver_backend configuration.
"""
from unittest.mock import patch, MagicMock
import pytest

from flopyarcade.flopyarcade import FloPyEnv


def _make_env(solver_backend='mf2005', **kw):
    return FloPyEnv(
        ENVTYPE='1s-d', _seed=42, MODELNAME=f'test_{solver_backend}',
        ANIMATIONFOLDER=f'test_{solver_backend}',
        NAGENTSTEPS=10, nLay=1, nRow=10, nCol=10,
        initWithSolution=False, solver_backend=solver_backend, **kw
    )


class TestSolverMixinsPresent:
    def test_numba_mixin(self):
        env = _make_env('numba')
        assert hasattr(env, 'run_numba_solver')

    def test_direct_mixin(self):
        env = _make_env('direct')
        assert hasattr(env, 'run_direct_solver')


class TestDispatchRouting:
    def test_numba_routes_to_numba_solver(self):
        env = _make_env('numba')
        with patch.object(env, 'run_numba_solver') as m_nb,              patch.object(env, 'runMODFLOW') as m_mf:
            env._step_run_simulation()
            m_nb.assert_called_once()
            m_mf.assert_not_called()

    def test_direct_routes_to_direct_solver(self):
        env = _make_env('direct')
        with patch.object(env, 'run_direct_solver') as m_ds,              patch.object(env, 'runMODFLOW') as m_mf:
            env._step_run_simulation()
            m_ds.assert_called_once()
            m_mf.assert_not_called()

    def test_mf2005_routes_to_modflow(self):
        env = _make_env('mf2005')
        with patch.object(env, 'runMODFLOW') as m_mf,              patch.object(env, 'runMODPATH') as m_mp,              patch.object(env, 'evaluateParticleTracking') as m_pt:
            env._step_run_simulation()
            m_mf.assert_called_once()
            m_mp.assert_called_once()
            m_pt.assert_called_once()

    def test_surrogate_wins_over_numba(self):
        env = _make_env('numba')
        env.surrogate = 'greens'
        env._surrogate_instance = MagicMock()
        with patch.object(env, '_step_run_surrogate') as m_s,              patch.object(env, 'run_numba_solver') as m_nb:
            env._step_run_simulation()
            m_s.assert_called_once()
            m_nb.assert_not_called()
