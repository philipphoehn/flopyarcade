"""Tests for --solver-backend CLI flag in play.py and pass-through in arcade.py."""
import sys
import unittest
from unittest.mock import patch, MagicMock


class TestSolverBackendCliFlag(unittest.TestCase):
    """Verify --solver-backend is parsed and passed through correctly."""

    def test_play_py_has_solver_backend_flag(self):
        """play.py argparse must define --solver-backend."""
        import importlib, types
        # Parse the argparse setup without executing the game loop
        with patch('sys.argv', ['play.py', '--envtype', '1s-d', '--solver-backend', 'numba']):
            import flopyarcade.play as play_mod
            # Re-trigger arg parsing by calling the function that sets up parser
            # Instead, just check the source contains the flag
        import inspect
        src = inspect.getsource(sys.modules['flopyarcade.play'])
        self.assertIn('--solver-backend', src)
        self.assertIn("'numba'", src)
        self.assertIn("'direct'", src)

    def test_play_py_passes_solver_backend_to_arcade(self):
        """play.py must pass solverBackend= to FloPyArcade constructor."""
        import inspect
        import flopyarcade.play as play_mod
        src = inspect.getsource(play_mod)
        self.assertIn('solverBackend=args.solver_backend', src)

    def test_arcade_accepts_solver_backend(self):
        """FloPyArcade.__init__ must accept solverBackend param."""
        from flopyarcade import FloPyArcade
        import inspect
        sig = inspect.signature(FloPyArcade.__init__)
        self.assertIn('solverBackend', sig.parameters)

    def test_arcade_stores_solver_backend(self):
        """FloPyArcade must store solverBackend as instance attr."""
        from flopyarcade import FloPyArcade
        game = FloPyArcade(ENVTYPE='1s-d', solverBackend='numba', nRow=5, nCol=5)
        self.assertEqual(game.SOLVERBACKEND, 'numba')

    def test_arcade_default_solver_backend_none(self):
        """Default solverBackend should be None (use MODFLOW)."""
        from flopyarcade import FloPyArcade
        game = FloPyArcade(ENVTYPE='1s-d', nRow=5, nCol=5)
        self.assertIsNone(game.SOLVERBACKEND)

    def test_env_receives_solver_backend(self):
        """FloPyEnv created by arcade must have solver_backend set."""
        from flopyarcade import FloPyArcade
        game = FloPyArcade(ENVTYPE='1s-d', solverBackend='direct', nRow=5, nCol=5)
        game._setup_env(env=None, ENVTYPE='1s-d', seed=42)
        self.assertEqual(game.env.env_config.get('solver_backend', 'mf2005'), 'direct')

    def test_env_receives_numba_solver_backend(self):
        """FloPyEnv with numba backend."""
        from flopyarcade import FloPyArcade
        game = FloPyArcade(ENVTYPE='1s-d', solverBackend='numba', nRow=5, nCol=5)
        game._setup_env(env=None, ENVTYPE='1s-d', seed=42)
        self.assertEqual(game.env.env_config.get('solver_backend', 'mf2005'), 'numba')

    def test_env_default_is_mf2005(self):
        """Without solverBackend, env should default to mf2005."""
        from flopyarcade import FloPyArcade
        game = FloPyArcade(ENVTYPE='1s-d', nRow=5, nCol=5)
        game._setup_env(env=None, ENVTYPE='1s-d', seed=42)
        self.assertEqual(game.env.env_config.get('solver_backend', 'mf2005'), 'mf2005')


if __name__ == '__main__':
    unittest.main()
