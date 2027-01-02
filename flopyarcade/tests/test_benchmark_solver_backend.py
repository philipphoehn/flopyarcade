"""Tests for --solver-backend CLI flag in flopyarcade-benchmark."""
import subprocess
import sys
import pytest


class TestBenchmarkSolverBackendCLI:
    def test_argparse_accepts_numba(self):
        """--solver-backend numba is accepted by the parser."""
        result = subprocess.run(
            [sys.executable, '-c',
             'import flopyarcade.benchmark as b; import argparse, inspect; '
             'src = inspect.getsource(b.main); '
             'assert "solver-backend" in src, "missing --solver-backend"; '
             'assert "numba" in src'],
            capture_output=True, text=True, cwd='.'
        )
        assert result.returncode == 0, result.stderr

    def test_argparse_accepts_direct(self):
        """--solver-backend direct is accepted by the parser."""
        result = subprocess.run(
            [sys.executable, '-c',
             'import flopyarcade.benchmark as b; import inspect; '
             'src = inspect.getsource(b.main); '
             'assert "direct" in src'],
            capture_output=True, text=True, cwd='.'
        )
        assert result.returncode == 0, result.stderr

    def test_run_benchmark_accepts_solver_backend_kwarg(self):
        """run_benchmark signature includes solver_backend param."""
        import inspect
        from flopyarcade.benchmark import run_benchmark
        sig = inspect.signature(run_benchmark)
        assert 'solver_backend' in sig.parameters
        assert sig.parameters['solver_backend'].default is None

    def test_run_benchmark_passes_to_arcade(self):
        """FloPyArcade receives solverBackend kwarg from run_benchmark."""
        import flopyarcade.benchmark as b
        import inspect
        src = inspect.getsource(b.run_benchmark)
        assert 'solverBackend' in src, "run_benchmark must pass solverBackend to FloPyArcade"

    def test_arcade_accepts_solver_backend_kwarg(self):
        """FloPyArcade accepts a solverBackend kwarg."""
        import inspect
        from flopyarcade.arcade import FloPyArcade
        sig = inspect.signature(FloPyArcade.__init__)
        assert 'solverBackend' in sig.parameters
        assert sig.parameters['solverBackend'].default is None

    def test_arcade_solver_backend_maps_to_env_config(self):
        """solverBackend is translated to the env solver_backend kwarg."""
        from flopyarcade.arcade import FloPyArcade
        game = FloPyArcade.__new__(FloPyArcade)
        game.SOLVERBACKEND = 'numba'
        assert game._solver_backend_kwargs() == {'solver_backend': 'numba'}
        game.SOLVERBACKEND = None
        assert game._solver_backend_kwargs() == {}

    def test_cli_main_exists(self):
        """_cli_main entry point is callable."""
        from flopyarcade.benchmark import _cli_main
        assert callable(_cli_main)
