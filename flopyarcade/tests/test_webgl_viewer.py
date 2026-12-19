"""Tests for the 3D WebGL Viewer module."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from flopyarcade.webgl_viewer import WebGLViewer, _SyntheticEnv, _build_colormap


# ─── Colormap ───

class TestColormap:
    def test_length(self):
        cm = _build_colormap(128)
        assert len(cm) == 128

    def test_rgb_range(self):
        cm = _build_colormap(64)
        for r, g, b in cm:
            assert 0.0 <= r <= 1.0
            assert 0.0 <= g <= 1.0
            assert 0.0 <= b <= 1.0

    def test_monotonic_brightness(self):
        """Overall brightness should trend upward (blue→teal→yellow→white)."""
        cm = _build_colormap(128)
        brightness = [r + g + b for r, g, b in cm]
        # First and last should differ significantly
        assert brightness[-1] > brightness[0]

    def test_custom_length(self):
        cm = _build_colormap(10)
        assert len(cm) == 10


# ─── SyntheticEnv ───

class TestSyntheticEnv:
    def test_init_dims(self):
        env = _SyntheticEnv(nrow=20, ncol=30)
        assert env.nrow == 20
        assert env.ncol == 30

    def test_reset_returns_obs(self):
        env = _SyntheticEnv(10, 10)
        obs, _ = env.reset()
        assert obs.shape == (100,)

    def test_step_returns_tuple(self):
        env = _SyntheticEnv(10, 10)
        env.reset()
        result = env.step(0)
        assert len(result) == 5  # obs, reward, done, info, extras

    def test_step_increments(self):
        env = _SyntheticEnv(10, 10)
        env.reset()
        s0 = env._step
        env.step(0)
        assert env._step == s0 + 1

    def test_head_shape(self):
        env = _SyntheticEnv(15, 12)
        env.reset()
        env.step(0)
        assert env.head.shape == (15, 12)

    def test_action_space_sample(self):
        env = _SyntheticEnv(5, 5)
        a = env.action_space.sample()
        assert a is not None

    def test_trajectory_populated(self):
        env = _SyntheticEnv(10, 10)
        env.reset()
        for _ in range(10):
            env.step(0)
        assert len(env.trajectory) > 0

    def test_wells_present(self):
        env = _SyntheticEnv(10, 10)
        env.reset()
        env.step(0)
        assert len(env.wells) == 1
        assert env.wells[0]['q'] > 0


# ─── WebGLViewer data methods ───

class TestViewerData:
    @pytest.fixture
    def viewer(self):
        env = _SyntheticEnv(10, 10)
        env.reset()
        env.step(0)
        return WebGLViewer(env, port=9999)

    def test_grid_dims(self, viewer):
        nrow, ncol = viewer._grid_dims()
        assert nrow == 10
        assert ncol == 10

    def test_extent(self, viewer):
        ex, ey = viewer._extent()
        assert ex > 0
        assert ey > 0

    def test_z_bounds(self, viewer):
        ztop, zbot = viewer._z_bounds()
        assert ztop > zbot

    def test_heads_shape(self, viewer):
        h = viewer._current_heads()
        assert h.shape == (10, 10)

    def test_frame_data_keys(self, viewer):
        data = viewer._make_frame_data()
        expected = {'nrow', 'ncol', 'extentX', 'extentY', 'zTop', 'zBot',
                    'zExaggeration', 'heads', 'headMin', 'headMax', 'trajectory',
                    'wells', 'step', 'totalSteps'}
        assert expected.issubset(data.keys())

    def test_frame_data_types(self, viewer):
        data = viewer._make_frame_data()
        assert isinstance(data['nrow'], int)
        assert isinstance(data['heads'], list)
        assert isinstance(data['headMin'], float)
        assert isinstance(data['headMax'], float)

    def test_head_min_max_consistent(self, viewer):
        data = viewer._make_frame_data()
        flat = [v for row in data['heads'] for v in row]
        assert abs(data['headMin'] - min(flat)) < 1e-3  # 4dp rounding in JSON
        assert abs(data['headMax'] - max(flat)) < 1e-3  # 4dp rounding in JSON

    def test_colormap_not_in_frame(self, viewer):
        """Colormap is served via /api/colormap, not in per-frame data (perf)."""
        data = viewer._make_frame_data()
        assert 'colormap' not in data

    def test_colormap_standalone(self, viewer):
        """Colormap is accessible on the viewer object."""
        assert len(viewer.colormap) == 128


# ─── State & stepping ───

class TestViewerState:
    @pytest.fixture
    def viewer(self):
        env = _SyntheticEnv(8, 8)
        env.reset()
        return WebGLViewer(env, port=9999, nsteps=100)

    def test_initial_state(self, viewer):
        assert viewer._state['step'] == 0
        assert viewer._state['playing'] is False
        assert viewer._state['speed'] == 1.0

    def test_step_env_increments(self, viewer):
        viewer.step_env()
        assert viewer._state['step'] == 1

    def test_step_env_wraps(self, viewer):
        viewer._state['step'] = 99
        viewer.step_env()
        assert viewer._state['step'] == 0  # wraps at nsteps=100

    def test_play_pause(self, viewer):
        viewer._state['playing'] = True
        assert viewer._state['playing'] is True
        viewer._state['playing'] = False
        assert viewer._state['playing'] is False

    def test_speed_setting(self, viewer):
        viewer._state['speed'] = 2.5
        assert viewer._state['speed'] == 2.5


# ─── CLI / module structure ───

class TestModuleStructure:
    def test_html_exists(self):
        html_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), '..', 'webgl_viewer.html')
        assert os.path.isfile(html_path)

    def test_html_has_threejs(self):
        html_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), '..', 'webgl_viewer.html')
        with open(html_path) as f:
            content = f.read()
        assert 'three' in content.lower()
        assert 'OrbitControls' in content

    def test_html_has_api_endpoints(self):
        html_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), '..', 'webgl_viewer.html')
        with open(html_path) as f:
            content = f.read()
        assert '/api/data' in content
        assert '/api/play' in content
        assert '/api/pause' in content

    def test_main_function_exists(self):
        from flopyarcade.webgl_viewer import main
        assert callable(main)

    def test_viewer_has_start_stop(self, viewer=None):
        env = _SyntheticEnv(5, 5)
        v = WebGLViewer(env, port=9999)
        assert hasattr(v, 'start')
        assert hasattr(v, 'stop')
