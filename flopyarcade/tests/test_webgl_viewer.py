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


# ─── Particle paths (real FloPyEnv layout) ───

class TestParticlePaths:
    """Regression tests for the real FloPyEnv trajectory layout.

    ``FloPyEnv.trajectories`` is a dict of axis -> list of per-particle
    coordinate histories. Every particle must stay its own polyline instead
    of being collapsed into a single point.
    """

    @staticmethod
    def _real_shaped_env(nrow=6, ncol=6):
        env = _SyntheticEnv(nrow, ncol)
        env.reset()
        # axis -> list of per-particle coordinate histories (2 particles)
        env.trajectories = {
            'x': [np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
                  np.array([10.0, 11.0, 12.0])],
            'y': [np.array([5.0, 6.0, 7.0, 8.0, 9.0]),
                  np.array([20.0, 21.0, 22.0])],
            'z': [np.zeros(5), np.zeros(3)],
        }
        return env

    def test_frame_data_has_paths_and_cell_size(self):
        env = _SyntheticEnv(8, 8)
        env.reset()
        env.step(0)
        data = WebGLViewer(env, port=9999)._make_frame_data()
        assert 'paths' in data
        assert 'cellSize' in data
        assert isinstance(data['paths'], list)
        assert data['cellSize'] > 0.0
        assert 'paths' in data and 'cellSize' in data

    def test_per_particle_ndarray_axes_give_one_path_each(self):
        viewer = WebGLViewer(self._real_shaped_env(6, 6), port=9999)
        paths = viewer._current_paths(viewer._current_heads())
        assert len(paths) == 2
        assert [len(p) for p in paths] == [5, 3]
        data = viewer._make_frame_data()
        assert len(data['paths']) == 2
        assert [len(p) for p in data['paths']] == [5, 3]
        # backwards-compatible single path is the longest one
        assert data['trajectory'] == max(data['paths'], key=len)

    def test_contiguous_chunks_chain_into_one_polyline(self):
        # The real 1s-d env stores one particle's history as short chunks
        # whose endpoints coincide; they must merge into a single polyline.
        env = _SyntheticEnv(6, 6)
        env.reset()
        env.trajectories = {
            'x': [np.array([0.0, 1.0]), np.array([1.0, 2.0]), np.array([2.0, 3.0])],
            'y': [np.array([0.0, 1.0]), np.array([1.0, 2.0]), np.array([2.0, 3.0])],
            'z': [np.zeros(2), np.zeros(2), np.zeros(2)],
        }
        viewer = WebGLViewer(env, port=9999)
        paths = viewer._current_paths(viewer._current_heads())
        assert len(paths) == 1
        # 3 chunks x 2 points with 2 join points deduplicated -> 4 points
        assert len(paths[0]) == 4

    def test_plain_point_list_still_yields_one_path(self):
        class _FlatEnv(_SyntheticEnv):
            pass

        env = _FlatEnv(6, 6)
        env.reset()
        env.trajectories = [[0.0, 5.0], [1.0, 6.0], [2.0, 7.0]]
        viewer = WebGLViewer(env, port=9999)
        data = viewer._make_frame_data()
        assert len(data['paths']) == 1
        assert len(data['paths'][0]) == 3


# ─── Head sampling ───

class TestHeadSampling:
    """Bilinear head sampling is a property of interpolation, not of the code.

    Sampling exactly on a node must return that node, and sampling a cell
    centre must return the mean of its four corners. The old implementation
    averaged already-weighted corners by their count, which scaled every
    sample by ~1/4 (a well at head 57.2 reported 14.3).
    """

    @staticmethod
    def _node_xy(nrow, ncol, extent, i, j):
        """Plan coordinates of grid node (i, j) under the viewer's mapping."""
        dx = extent[0] / ncol
        dy = extent[1] / nrow
        return j * dx, (nrow - 1 - i) * dy

    def test_sample_at_node_equals_node_value(self):
        env = _SyntheticEnv(10, 10)
        env.reset()
        viewer = WebGLViewer(env, port=9999)
        heads = viewer._current_heads()
        nrow, ncol = viewer._grid_dims()
        extent = viewer._extent()
        for i, j in ((0, 0), (3, 4), (9, 9), (5, 0)):
            x, y = self._node_xy(nrow, ncol, extent, i, j)
            got = viewer._sample_head(x, y, heads)
            assert got is not None
            assert abs(got - float(heads[i, j])) < 1e-6

    def test_sample_at_cell_centre_is_corner_mean(self):
        env = _SyntheticEnv(10, 10)
        env.reset()
        viewer = WebGLViewer(env, port=9999)
        heads = viewer._current_heads()
        nrow, ncol = viewer._grid_dims()
        extent = viewer._extent()
        dx = extent[0] / ncol
        dy = extent[1] / nrow
        for i, j in ((0, 0), (2, 5), (8, 7)):
            # centre of the cell spanning nodes (i..i+1, j..j+1)
            x0, y0 = self._node_xy(nrow, ncol, extent, i, j)
            x = x0 + dx / 2.0
            y = y0 - dy / 2.0
            expected = float(np.mean([heads[i, j], heads[i, j + 1],
                                      heads[i + 1, j], heads[i + 1, j + 1]]))
            got = viewer._sample_head(x, y, heads)
            assert got is not None
            assert abs(got - expected) < 1e-6

    def test_sample_stays_inside_field_range(self):
        """Regression: samples must never fall below the field minimum."""
        env = _SyntheticEnv(12, 12)
        env.reset()
        env.step(0)
        viewer = WebGLViewer(env, port=9999)
        heads = viewer._current_heads()
        lo = float(np.nanmin(heads))
        hi = float(np.nanmax(heads))
        ex, ey = viewer._extent()
        for fx in (0.0, 0.31, 0.6, 0.97):
            for fy in (0.0, 0.44, 0.5, 0.83):
                got = viewer._sample_head(fx * ex, fy * ey, heads)
                assert got is not None
                assert lo - 1e-6 <= got <= hi + 1e-6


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
