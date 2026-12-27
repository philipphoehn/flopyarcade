"""Tests for the 3D WebGL Viewer module."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from flopyarcade.webgl_viewer import (WebGLViewer, _SyntheticEnv,
                                      _build_colormap, _normalize_solver,
                                      SOLVER_ENV_KWARG, SOLVER_MODES)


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


# ─── Contour overlay geometry (Tasks A/B) ───

class TestContourGeometry:
    """Regression tests for the contour overlay the 3D viewer drapes.

    A head field does not produce one curve per level but several
    *discontiguous* runs. The 2D render (render.py::renderContourLines)
    draws them as separate curves, so the 3D payload must keep them apart:
    one ``(xa, ya, xb, yb)`` quadruple per genuine adjacent vertex pair, in
    the surface's own planar frame, so no straight chord can bridge two runs
    and no contour is mirrored about the domain midline.
    """

    @staticmethod
    def _viewer_with(head=None, nrow=10, ncol=10):
        env = _SyntheticEnv(nrow, ncol)
        env.reset()
        if head is not None:
            env.head = head
        return WebGLViewer(env, port=9999)

    def test_payload_holds_endpoint_quadruples(self):
        viewer = self._viewer_with()
        heads = viewer._current_heads()
        levels = viewer._contour_levels(heads)
        segs = viewer._contour_segments(heads, levels)
        assert len(segs) == len(levels)
        for flat in segs:
            assert len(flat) % 4 == 0

    def test_segment_count_matches_marching_squares(self):
        """One quadruple per marching-squares segment: nothing concatenated."""
        from flopyarcade.webgl_viewer import _marching_squares
        viewer = self._viewer_with()
        heads = viewer._current_heads()
        levels = viewer._contour_levels(heads)
        segs = viewer._contour_segments(heads, levels)
        for lvl, flat in zip(levels, segs):
            ms = _marching_squares(heads, float(lvl))
            n_ms = 0 if ms is None else int(len(ms))
            assert len(flat) == n_ms * 4

    def test_no_segment_exceeds_one_cell_diagonal(self):
        """No straight chord: every emitted segment stays inside one cell.

        A chord bridging two discontiguous runs would span several cells;
        a real marching-squares segment never leaves its own cell, so its
        length is bounded by the cell diagonal (+ rounding slack).
        """
        viewer = self._viewer_with()
        heads = viewer._current_heads()
        levels = viewer._contour_levels(heads)
        ex, ey = viewer._extent()
        diag = float(np.hypot(ex / heads.shape[1], ey / heads.shape[0]))
        for flat in viewer._contour_segments(heads, levels):
            arr = np.asarray(flat, dtype=float).reshape(-1, 4)
            if len(arr) == 0:
                continue
            length = np.hypot(arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1])
            assert length.max() <= diag + 0.01

    def test_contour_rows_follow_surface_mapping(self):
        """Task A: grid row r must map to planar y = minY + r*dy.

        A strip of high heads at row 0 produces one contour between rows 0
        and 1. Under the surface's mapping (the frontend's ``worldZOf``
        applies the single row flip) those crossings sit at y ≈ 0.5*dy,
        next to minY. Pre-flipping the rows as the 2D contour axes do would
        park the same crossings at y ≈ (nrow-1.5)*dy, mirroring every
        contour to the far side of the domain.
        """
        nrow = ncol = 6
        head = np.zeros((nrow, ncol))
        head[0, :] = 10.0
        viewer = self._viewer_with(head=head, nrow=nrow, ncol=ncol)
        heads = viewer._current_heads()
        segs = viewer._contour_segments(heads, [5.0])[0]
        arr = np.asarray(segs, dtype=float).reshape(-1, 4)
        assert len(arr) > 0
        dy = viewer._extent()[1] / nrow
        ys = np.concatenate([arr[:, 1], arr[:, 3]])
        assert ys.min() >= -1e-6
        assert ys.max() <= dy + 1e-6


# ─── Head colour bounds (Task D) ───

class TestHeadBounds:
    """render.py pins vmin/vmax on exactly one path: render_envtype_0s_c ->
    _plot_head_array (vmin=chd_east, vmax=chd_west). Every other envtype,
    '1s-d' included, renders through render_envtype_other ->
    _plot_environment, whose pcolormesh passes no bounds at all, i.e.
    matplotlib auto-ranges from the current field. The 3D viewer must match
    that: auto-range by default, --vmin/--vmax only as explicit overrides.
    """

    def test_default_autoranges_from_current_field(self):
        env = _SyntheticEnv(8, 8)
        env.reset()
        viewer = WebGLViewer(env, port=9999)
        data = viewer._make_frame_data()
        flat = [v for row in data['heads'] for v in row]
        assert abs(data['headMin'] - min(flat)) < 1e-3
        assert abs(data['headMax'] - max(flat)) < 1e-3
        assert data['headBoundsSource'] == 'auto(data)'

    def test_explicit_vmin_vmax_are_overrides(self):
        env = _SyntheticEnv(8, 8)
        env.reset()
        viewer = WebGLViewer(env, port=9999, vmin=10.0, vmax=20.0)
        data = viewer._make_frame_data()
        assert data['headMin'] == 10.0
        assert data['headMax'] == 20.0
        assert data['headBoundsSource'].startswith('override')

    def test_env_boundary_heads_do_not_pin_bounds_by_default(self):
        """Regression: 1s-d carries headSpecEast=56/headSpecWest=60 and the
        viewer used to force that pair without --vmin/--vmax, even though
        the 2D render auto-ranges for that envtype."""
        env = _SyntheticEnv(8, 8)
        env.reset()
        env.headSpecEast = 56.0
        env.headSpecWest = 60.0
        viewer = WebGLViewer(env, port=9999)
        data = viewer._make_frame_data()
        flat = [v for row in data['heads'] for v in row]
        assert abs(data['headMin'] - min(flat)) < 1e-3
        assert abs(data['headMax'] - max(flat)) < 1e-3
        assert data['headBoundsSource'] == 'auto(data)'


# ─── Surface drape frame (well casing + protection zone) ───

class TestSurfaceDrapeFrame:
    """On-surface geometry must sample the frame the surface mesh uses.

    The head surface, its contour overlay and ``worldZOf()`` all place grid
    row ``i`` at planar ``y = minY + i * dy``. The trajectory sampler mirrors
    that row, so a marker anchored with it lands on the head of the OPPOSITE
    side of the domain -- which is exactly why the casing floated above or
    sank into the rendered surface. A field whose rows are unique separates
    the two conventions without depending on any solver output.
    """

    @staticmethod
    def _row_indexed_env(nrow=8, ncol=8):
        """Env whose head equals its own row index, so rows are distinguishable."""
        env = _SyntheticEnv(nrow, ncol)
        env.reset()
        env.head = np.repeat(np.arange(nrow, dtype=float)[:, None], ncol,
                             axis=1)
        return env

    def _dy(self, viewer):
        nrow, _ = viewer._grid_dims()
        _, ey = viewer._extent()
        return ey / nrow

    def test_surface_sampler_uses_mesh_row_convention(self):
        env = self._row_indexed_env(6, 6)
        viewer = WebGLViewer(env, port=9999)
        heads = viewer._current_heads()
        nrow, ncol = viewer._grid_dims()
        dx = viewer._extent()[0] / ncol
        dy = self._dy(viewer)
        for i in (0, 1, 3, nrow - 2):
            for j in (0, 2, ncol - 1):
                got = viewer._surface_head(j * dx, i * dy, heads)
                assert got is not None
                assert abs(got - float(heads[i, j])) < 1e-9

    def test_trajectory_sampler_still_mirrors_rows(self):
        """Guards the untouched default: the mirrored convention must not move."""
        env = self._row_indexed_env(6, 6)
        viewer = WebGLViewer(env, port=9999)
        heads = viewer._current_heads()
        nrow, ncol = viewer._grid_dims()
        dx = viewer._extent()[0] / ncol
        dy = self._dy(viewer)
        for i in (0, 2, nrow - 1):
            got = viewer._sample_head(0 * dx, i * dy, heads)
            assert got is not None
            assert abs(got - float(heads[nrow - 1 - i, 0])) < 1e-9

    def test_conventions_disagree_away_from_midline(self):
        """Regression: the two samplers must differ off the Y midline."""
        env = self._row_indexed_env(6, 6)
        viewer = WebGLViewer(env, port=9999)
        heads = viewer._current_heads()
        dy = self._dy(viewer)
        surf = viewer._surface_head(0.0, 4.0 * dy, heads)
        mirr = viewer._sample_head(0.0, 4.0 * dy, heads)
        assert abs(surf - mirr) > 1.0

    def test_surface_y_applies_mesh_vertical_transform(self):
        env = self._row_indexed_env(6, 6)
        viewer = WebGLViewer(env, port=9999, zexag=10.0)
        _, zbot = viewer._z_bounds()
        for h in (0.0, 1.0, 5.0, 12.0):
            assert abs(viewer._surface_y(h) - (zbot + (h - zbot) * 10.0)) < 1e-9

    def test_well_record_and_zone_carry_surface_heights(self):
        env = self._row_indexed_env(8, 8)
        viewer = WebGLViewer(env, port=9999, zexag=10.0)
        _, zbot = viewer._z_bounds()
        data = viewer._make_frame_data()

        well = data['wells'][0]
        expected_h = viewer._surface_head(well['x'], well['y'])
        assert abs(well['h'] - expected_h) < 1e-9
        expected_y = zbot + (expected_h - zbot) * 10.0
        assert abs(well['surfaceY'] - expected_y) < 1e-9

        circles = data['protectionZone']['circles']
        assert circles, 'synthetic env exposes one well, so one zone is expected'
        for c in circles:
            assert 'surfaceY' in c
            assert abs(c['surfaceY'] -
                       (zbot + (expected_h - zbot) * 10.0)) < 1e-9


class TestSharedSurfaceLift:
    """Well casing, protection-zone disc and particle share ONE on-surface lift.

    Each overlay used to carry its own offset -- a contour-only lift, a
    smaller zone-only lift, and none for the casing contact -- which showed up
    as a visible vertical offset between the head surface and the well/zone.
    These tests pin the single owner so the offsets cannot drift apart again.
    """

    @staticmethod
    def _env(nrow=8, ncol=8):
        env = _SyntheticEnv(nrow, ncol)
        env.reset()
        return env

    def test_payload_publishes_one_shared_lift(self):
        viewer = WebGLViewer(self._env(), port=9999, zexag=10.0)
        data = viewer._make_frame_data()
        lift = viewer._surface_lift()
        assert lift == pytest.approx(data['surfaceLift'])
        # Clamped to a fraction of one cell: it can never lift an overlay off
        # the mesh it rests on.
        assert 0.0 < lift <= data['cellSize'] * 0.25 + 1e-9

    def test_well_and_zone_carry_identical_lift_and_contact(self):
        viewer = WebGLViewer(self._env(), port=9999, zexag=10.0)
        data = viewer._make_frame_data()
        lift = data['surfaceLift']

        well = data['wells'][0]
        assert well['lift'] == pytest.approx(lift)
        assert well['contactY'] == pytest.approx(well['surfaceY'] + lift)

        circles = data['protectionZone']['circles']
        assert circles
        for c in circles:
            # The disc hovers at exactly the well's own on-surface height.
            assert c['lift'] == pytest.approx(lift)
            assert c['contactY'] == pytest.approx(c['surfaceY'] + lift)
            assert c['contactY'] == pytest.approx(well['contactY'])

    def test_particle_drapes_under_the_same_lift(self):
        viewer = WebGLViewer(self._env(), port=9999, zexag=10.0)
        data = viewer._make_frame_data()
        # No particle yet, so nothing is reported rather than a bogus height.
        assert data['particleDrape'] is None

        well = data['wells'][0]
        viewer.env.trajectories = [[well['x'], well['y']]]
        data = viewer._make_frame_data()
        drape = data['particleDrape']
        assert drape is not None
        assert drape['lift'] == pytest.approx(data['surfaceLift'])
        assert drape['contactY'] == pytest.approx(drape['surfaceY'] +
                                                  drape['lift'])
        # Same draped base and same lift as the overlays -> identical hover.
        assert drape['surfaceY'] == pytest.approx(well['surfaceY'])
        assert drape['contactY'] == pytest.approx(well['contactY'])

    def test_lift_grows_with_exaggeration_only_via_cell_size(self):
        """Lift stays a cell-relative fraction, independent of head height."""
        a = WebGLViewer(self._env(8, 8), port=9999, zexag=1.0)
        b = WebGLViewer(self._env(8, 8), port=9999, zexag=10.0)
        assert a._surface_lift() == pytest.approx(b._surface_lift())


# ─── Solver toggle ───

class TestSolverToggle:
    """The viewer must report which solver is live and rebuild on a switch."""

    def test_normalize_solver_aliases(self):
        assert _normalize_solver(None) == 'modflow'
        assert _normalize_solver('modflow') == 'modflow'
        assert _normalize_solver('mf2005') == 'modflow'
        assert _normalize_solver('GREENS') == 'surrogate'
        assert _normalize_solver('surrogate') == 'surrogate'
        # Unknown labels degrade to the default instead of failing a request.
        assert _normalize_solver('not-a-solver') == 'modflow'

    def test_env_kwarg_mapping_covers_every_mode(self):
        assert SOLVER_ENV_KWARG == {'modflow': 'none', 'surrogate': 'greens'}
        assert tuple(SOLVER_MODES) == ('modflow', 'surrogate')

    def test_payload_reports_active_solver(self):
        env = _SyntheticEnv(8, 8)
        env.reset()
        viewer = WebGLViewer(env, port=9999)
        data = viewer._make_frame_data()
        assert data['solver'] == 'modflow'
        assert data['solverModes'] == ['modflow', 'surrogate']
        # No factory means the toggle must announce itself as unavailable.
        assert data['solverSwitchable'] is False

    def test_switch_without_factory_is_refused_without_side_effects(self):
        env = _SyntheticEnv(8, 8)
        env.reset()
        viewer = WebGLViewer(env, port=9999)
        res = viewer.set_solver('surrogate')
        assert res['ok'] is False
        assert res['changed'] is False
        assert viewer.solver_mode == 'modflow'
        assert viewer.env is env

    def test_factory_rebuilds_env_and_resets_step_state(self):
        calls = []

        def factory(**kwargs):
            calls.append(kwargs)
            fresh = _SyntheticEnv(8, 8)
            fresh.reset()
            return fresh

        env = _SyntheticEnv(8, 8)
        env.reset()
        viewer = WebGLViewer(env, port=9999, env_factory=factory)
        viewer._state['step'] = 7
        viewer._state['cumReward'] = 3.5

        res = viewer.set_solver('greens')
        assert res['ok'] is True and res['changed'] is True
        assert viewer.solver_mode == 'surrogate'
        assert calls and calls[0]['surrogate'] == 'greens'
        assert viewer.env is not env
        # Recreating the env restarts the animation clock.
        assert viewer._state['step'] == 0
        assert viewer._state['cumReward'] == 0.0

        # An idempotent request must not rebuild a second environment.
        again = viewer.set_solver('surrogate')
        assert again['changed'] is False
        assert len(calls) == 1

    def test_failed_build_keeps_active_solver(self):
        def boom(**kwargs):
            raise RuntimeError('greens table missing')

        env = _SyntheticEnv(8, 8)
        env.reset()
        viewer = WebGLViewer(env, port=9999, env_factory=boom)
        res = viewer.set_solver('surrogate')
        assert res['ok'] is False
        assert res['changed'] is False
        assert viewer.solver_mode == 'modflow'
        assert viewer.env is env


# ─── Contour palette parity with the 2D render (Task 1) ───

class TestContourPalette:
    """The 3D contour colours must equal what the 2D head plot draws.

    render.py::renderContourLines never passes ``cmap``, ``colors`` or
    ``edgecolors`` to ``ax.contour``, so matplotlib resolves the line colours
    itself: for a cmap-less line contour it uses the default image colormap
    (``rcParams['image.cmap']``) sampled once per level -- not the 10-colour
    ``axes.prop_cycle`` the viewer used to reuse.
    """

    @staticmethod
    def _style():
        from flopyarcade.webgl_viewer import _contour_style
        return _contour_style()

    def test_one_colour_per_level(self):
        style = self._style()
        assert style['n'] == 30
        assert len(style['colors']) == style['n']
        assert style['alpha'] == 0.5

    def test_colors_match_image_colormap_ramp(self):
        import matplotlib
        from matplotlib import colormaps
        style = self._style()
        cmap = colormaps[matplotlib.rcParams['image.cmap']]
        ref = np.asarray(cmap(np.linspace(0.0, 1.0, style['n'])))[:, :3]
        got = np.array([matplotlib.colors.to_rgb(c) for c in style['colors']])
        # 8-bit hex quantisation is the only permitted difference.
        assert np.abs(ref - got).max() <= 0.5 / 255 + 1e-9

    def test_colors_are_not_the_property_cycle(self):
        import matplotlib
        style = self._style()
        cycle = matplotlib.rcParams['axes.prop_cycle'].by_key().get('color') or []
        assert len(cycle) >= 2
        tiled = np.array([matplotlib.colors.to_rgb(cycle[i % len(cycle)])
                          for i in range(style['n'])])
        got = np.array([matplotlib.colors.to_rgb(c) for c in style['colors']])
        assert np.abs(tiled - got).max() > 0.1

    def test_payload_reports_colormap_provenance(self):
        import matplotlib
        env = _SyntheticEnv(10, 10)
        env.reset()
        viewer = WebGLViewer(env, port=9999)
        ct = viewer._contour_geometry(viewer._current_heads())
        assert ct['cmap'] == matplotlib.rcParams['image.cmap']
        assert len(ct['colors']) == len(ct['levels'])


# ─── Head payload serialisation (Task 4 correctness guard) ───

class TestHeadsPayload:
    def test_matches_elementwise_rounding(self):
        from flopyarcade.webgl_viewer import _heads_payload
        rng = np.random.default_rng(0)
        heads = rng.normal(5.0, 2.0, (6, 5))
        heads[1, 2] = np.nan
        heads[3, 0] = 12.3456789
        old = [[(None if np.isnan(v) else round(float(v), 4)) for v in row]
               for row in heads]
        assert _heads_payload(heads) == old


# ─── Viewer layout contracts (Tasks 2 and 3) ───

class TestViewerHTMLLayout:
    @staticmethod
    def _html():
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '..', 'webgl_viewer.html')
        with open(path) as f:
            return f.read()

    def test_solver_buttons_live_inside_controls_panel(self):
        content = self._html()
        start = content.index('<div id="controls">')
        block = content[start:content.index('</div>', start)]
        for ctl in ('btn-play', 'btn-pause', 'btn-step', 'speed-slider',
                    'btn-solver-surrogate', 'btn-solver-modflow'):
            assert ctl in block

    def test_solver_description_text_is_gone(self):
        content = self._html()
        assert 'solver-panel' not in content
        assert 'solver-note' not in content

    def test_colourbar_label_present(self):
        content = self._html()
        assert '<div id="legend-title">hydraulic head [m]</div>' in content


# ─── Payload transport encoding (Task 4) ───

class TestPayloadTransport:
    def test_api_data_is_gzipped_for_gzip_clients(self):
        import gzip as _gzip
        import http.client
        import json
        from flopyarcade.webgl_viewer import _GZIP_MIN_BYTES
        import threading
        from http.server import ThreadingHTTPServer

        env = _SyntheticEnv(64, 64)
        env.reset()
        viewer = WebGLViewer(env, port=0, nsteps=20)
        srv = ThreadingHTTPServer(('127.0.0.1', 0), viewer._make_handler())
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.server_address[1]

        def get(accept):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
            conn.request('GET', '/api/data',
                         headers={'Accept-Encoding': accept})
            resp = conn.getresponse()
            body = resp.read()
            out = (resp.getheader('Content-Encoding'),
                   resp.getheader('Content-Length'), body)
            conn.close()
            return out

        try:
            enc, clen, body = get('gzip, deflate')
            assert enc == 'gzip'
            assert int(clen) == len(body)
            assert len(body) > _GZIP_MIN_BYTES
            assert json.loads(_gzip.decompress(body).decode())['heads']

            enc2, clen2, plain = get('identity')
            assert enc2 is None
            assert int(clen2) == len(plain)
            assert len(body) < len(plain)
        finally:
            srv.shutdown()
            srv.server_close()


# ─── Per-vertex zone drape (Task 1) ───

class TestZoneDrapePerVertex:
    """The protection-zone disc must follow the local surface, not float.

    The reported defect floated the disc and the casing above the mesh at the
    well. These tests run the REAL sampler functions extracted from the served
    HTML and re-derive every draped height here from the corner heads the page
    reports, using barycentric weights derived independently from the triangle
    corner coordinates. Nothing is copied from the implementation, so a
    non-normalised weight on the page fails instead of passing silently.

    The harness field must vary across the whole disc: the disc radius is only
    ~2.8, so a cell size of 10 with a symmetric cone put all 715 vertices in
    one cell whose four corners are equal, which made a correct and a broken
    sampler indistinguishable.
    """

    JS_FUNCS = ('headY', '_gridHead', 'surfaceHeadAt', 'drapeYAt')

    # Harness geometry. CX/CY are deliberately off-lattice so no symmetry can
    # cancel the gradient across the disc.
    NR = NCOL = 25
    D = 1.0
    CX = CY = 16.3
    CONE_R = 8.0
    SLOPE = 1.0
    H0 = 50.0
    WELL_X = 12.4
    WELL_Y = 13.7
    RADIUS = 2.83
    ZONE_RINGS = 10
    ZONE_SEGS = 64
    ZBOT = 0.0
    ZEXAG = 10.0
    LIFT = 0.06

    @staticmethod
    def _html():
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '..', 'webgl_viewer.html')
        with open(path) as f:
            return f.read()

    @staticmethod
    def _extract(content, name):
        """One top-level ``function NAME(...) { ... }`` block, brace matched."""
        head = 'function %s(' % name
        start = content.index(head)
        depth = 0
        for k in range(content.index('{', start), len(content)):
            if content[k] == '{':
                depth += 1
            elif content[k] == '}':
                depth -= 1
                if depth == 0:
                    return content[start:k + 1]
        raise AssertionError('unterminated function %s' % name)

    HARNESS = """
const isNum = (v) => typeof v === 'number' && isFinite(v);
let sHeads = null, sMinX = 0, sMinY = 0, sDX = 1, sDY = 1,
    sNROW = 0, sNCol = 0;
__JS__
const NR = __NR__, NC = __NC__, D = __D__;
const CX = __CX__, CY = __CY__, CONE_R = __CONE_R__,
      SLOPE = __SLOPE__, H0 = __H0__, FLAT = __FLAT__;
const FIELD = (x, y) => FLAT ? H0
    : H0 - Math.max(0, CONE_R - Math.hypot(x - CX, y - CY)) * SLOPE;
sNROW = NR; sNCol = NC; sMinX = 0; sMinY = 0; sDX = D; sDY = D;
sHeads = [];
for (let i = 0; i < NR; i++) {
  const row = [];
  for (let j = 0; j < NC; j++) row.push(FIELD(j * D, i * D));
  sHeads.push(row);
}
const zBot = __ZBOT__, zExag = __ZEXAG__, lift = __LIFT__;
const R = __R__, ZR = __ZR__, ZS = __ZS__;
const gh = (i, j) => (i < 0 || j < 0 || i >= NR || j >= NC) ? NaN : sHeads[i][j];
const verts = [];
const ys = [];
for (let r = 0; r <= ZR; r++) {
  const rad = R * r / ZR;
  for (let s = 0; s <= ZS; s++) {
    const a = 2 * Math.PI * s / ZS;
    const px = __WX__ + rad * Math.cos(a), py = __WY__ + rad * Math.sin(a);
    const fc = (px - sMinX) / sDX, fr = (py - sMinY) / sDY;
    const i = Math.min(Math.max(Math.floor(fr), 0), NR - 2);
    const j = Math.min(Math.max(Math.floor(fc), 0), NC - 2);
    const u = Math.min(Math.max(fc - j, 0), 1);
    const v = Math.min(Math.max(fr - i, 0), 1);
    const A = gh(i, j), B = gh(i + 1, j), C = gh(i, j + 1), Dd = gh(i + 1, j + 1);
    const y = drapeYAt(px, py, zBot, zExag, H0) + lift;
    ys.push(y);
    verts.push([px, py, y, i, j, u, v, A, B, C, Dd]);
  }
}
console.log(JSON.stringify({ n: ys.length, verts: verts,\n  uniq: new Set(ys.map((v) => v.toFixed(9))).size }));
"""

    @classmethod
    def _harness(cls, flat=False):
        script = cls.HARNESS
        for key, val in (('__NR__', cls.NR), ('__NC__', cls.NCOL),
                         ('__D__', cls.D), ('__CX__', cls.CX),
                         ('__CY__', cls.CY), ('__CONE_R__', cls.CONE_R),
                         ('__SLOPE__', cls.SLOPE), ('__H0__', cls.H0),
                         ('__WX__', cls.WELL_X), ('__WY__', cls.WELL_Y),
                         ('__R__', cls.RADIUS), ('__ZR__', cls.ZONE_RINGS),
                         ('__ZS__', cls.ZONE_SEGS), ('__ZBOT__', cls.ZBOT),
                         ('__ZEXAG__', cls.ZEXAG), ('__LIFT__', cls.LIFT)):
            script = script.replace(key, repr(val))
        # Bare numeric literal: repr() would quote it and a non-empty string
        # is truthy in JS, silently collapsing the cone field to a constant.
        script = script.replace('__FLAT__', '1.0' if flat else '0.0')
        js = '\n'.join(cls._extract(cls._html(), n) for n in cls.JS_FUNCS)
        return script.replace('__JS__', js)

    @classmethod
    def _run_node(cls, flat=False):
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if node is None:
            pytest.skip('node is not installed')
        proc = subprocess.run([node, '-e', cls._harness(flat)],
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout.strip().splitlines()[-1])

    @classmethod
    def _ref_y(cls, v):
        """Draped height re-derived from the page's own corner heads.

        Triangle corners in (u, v): A=(0,0), B=(0,1), C=(1,0), D=(1,1).
        Solving wC + wD = u and wB + wD = v with the three weights summing to
        1 gives wD = u + v - 1, wB = 1 - u, wC = 1 - v for the far triangle.
        Derived from the corner coordinates, NOT copied from the page.
        """
        _, _, _, _, _, u, w, a, b, c, d = v
        if u + w <= 1.0:
            h = (1 - u - w) * a + u * c + w * b
        else:
            h = (u + w - 1.0) * d + (1 - u) * b + (1 - w) * c
        return cls.ZBOT + (h - cls.ZBOT) * cls.ZEXAG + cls.LIFT

    def test_zone_disc_vertices_are_not_flat(self):
        out = self._run_node()
        assert out['n'] == (self.ZONE_RINGS + 1) * (self.ZONE_SEGS + 1) == 715
        heights = [self._ref_y(v) for v in out['verts']]
        assert max(heights) - min(heights) > 5.0, (min(heights), max(heights))
        assert out['uniq'] > 100, out['uniq']

    def test_draped_vertices_match_triangle_exact_surface(self):
        """Every one of the 715 disc vertices, not just a few probes."""
        out = self._run_node()
        bad = [(v, v[2], self._ref_y(v)) for v in out['verts']
               if abs(v[2] - self._ref_y(v)) > 1e-9]
        assert not bad, bad[:3]

    def test_disc_descends_into_planar_depression(self):
        """On a linear ramp the disc tilts: farthest vertex is highest.

        Bilinear interpolation reproduces a linear field EXACTLY, so the
        ordering assertion is rigorous here. The old cone test failed because
        the cone kink introduces up to ~1 world-unit interpolation error,
        making exact vertex ordering impossible without weakening the check.
        A planar ramp is the strongest ordering test that bilinear can
        satisfy without tolerance.
        """
        import math
        # Build a linear-ramp harness: h = H0 + SLOPE * (y - CY)
        # so height increases with y. The disc should tilt accordingly.
        script = self.HARNESS
        for key, val in (('__NR__', 25), ('__NC__', 25),
                         ('__D__', 1.0), ('__CX__', 0.0),
                         ('__CY__', 0.0), ('__CONE_R__', 999.0),
                         ('__SLOPE__', 0.0), ('__H0__', 50.0),
                         ('__WX__', 12.4), ('__WY__', 13.7),
                         ('__R__', 2.83), ('__ZR__', 10),
                         ('__ZS__', 64), ('__ZBOT__', 0.0),
                         ('__ZEXAG__', 10.0), ('__LIFT__', 0.06)):
            script = script.replace(key, repr(val))
        script = script.replace('__FLAT__', '0.0')
        # Override FIELD to be a linear ramp in y
        script = script.replace(
            'const FIELD = (x, y) => FLAT ? H0'
            '\n    : H0 - Math.max(0, CONE_R - Math.hypot(x - CX, y - CY)) * SLOPE;',
            'const FIELD = (x, y) => H0 + 2.0 * y;')
        js = '\n'.join(self._extract(self._html(), n) for n in self.JS_FUNCS)
        import json, shutil, subprocess
        node = shutil.which('node')
        if node is None:
            pytest.skip('node is not installed')
        proc = subprocess.run([node, '-e', script.replace('__JS__', js)],
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        verts = out['verts']
        ys = [v[2] for v in verts]
        # On a linear ramp increasing in y, the vertex with largest y
        # has the largest draped height, and vice versa.
        y_vals = [(v[1], v[2]) for v in verts]
        y_vals.sort()
        # Strictly increasing: each successive y gives a >= height
        for k in range(1, len(y_vals)):
            assert y_vals[k][1] >= y_vals[k - 1][1] - 1e-9, (
                y_vals[k - 1], y_vals[k])
        # Real vertical spread across the disc: the ramp is 2.0 head units per
        # world unit and the disc spans 2*R = 5.66 in y, so the draped field
        # must span ~113 world units. Compare min/max, NOT first vs last
        # vertex: the first (r=0) and last (r=ZR, s=ZS) vertices share
        # py = WY, so a first/last difference is blind to the tilt.
        assert max(ys) - min(ys) > 10.0, (min(ys), max(ys))

    def test_constant_field_is_reproduced_exactly(self):
        """Implementation-independent normalisation pin.

        A correctly weighted interpolation returns a constant field unchanged.
        Weights that do not sum to 1 (the old far-triangle form summed to
        2 - v) scale it instead, so this fails on that defect without needing
        any knowledge of the field shape.
        """
        out = self._run_node(flat=True)
        want = self.ZBOT + (self.H0 - self.ZBOT) * self.ZEXAG + self.LIFT
        bad = [(v[2], want) for v in out['verts'] if abs(v[2] - want) > 1e-9]
        assert not bad, bad[:3]


# ─── Protection zone boundary ring (ring task) ───

class TestProtectionZoneRing:
    """The protection zone must be a BOUNDARY RING, not a filled disc.

    The old zone was a filled radial disc (and before that a flat
    CircleGeometry). A protection zone is a boundary, so only the outline is
    drawn: a thin annulus ribbon whose outer edge sits exactly on the zone
    radius (= env.wellRadius), with every vertex draped onto the head surface
    through the SAME shared ``drapeYAt()``/``surfaceLift()`` sampler the well
    casing and particle use.

    These tests pin that contract at the source and pure-math level without
    re-deriving the drape (already covered by ``TestZoneDrapePerVertex``).
    """

    @staticmethod
    def _html():
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '..', 'webgl_viewer.html')
        with open(path) as f:
            return f.read()

    @staticmethod
    def _extract(content, name):
        """One top-level ``function NAME(...) { ... }`` block, brace matched."""
        head = 'function %s(' % name
        start = content.index(head)
        depth = 0
        for k in range(content.index('{', start), len(content)):
            if content[k] == '{':
                depth += 1
            elif content[k] == '}':
                depth -= 1
                if depth == 0:
                    return content[start:k + 1]
        raise AssertionError('unterminated function %s' % name)

    def test_zone_geometry_is_ribbon_not_filled_disc(self):
        """The old radial-fill-from-centre loop must be gone."""
        content = self._html()
        # The ring is built by fillZoneRing over ZONE_ROWS radial rows.
        assert 'fillZoneRing' in content, 'fillZoneRing owner missing'
        assert 'const ZONE_ROWS = 2' in content, 'ZONE_ROWS ribbon constant missing'
        # makeZoneGeometry must be called with explicit rows, not a disc default.
        assert 'makeZoneGeometry(ZONE_ROWS)' in content
        # The old filled disc looped r from 0 (centre) outward; that must be gone.
        assert 'for (let r = 0; r <= ZONE_RINGS' not in content,  'old radial-fill disc loop still present'

    def test_zone_band_is_thin_boundary_ring(self):
        """Pure-math pin: outer edge on the radius, band thin, no centre."""
        funcs = ('zoneBandWidth', 'zoneRingRadii')
        js = '\n'.join(self._extract(self._html(), n) for n in funcs)
        script = """
const isNum = (v) => typeof v === 'number' && isFinite(v);
__JS__
const cases = [
  { r: 8.0,   cellSize: 1.0,  wxpp: 0.1 },
  { r: 2.83,  cellSize: 0.5,  wxpp: 0.05 },
  { r: 800.0, cellSize: 10.0, wxpp: 1.0 },
];
const out = cases.map((c) => {
  const band = zoneBandWidth(c.r, c.cellSize, c.wxpp);
  const radii = zoneRingRadii(c.r, band);
  return { r: c.r, band, inner: radii[0], outer: radii[1] };
});
console.log(JSON.stringify(out));
""".replace('__JS__', js)
        import json
        import shutil
        import subprocess
        node = shutil.which('node')
        if node is None:
            pytest.skip('node is not installed')
        proc = subprocess.run([node, '-e', script],
                              capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        results = json.loads(proc.stdout.strip().splitlines()[-1])
        for item in results:
            r = item['r']
            # Outer edge must sit exactly on the zone radius.
            assert abs(item['outer'] - r) < 1e-9,  "outer != radius: %s" % item
            # Inner edge must be strictly positive (no centre vertex / fill).
            assert item['inner'] > 0, "inner <= 0 (centre fill?): %s" % item
            # Band must be a thin fraction of the radius, never half of it.
            assert 0 < item['band'] < r * 0.5,  "band not a thin boundary: %s" % item

    def test_zone_ring_drapes_through_shared_sampler(self):
        """fillZoneRing must route every vertex through drapeYAt (source pin)."""
        content = self._html()
        fn = self._extract(content, 'fillZoneRing')
        assert 'drapeYAt(' in fn,  'fillZoneRing does not call the shared drapeYAt sampler'
        # The per-frame update must delegate to fillZoneRing, not rebuild a disc.
        update = content[content.index('function updateSurface('):]
        assert 'fillZoneRing(' in update,  'updateSurface does not delegate to fillZoneRing'
