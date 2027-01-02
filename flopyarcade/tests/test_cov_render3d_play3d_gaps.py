"""Behaviour tests for the 3D visualisation layer (roadmap task T9, part 2).

Targets ``flopyarcade/render3d.py`` and the non-loop half of
``flopyarcade/play3d.py``. ``test_render3d.py`` already exercises both modules
but leaves the grid fallbacks, the trajectory resampling branches, the
zero-period HUD, the whole persistent-figure lifecycle, the backend selection
chain and the ``MockEnv`` contracts uncovered; this file attacks exactly those.

Every assertion is derived from the module's own documented contract (node grid
geometry, bilinear interpolation, episode termination, backend precedence) or
from a geometric invariant. Nothing records a current output as truth. Frame
composition is asserted through a recording axis stub, so no pixels are
compared. No solver, no network, no window and no disk writes beyond pytest's
own ``tmp_path``; the golden baseline, the reference datasets and all
production code stay untouched.
"""

import sys
from unittest import mock

import numpy as np
import pytest

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from flopyarcade import play3d as play3d_mod  # noqa: E402
from flopyarcade import render3d as render3d_mod  # noqa: E402
from flopyarcade.play3d import MockEnv  # noqa: E402
from flopyarcade.render3d import Render3D  # noqa: E402


# ----------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------


class FakeEnv3D:
    """Exposes exactly the attributes ``Render3D`` reads.

    The real objects are ``play3d.MockEnv`` and ``flopyarcade.FloPyEnv``; the
    renderer only touches the fields below, so nothing else is faked.
    """

    ENVTYPE = '6r-c'

    def __init__(self, nrow=6, ncol=6, extent=600.0, heads=None):
        self.nrow = nrow
        self.ncol = ncol
        self.delr = extent / ncol
        self.delc = extent / nrow
        self.extentX = extent
        self.extentY = extent
        if heads is None:
            heads = np.linspace(60.0, 50.0, nrow * ncol).reshape(nrow, ncol)
        self.heads = np.asarray(heads, dtype=float)
        self.particleCoords = [extent * 0.2, extent * 0.5]
        self.wellCoords = [extent * 0.7, extent * 0.45]
        self.wellRadius = 80.0
        self.headSpecNorth = 58.0
        self.headSpecSouth = 57.0
        self.rewardCurrent = 12.5
        self.timeStep = 3
        self.periodLength = 50


class FigureStub:
    """Records the HUD text calls made against the figure."""

    def __init__(self):
        self.text_calls = []

    def text(self, *args, **kwargs):
        self.text_calls.append((args, kwargs))

    def text_args(self, index=0):
        return self.text_calls[index][0]


class RecordingAxis:
    """Records 3D draw calls so composition can be asserted without pixels."""

    def __init__(self):
        self.calls = {}
        self.figure = FigureStub()
        self.xaxis = mock.MagicMock(name='xaxis')
        self.yaxis = mock.MagicMock(name='yaxis')
        self.zaxis = mock.MagicMock(name='zaxis')

    def __getattr__(self, name):
        def _call(*args, **kwargs):
            self.calls.setdefault(name, []).append((args, kwargs))

        return _call

    def count(self, name):
        return len(self.calls.get(name, []))

    def args_of(self, name, index=0):
        return self.calls[name][index][0]

    def plot_lengths(self):
        return [len(call[0][0]) for call in self.calls.get('plot', [])]


def renderer_for(**kwargs):
    """Build a renderer over :class:`FakeEnv3D` with the given overrides."""
    env = kwargs.pop('env', None)
    if env is None:
        env = FakeEnv3D()
    return Render3D(env, **kwargs)


@pytest.fixture(autouse=True)
def _close_all_figures():
    """Keep the Agg figure registry empty around every test in this module."""
    plt.close('all')
    yield
    plt.close('all')


# ----------------------------------------------------------------------------------
# render3d -- head field handling
# ----------------------------------------------------------------------------------


class TestHeadsDimensionality:
    """``_get_heads_2d`` normalises a leading layer axis when present."""

    def test_leading_layer_axis_is_dropped(self):
        heads = np.arange(36.0).reshape(6, 6)
        env = FakeEnv3D(heads=np.stack([heads, heads * 2.0]))
        got = Render3D(env)._get_heads_2d()
        assert got.shape == (6, 6)
        np.testing.assert_allclose(got, heads, rtol=0, atol=1e-12)

    def test_plain_two_dimensional_field_passes_through(self):
        heads = np.arange(12.0).reshape(3, 4)
        env = FakeEnv3D(nrow=3, ncol=4, heads=heads)
        got = Render3D(env)._get_heads_2d()
        assert got.shape == (3, 4)
        np.testing.assert_allclose(got, heads, rtol=0, atol=1e-12)


# ----------------------------------------------------------------------------------
# render3d -- grid construction
# ----------------------------------------------------------------------------------


class TestGridConstruction:
    """``_build_grid`` produces node coordinates on the model grid."""

    def test_node_arrays_span_the_model_extent(self):
        env = FakeEnv3D(nrow=6, ncol=6, extent=600.0)
        renderer = renderer_for(env=env)
        X, Y, Z, head_nodes = renderer._build_grid()
        # (ncol + 1) x (nrow + 1) nodes, not one per cell
        for array in (X, Y, Z, head_nodes):
            assert array.shape == (7, 7)
        # nodes are placed on the model extent, cell centres included
        assert X[0, 0] == pytest.approx(0.0)
        assert X[0, -1] == pytest.approx(env.extentX)
        assert Y[0, 0] == pytest.approx(0.0)
        assert Y[-1, 0] == pytest.approx(env.extentY)
        np.testing.assert_allclose(X[0], np.linspace(0.0, 600.0, 7), atol=1e-12)
        np.testing.assert_allclose(Y[:, 0], np.linspace(0.0, 600.0, 7), atol=1e-12)

    def test_grid_is_built_once_and_cached(self):
        renderer = renderer_for()
        assert renderer._build_grid() is renderer._build_grid()

    def test_elevation_scale_applies_to_the_surface_height_only(self):
        low = renderer_for(elevation_scale=1.0)
        high = renderer_for(elevation_scale=3.0)
        _, _, Z_low, _ = low._build_grid()
        _, _, Z_high, _ = high._build_grid()
        np.testing.assert_allclose(Z_high, 3.0 * Z_low, rtol=0, atol=1e-9)

    def test_mismatched_field_is_resampled_onto_the_model_grid(self):
        env = FakeEnv3D(nrow=6, ncol=6,
                        heads=np.linspace(60.0, 50.0, 9).reshape(3, 3))
        _, _, _, head_nodes = renderer_for(env=env)._build_grid()
        assert head_nodes.shape == (7, 7)
        # bilinear resampling of a bounded field cannot leave its range
        assert head_nodes.min() >= 50.0 - 1e-9
        assert head_nodes.max() <= 60.0 + 1e-9

    def test_resize_is_used_when_scipy_is_unavailable(self):
        env = FakeEnv3D(nrow=6, ncol=6,
                        heads=np.linspace(60.0, 50.0, 9).reshape(3, 3))
        renderer = renderer_for(env=env)
        with mock.patch.dict(sys.modules, {'scipy.ndimage': None}):
            _, _, _, head_nodes = renderer._build_grid()
        assert head_nodes.shape == (7, 7)


# ----------------------------------------------------------------------------------
# render3d -- interpolation and surface positions
# ----------------------------------------------------------------------------------


class TestHeadInterpolation:
    """``_interpolate_head`` is bilinear over cell centres."""

    @staticmethod
    def _linear_field(nrow=5, ncol=5):
        rows = np.arange(nrow, dtype=float)
        cols = np.arange(ncol, dtype=float)
        return 10.0 + 1.0 * rows[:, None] + 2.0 * cols[None, :]

    def test_cell_centres_reproduce_the_field_exactly(self):
        nrow, ncol = 5, 5
        field = self._linear_field(nrow, ncol)
        renderer = renderer_for(env=FakeEnv3D(nrow=nrow, ncol=ncol, heads=field))
        delr, delc = renderer.delr, renderer.delc
        for r in range(nrow):
            for c in range(ncol):
                px = (c + 0.5) * delr
                py = (nrow - 1 - r + 0.5) * delc
                got = renderer._interpolate_head(px, py)
                np.testing.assert_allclose(got, field[r, c], rtol=0, atol=1e-9)

    def test_a_constant_field_interpolates_to_itself_everywhere(self):
        renderer = renderer_for(env=FakeEnv3D(nrow=4, ncol=4,
                                              heads=np.full((4, 4), 42.0)))
        for px, py in [(0.0, 0.0), (37.5, 62.5), (150.0, 25.0), (900.0, -20.0)]:
            assert renderer._interpolate_head(px, py) == pytest.approx(42.0)

    def test_queries_outside_the_domain_are_clamped_to_edge_cells(self):
        nrow = ncol = 4
        field = np.arange(16.0).reshape(nrow, ncol)
        renderer = renderer_for(env=FakeEnv3D(nrow=nrow, ncol=ncol, heads=field))
        # Column index follows +x, but the row index is inverted: the source
        # maps py through ``nrow - 1 - py / delc``, so small py reaches the
        # LAST row. Both axes are clipped into the valid cell range, so an
        # out-of-domain query must return an edge cell centre value exactly.
        assert renderer._interpolate_head(-1.0e3, -1.0e3) == pytest.approx(field[nrow - 1, 0])
        assert renderer._interpolate_head(1.0e6, -1.0e3) == pytest.approx(field[nrow - 1, ncol - 1])
        assert renderer._interpolate_head(1.0e6, 1.0e6) == pytest.approx(field[0, ncol - 1])
        assert renderer._interpolate_head(-1.0e3, 1.0e6) == pytest.approx(field[0, 0])
        # the clamp is saturating: far outside is identical to just outside
        near = renderer._interpolate_head(-1.0e3, -1.0e3)
        far = renderer._interpolate_head(-1.0e9, -1.0e9)
        assert near == pytest.approx(far)


class TestSurfacePosition:
    """``_pos3d`` pins a planar coordinate onto the interpolated surface."""

    def test_z_is_the_interpolated_head_value(self):
        renderer = renderer_for(elevation_scale=1.0)
        px, py = 120.0, 240.0
        pos = renderer._pos3d(px, py)
        np.testing.assert_allclose(pos, [px, py, renderer._interpolate_head(px, py)],
                                   rtol=0, atol=1e-9)

    def test_elevation_scale_scales_only_the_height(self):
        px, py = 90.0, 210.0
        p_low = renderer_for(elevation_scale=1.0)._pos3d(px, py)
        p_high = renderer_for(elevation_scale=3.0)._pos3d(px, py)
        assert p_high[0] == pytest.approx(p_low[0])
        assert p_high[1] == pytest.approx(p_low[1])
        assert p_high[2] == pytest.approx(3.0 * p_low[2])

    def test_three_dimensional_coordinates_use_only_x_and_y(self):
        env = FakeEnv3D()
        env.particleCoords = [111.0, 222.0, 999.0]
        pos = Render3D(env)._get_particle_position()
        assert pos[0] == pytest.approx(111.0)
        assert pos[1] == pytest.approx(222.0)
        # the supplied z is irrelevant: the particle sits on the surface
        assert pos[2] != pytest.approx(999.0)

    def test_well_position_follows_well_coords(self):
        env = FakeEnv3D()
        env.wellCoords = [300.0, 150.0]
        pos = Render3D(env)._get_well_position()
        assert pos[0] == pytest.approx(300.0)
        assert pos[1] == pytest.approx(150.0)


# ----------------------------------------------------------------------------------
# render3d -- frame composition
# ----------------------------------------------------------------------------------


class TestFrameComposition:
    """``_draw_frame`` composes surface, trajectory, markers and HUD."""

    def test_surface_wireframe_markers_and_hud_are_all_drawn(self):
        axis = RecordingAxis()
        renderer_for()._draw_frame(axis)
        assert axis.count('plot_surface') == 1
        assert axis.count('plot_wireframe') == 1
        # particle glow layers (4) + trajectory-free well marker + glow
        assert axis.count('scatter') >= 5
        assert len(axis.figure.text_calls) == 1

    def test_the_capture_zone_ring_is_skipped_without_a_well_radius(self):
        with_radius = RecordingAxis()
        renderer_for()._draw_frame(with_radius)
        env = FakeEnv3D()
        del env.wellRadius
        without = RecordingAxis()
        renderer_for(env=env)._draw_frame(without)
        # eight concentric well rings plus two boundary lines either way,
        # and exactly one extra ring when a capture radius is declared
        assert with_radius.count('plot') == 11
        assert without.count('plot') == 10

    def test_boundary_lines_follow_the_head_specification(self):
        with_bounds = RecordingAxis()
        renderer_for()._draw_frame(with_bounds)
        env = FakeEnv3D()
        env.headSpecNorth = None
        env.headSpecSouth = None
        no_bounds = RecordingAxis()
        renderer_for(env=env)._draw_frame(no_bounds)
        assert with_bounds.count('plot') - no_bounds.count('plot') == 2

    def test_a_stationary_particle_yields_a_densified_two_point_line(self):
        env = FakeEnv3D(heads=np.full((6, 6), 55.0))
        axis = RecordingAxis()
        renderer = renderer_for(env=env)
        for _ in range(3):
            renderer.record_trajectory()
        renderer._draw_frame(axis)
        assert 20 in axis.plot_lengths()

    def test_three_unique_positions_are_spline_resampled(self):
        env = FakeEnv3D()
        axis = RecordingAxis()
        renderer = renderer_for(env=env)
        for frac in (0.10, 0.45, 0.80):
            env.particleCoords = [env.extentX * frac, env.extentY * 0.5]
            renderer.record_trajectory()
        renderer._draw_frame(axis)
        # three unique arc-length samples are densified to len(unique) * 10
        assert 30 in axis.plot_lengths()

    def test_trajectory_falls_back_to_unique_points_without_a_spline(self):
        env = FakeEnv3D()
        axis = RecordingAxis()
        renderer = renderer_for(env=env)
        for frac in (0.10, 0.45, 0.80):
            env.particleCoords = [env.extentX * frac, env.extentY * 0.5]
            renderer.record_trajectory()
        with mock.patch.dict(sys.modules, {'scipy.interpolate': None}):
            renderer._draw_frame(axis)
        # no densification happened: the three unique samples are plotted as-is
        assert 3 in axis.plot_lengths()

    def test_two_recorded_positions_are_interpolated_to_twenty(self):
        env = FakeEnv3D()
        axis = RecordingAxis()
        renderer = renderer_for(env=env)
        env.particleCoords = [env.extentX * 0.10, env.extentY * 0.5]
        renderer.record_trajectory()
        env.particleCoords = [env.extentX * 0.60, env.extentY * 0.5]
        renderer.record_trajectory()
        renderer._draw_frame(axis)
        assert 20 in axis.plot_lengths()

    def test_zero_period_length_renders_an_empty_progress_bar(self):
        env = FakeEnv3D()
        env.periodLength = 0
        axis = RecordingAxis()
        renderer_for(env=env)._draw_frame(axis)
        hud = axis.figure.text_args(0)[2]
        assert 'TIME: 3d' in hud
        assert '\u2591' * 10 in hud
        assert 'SCORE: 12.5' in hud

    def test_progress_bar_fills_with_elapsed_time(self):
        env = FakeEnv3D()
        env.timeStep = 25
        env.periodLength = 50
        axis = RecordingAxis()
        renderer_for(env=env)._draw_frame(axis)
        hud = axis.figure.text_args(0)[2]
        assert '25/50' in hud
        assert '\u2588' * 5 in hud  # half of the ten block bar

    def test_explicit_step_and_total_override_the_environment_values(self):
        env = FakeEnv3D()
        env.timeStep = 1
        env.periodLength = 999
        axis = RecordingAxis()
        renderer_for(env=env)._draw_frame(axis, step_num=7, total_steps=14)
        hud = axis.figure.text_args(0)[2]
        assert 'TIME: 7d' in hud
        assert '7/14' in hud

    def test_axes_are_stripped_and_the_view_is_fixed(self):
        axis = RecordingAxis()
        renderer_for()._draw_frame(axis)
        assert axis.count('set_xticks') == 1
        assert axis.count('set_yticks') == 1
        assert axis.count('set_zticks') == 1
        assert axis.count('view_init') == 1
        assert axis.count('grid') == 1


# ----------------------------------------------------------------------------------
# render3d -- figure lifecycle
# ----------------------------------------------------------------------------------


class TestFigureLifecycle:
    """``render``, ``render_live`` and ``close`` own the matplotlib window."""

    def test_headless_render_returns_none_and_closes_the_figure(self):
        renderer = renderer_for()
        assert renderer.render() is None
        assert plt.get_fignums() == []

    def test_render_to_a_path_returns_that_path_and_writes_a_file(self, tmp_path):
        target = tmp_path / 'nested' / 'frame.png'
        renderer = renderer_for()
        assert renderer.render(save_path=str(target)) == str(target)
        assert target.exists()
        assert target.stat().st_size > 0

    def test_onscreen_render_shows_and_keeps_the_window(self):
        renderer = renderer_for(headless=False)
        with mock.patch.object(plt, 'show') as show:
            assert renderer.render() is None
            assert show.call_count == 1
        assert plt.get_fignums() != []

    def test_render_live_creates_then_reuses_a_single_figure(self):
        renderer = renderer_for()
        renderer.render_live(1, 10)
        first = renderer._fig
        assert first is not None
        renderer.render_live(2, 10)
        assert renderer._fig is first
        assert len(plt.get_fignums()) == 1

    def test_render_live_does_not_accumulate_hud_text(self):
        renderer = renderer_for()
        for step in range(3):
            renderer.render_live(step + 1, 10)
        assert len(renderer._fig.texts) == 1

    def test_close_releases_the_persistent_figure_and_is_idempotent(self):
        renderer = renderer_for()
        renderer.render_live()
        assert renderer._fig is not None
        renderer.close()
        assert renderer._fig is None
        assert renderer._ax is None
        renderer.close()

    def test_close_without_a_live_figure_is_a_no_op(self):
        renderer = renderer_for()
        renderer.close()
        assert renderer._fig is None


class TestConvenienceWrapper:
    """``render_environment_3d`` forwards its arguments to the renderer."""

    def test_arguments_reach_the_renderer(self, monkeypatch):
        seen = {}

        class SpyRenderer:
            def __init__(self, env, headless=True, **kwargs):
                seen['env'] = env
                seen['headless'] = headless
                seen.update(kwargs)

            def render(self, save_path=None):
                seen['save_path'] = save_path
                return save_path

        monkeypatch.setattr(render3d_mod, 'Render3D', SpyRenderer)
        env = FakeEnv3D()
        result = render3d_mod.render_environment_3d(
            env, output_path='/tmp/out.png', elevation_scale=2.0,
            colormap='virginia')
        assert result == '/tmp/out.png'
        assert seen['env'] is env
        # a save path implies headless rendering
        assert seen['headless'] is True
        assert seen['elevation_scale'] == 2.0
        assert seen['colormap'] == 'virginia'
        assert seen['save_path'] == '/tmp/out.png'

    def test_without_an_output_path_the_renderer_is_interactive(self, monkeypatch):
        seen = {}

        class SpyRenderer:
            def __init__(self, env, headless=True, **kwargs):
                seen['headless'] = headless

            def render(self, save_path=None):
                return 'shown'

        monkeypatch.setattr(render3d_mod, 'Render3D', SpyRenderer)
        assert render3d_mod.render_environment_3d(FakeEnv3D()) == 'shown'
        assert seen['headless'] is False


# ----------------------------------------------------------------------------------
# play3d -- synthetic environment
# ----------------------------------------------------------------------------------


class TestMockEnvGeometry:
    """``MockEnv`` derives its grid from the cell pitch."""

    def test_extents_follow_the_cell_pitch(self):
        env = MockEnv(nrow=7, ncol=5, delr=100.0, delc=25.0)
        assert env.extentX == pytest.approx(5 * 25.0)
        assert env.extentY == pytest.approx(7 * 25.0)

    def test_head_field_matches_the_model_grid(self):
        env = MockEnv(nrow=9, ncol=4)
        assert env.heads.shape == (9, 4)
        assert np.all(np.isfinite(env.heads))

    def test_particle_and_well_start_inside_the_domain(self):
        env = MockEnv(nrow=8, ncol=8)
        assert 0.0 < env.particleCoords[0] < env.extentX
        assert 0.0 < env.particleCoords[1] < env.extentY
        assert 0.0 < env.wellCoords[0] < env.extentX


class TestMockEnvStepping:
    """``MockEnv`` advances the particle a fixed fraction per step."""

    def test_step_advances_the_particle_and_the_clock(self):
        env = MockEnv(nrow=6, ncol=6)
        before = env.particleCoords[0]
        coords, reward, terminated, truncated, info = env.step()
        assert coords == env.particleCoords
        assert coords[0] == pytest.approx(before + env.extentX * 0.03)
        assert coords[1] == env.particleCoords[1]
        assert reward == 0.0
        assert truncated is False
        assert info == {}
        assert terminated is False
        assert env.timeStep == 1

    def test_the_particle_stops_and_terminates_at_the_domain_edge(self):
        env = MockEnv(nrow=6, ncol=6)
        for _ in range(30):
            _, _, terminated, _, _ = env.step()
        assert terminated is True
        assert env.done is True
        assert env.particleCoords[0] == pytest.approx(env.extentX * 0.95)

    def test_reset_restores_the_initial_state(self):
        env = MockEnv(nrow=6, ncol=6)
        initial = list(env.particleCoords)
        for _ in range(5):
            env.step()
        obs = env.reset()
        assert env.particleCoords == pytest.approx(initial)
        assert env.done is False
        assert env.timeStep == 0
        assert env.rewardCurrent == 142
        assert obs['heads'] is env.heads

    def test_distance_to_well_is_euclidean(self):
        env = MockEnv(nrow=4, ncol=4)
        assert env.distance_to_well([0.0, 0.0], [3.0, 4.0]) == pytest.approx(5.0)
        assert env.distance_to_well([1.0, 1.0], [1.0, 1.0]) == pytest.approx(0.0)


# ----------------------------------------------------------------------------------
# play3d -- backend selection and frame helper
# ----------------------------------------------------------------------------------


class TestBackendSelection:
    """``_setup_backend`` honours the documented backend precedence."""

    def test_headless_mode_uses_agg(self):
        with mock.patch.object(matplotlib, 'use') as use:
            module = play3d_mod._setup_backend(live=False)
        use.assert_called_once_with('Agg')
        assert module is plt

    def test_live_mode_prefers_a_gui_backend(self):
        with mock.patch.object(matplotlib, 'use') as use:
            play3d_mod._setup_backend(live=True)
        assert use.call_args_list[0] == mock.call('TkAgg')
        assert len(use.call_args_list) == 1

    def test_live_mode_falls_back_to_qt_when_tk_is_unavailable(self):
        chosen = []

        def fake_use(name):
            chosen.append(name)
            if name == 'TkAgg':
                raise RuntimeError('no Tk available')

        with mock.patch.object(matplotlib, 'use', side_effect=fake_use):
            play3d_mod._setup_backend(live=True)
        assert chosen == ['TkAgg', 'Qt5Agg']

    def test_live_mode_falls_back_to_agg_and_warns_without_any_gui(self, capsys):
        chosen = []

        def fake_use(name):
            chosen.append(name)
            if name != 'Agg':
                raise RuntimeError('no GUI available')

        with mock.patch.object(matplotlib, 'use', side_effect=fake_use):
            play3d_mod._setup_backend(live=True)
        assert chosen[-1] == 'Agg'
        assert 'No GUI backend' in capsys.readouterr().out


class TestRenderFrameHelper:
    """``_render_frame`` builds a 3D figure and delegates the drawing."""

    def test_a_single_black_3d_axes_is_created(self):
        env = MockEnv(nrow=6, ncol=6)
        renderer = Render3D(env, headless=True)
        fig = play3d_mod._render_frame(env, renderer, 1, 6, plt)
        try:
            assert len(fig.axes) == 1
            assert fig.axes[0].name == '3d'
            black = np.asarray(fig.get_facecolor()).reshape(-1)
            np.testing.assert_allclose(black[:3], [0.0, 0.0, 0.0], atol=1e-9)
        finally:
            plt.close(fig)

    def test_the_renderer_draws_onto_the_created_axes(self):
        env = MockEnv(nrow=6, ncol=6)
        renderer = Render3D(env, headless=True)
        fig = play3d_mod._render_frame(env, renderer, 3, 6, plt)
        try:
            with mock.patch.object(renderer, '_draw_frame',
                                   wraps=renderer._draw_frame) as draw:
                fig2 = play3d_mod._render_frame(env, renderer, 4, 6, plt)
                draw.assert_called_once_with(fig2.axes[0], 4, 6)
            plt.close(fig2)
        finally:
            plt.close(fig)
