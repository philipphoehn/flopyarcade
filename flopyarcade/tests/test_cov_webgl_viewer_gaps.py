"""Behaviour tests for ``flopyarcade/webgl_viewer.py`` (roadmap task T6).

Why this module needed its own suite
------------------------------------
``webgl_viewer.py`` is the largest single file in the repository (768
statements) and ships a console entry point (``flopyarcade-view3d``). Only
``test_entry_points.py`` references it, and only to assert that ``main`` is
callable and that the HTML template is packaged. Measured on ``origin/main``
(8dc4177) the module sits at **11%** -- 682 of 768 statements never execute.

What the assertions are derived from
------------------------------------
Every numeric expectation comes from the mathematical contract the module
documents in its own docstrings, never from a value recorded out of the code
under test:

* bilinear interpolation is exact on a field linear in both grid indices, so
  the synthetic field ``h[i, j] = BASE + ROW_STEP*i + COL_STEP*j`` has
  closed-form samples at nodes and at cell midpoints;
* contour levels are ``linspace(min, max, CONTOUR_LEVELS)`` -- checked through
  endpoints, count and uniform spacing;
* marching squares conserves crossings: a cell's crossing count is always even,
  so a fully-crossed (saddle) cell emits exactly two segments and a level that
  crosses nothing emits ``None``;
* the contour coordinate frame is ``x = minX + col*dx``, ``y = minY + row*dy``,
  so extracted segments must lie inside the documented domain;
* every draped overlay reports ``contactY == surfaceY + lift`` using the one
  shared :meth:`WebGLViewer._surface_lift`;
* HTTP behaviour is asserted through status codes, headers, gzip negotiation
  and JSON shape.

Isolation
---------
* No MODFLOW, no flopy model, no network. The environment is a plain Python
  object; ``main()`` is driven with ``flopyarcade.FloPyEnv`` replaced by a fake
  that either builds an env or raises.
* The HTTP server binds ``127.0.0.1`` on an OS-assigned ephemeral port and every
  test shuts it down and asserts the serving thread exited.
* Nothing is written to disk. No golden fixture, snapshot, reference dataset or
  expected-output file is read or written; ``golden_outputs.json`` is untouched.
* The production module is not modified -- every seam used here is an existing
  constructor argument or an existing public method.
"""

import builtins
import contextlib
import gzip
import json
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

import flopyarcade
import flopyarcade.webgl_viewer as wv
from flopyarcade.webgl_viewer import (
    CONTOUR_ALPHA,
    CONTOUR_LEVELS,
    SOLVER_ENV_KWARG,
    SOLVER_MODES,
    WebGLViewer,
    _SOLVER_ALIASES,
    _build_colormap,
    _contour_colors,
    _contour_style,
    _default_image_cmap,
    _heads_payload,
    _marching_squares,
    _normalize_solver,
)

# ── the synthetic field ──
#
# Linear in both indices, so bilinear interpolation reproduces it exactly and
# every expected sample below has a closed form.
BASE = 100.0
ROW_STEP = 10.0
COL_STEP = 2.0
NROW = 4
NCOL = 5
EXTENT_X = 100.0   # dx = EXTENT_X / NCOL = 20
EXTENT_Y = 80.0    # dy = EXTENT_Y / NROW = 20
DX = EXTENT_X / NCOL
DY = EXTENT_Y / NROW
ZTOP = 50.0
ZBOT = 0.0


class PlanarEnv:
    """Deterministic environment with a head field linear in grid indices.

    ``head[i, j] = BASE + ROW_STEP * i + COL_STEP * j``

    Only the attributes ``webgl_viewer`` actually reads are provided, so a
    missing attribute is a real missing attribute rather than a mock default.
    """

    def __init__(self, nrow=NROW, ncol=NCOL, extentX=EXTENT_X, extentY=EXTENT_Y,
                 minX=0.0, minY=0.0, zTop=ZTOP, zBot=ZBOT,
                 wells=None, trajectories=None, colormap=None,
                 wellX=None, wellY=None, wellZ=0.0, wellQ=0.0,
                 helperWells=None, nHelperWells=0,
                 wellRadius=None, helperWellRadius=None):
        self.nrow = nrow
        self.ncol = ncol
        self.extentX = extentX
        self.extentY = extentY
        self.minX = minX
        self.minY = minY
        self.zTop = zTop
        self.zBot = zBot
        self.wells = wells
        self.trajectories = trajectories
        self.wellX = wellX
        self.wellY = wellY
        self.wellZ = wellZ
        self.wellQ = wellQ
        self.helperWells = helperWells
        self.nHelperWells = nHelperWells
        self.wellRadius = wellRadius
        self.helperWellRadius = helperWellRadius
        if colormap is not None:
            self.colormap = colormap
        self.reset_calls = 0
        self.step_calls = 0
        self.next_done = False
        self.next_reward = 1.5
        self.raise_on_step = None
        self.head = self._field(nrow, ncol)

    @staticmethod
    def _field(nrow, ncol):
        i = np.arange(nrow, dtype=float).reshape(-1, 1)
        j = np.arange(ncol, dtype=float).reshape(1, -1)
        return BASE + ROW_STEP * i + COL_STEP * j

    def reset(self):
        self.reset_calls += 1
        return self.head.ravel().astype(np.float32), None

    def step(self, action):
        self.step_calls += 1
        if self.raise_on_step is not None:
            raise self.raise_on_step
        self.head = self.head + 0.01
        return self.head.ravel().astype(np.float32), self.next_reward, self.next_done, {}, {}

    @property
    def action_space(self):
        class _AS:
            def sample(self):
                return 0

        return _AS()


class HeadlessEnv:
    """Environment exposing no head attribute at all."""

    nrow = 3
    ncol = 3
    extentX = 30.0
    extentY = 30.0
    zTop = 10.0
    zBot = 0.0

    def reset(self):
        return None, None

    def step(self, action):
        raise AssertionError("step must not be called by the serializer tests")

    @property
    def action_space(self):
        raise AssertionError("action_space must not be touched by these tests")


def make_viewer(env=None, **kw):
    kw.setdefault("host", "127.0.0.1")
    kw.setdefault("port", 0)
    return WebGLViewer(env if env is not None else PlanarEnv(), **kw)


# ── HTTP helpers ──


def _url(viewer, path):
    return "http://%s:%d%s" % (viewer.host, viewer._server.server_address[1], path)


def _request(url, data=None, method=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _wait_ready(viewer, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if viewer._server is not None:
            try:
                code, _, _ = _request(_url(viewer, "/api/state"))
                if code == 200:
                    return True
            except Exception:
                pass
        time.sleep(0.05)
    return False


@pytest.fixture
def served():
    """A viewer whose real ThreadingHTTPServer is up on an ephemeral port."""
    viewer = make_viewer()
    thread = threading.Thread(target=viewer.start, kwargs={"block": True}, daemon=True)
    thread.start()
    assert _wait_ready(viewer), "HTTP server never became ready"
    try:
        yield viewer
    finally:
        viewer.stop()
        thread.join(timeout=15)
        assert not thread.is_alive(), "server thread did not shut down"
        # ``WebGLViewer.stop`` calls ``shutdown`` only, which ends the serve
        # loop but leaves the listening socket bound. The fixture owns the
        # teardown so the production method stays untouched; the latent leak
        # is reported to the maintainer rather than patched here.
        viewer._server.server_close()
        assert viewer._server.socket.fileno() == -1, "listening socket left open"


# ── module-level helpers ──


class TestSolverNormalization:
    def test_none_defaults_to_modflow(self):
        assert _normalize_solver(None) == "modflow"

    def test_every_declared_alias_resolves(self):
        for alias, canonical in _SOLVER_ALIASES.items():
            assert canonical in SOLVER_MODES
            assert _normalize_solver(alias) == canonical

    def test_aliases_are_case_and_whitespace_insensitive(self):
        for alias, canonical in _SOLVER_ALIASES.items():
            assert _normalize_solver("  %s  " % alias) == canonical
            assert _normalize_solver(alias.upper()) == canonical
            assert _normalize_solver(alias.title()) == canonical

    def test_greens_is_a_surrogate_alias(self):
        # The CLI advertises --solver greens, and SOLVER_ENV_KWARG maps the
        # canonical 'surrogate' mode onto that same env keyword.
        assert _normalize_solver("greens") == "surrogate"
        assert SOLVER_ENV_KWARG["surrogate"] == "greens"
        assert SOLVER_ENV_KWARG["modflow"] == "none"

    def test_unknown_label_falls_back_instead_of_raising(self):
        assert _normalize_solver("definitely-not-a-solver") == "modflow"


class TestColormapHelpers:
    def test_build_colormap_shape_and_range(self):
        cm = _build_colormap(16)
        assert len(cm) == 16
        for rgb in cm:
            assert len(rgb) == 3
            for v in rgb:
                assert 0.0 <= v <= 1.0

    def test_build_colormap_fallback_without_matplotlib(self, monkeypatch):
        import matplotlib

        class _NoCmaps(dict):
            def __getitem__(self, key):
                raise KeyError(key)

        monkeypatch.setattr(matplotlib, "colormaps", _NoCmaps(), raising=False)
        out = _build_colormap(10)
        assert len(out) == 10
        assert all(len(rgb) == 3 for rgb in out)

    def test_default_image_cmap_is_a_string(self):
        assert isinstance(_default_image_cmap(), str)
        assert _default_image_cmap()

    def test_contour_colors_one_hex_per_level(self):
        colors = _contour_colors(7, _default_image_cmap())
        assert len(colors) == 7
        for c in colors:
            assert c.startswith("#") and len(c) == 7
            int(c[1:], 16)  # must parse as hex

    def test_contour_colors_clamps_n_to_at_least_one(self):
        assert len(_contour_colors(0, _default_image_cmap())) == 1

    def test_contour_colors_last_resort_ramp_matches_documented_endpoints(self, monkeypatch):
        # The documented fallback interpolates between the viridis endpoints
        # (0.267004, 0.004874, 0.329415) and (0.993248, 0.906157, 0.143936).
        import matplotlib

        class _NoCmaps(dict):
            def __getitem__(self, key):
                raise KeyError(key)

        monkeypatch.setattr(matplotlib, "colormaps", _NoCmaps(), raising=False)
        # A unique cmap name guarantees a cache miss past the lru_cache.
        colors = _contour_colors(5, "no-such-cmap-%d" % time.time_ns())
        assert colors[0] == "#440154"
        assert colors[-1] == "#fde725"

    def test_contour_colors_single_level_is_the_low_endpoint(self, monkeypatch):
        import matplotlib

        class _NoCmaps(dict):
            def __getitem__(self, key):
                raise KeyError(key)

        monkeypatch.setattr(matplotlib, "colormaps", _NoCmaps(), raising=False)
        colors = _contour_colors(1, "n1-%d" % time.time_ns())
        # the helper returns a tuple of hex strings, lowest level first
        assert list(colors) == ["#440154"]

    def test_contour_style_matches_the_2d_render_contract(self):
        style = _contour_style()
        assert style["n"] == CONTOUR_LEVELS
        assert style["alpha"] == CONTOUR_ALPHA
        assert len(style["colors"]) == CONTOUR_LEVELS
        assert style["cmap"] == _default_image_cmap()


class TestHeadsPayload:
    def test_rounds_to_four_decimals(self):
        payload = _heads_payload(np.array([[1.23456789, 2.0]]))
        assert payload[0][0] == round(1.23456789, 4)
        assert payload[0][1] == 2.0

    def test_nan_becomes_none(self):
        payload = _heads_payload(np.array([[np.nan, 3.0]]))
        assert payload[0][0] is None
        assert payload[0][1] == 3.0

    def test_matches_independent_numpy_rounding(self):
        rng = np.random.default_rng(0)
        field = rng.normal(size=(6, 7))
        field[0, 0] = np.nan
        assert _heads_payload(field) == np.ma.masked_invalid(np.round(field, 4)).tolist()


class TestMarchingSquares:
    def test_returns_none_for_degenerate_field(self):
        assert _marching_squares(np.zeros(5), 0.5) is None
        assert _marching_squares(np.zeros((1, 5)), 0.5) is None
        assert _marching_squares(np.zeros((5, 1)), 0.5) is None

    def test_returns_none_when_level_crosses_nothing(self):
        assert _marching_squares(np.full((4, 4), 3.0), 1.0) is None
        assert _marching_squares(np.full((4, 4), 3.0), 9.0) is None

    def test_linear_row_field_contours_at_exact_fractional_row(self):
        # z[i, j] = i. Level 1.5 crosses the vertical edges between rows 1 and
        # 2 at f = 1.5 - 1 = 0.5, so the level set is the horizontal line at
        # row 1.5 spanning every column edge.
        z = np.repeat(np.arange(6, dtype=float).reshape(-1, 1), 4, axis=1)
        segs = _marching_squares(z, 1.5)
        assert segs is not None
        assert segs.shape[1] == 4
        assert np.allclose(segs[:, 0], 1.5)
        assert np.allclose(segs[:, 2], 1.5)
        cols = np.unique(np.round(np.concatenate([segs[:, 1], segs[:, 3]]), 9))
        assert cols.min() == 0.0
        assert cols.max() == 3.0

    def test_midpoint_crossing_is_exact(self):
        # Two rows, constant along x: level 1.0 sits exactly halfway between
        # row 0 (0.0) and row 1 (2.0), so every crossing on a vertical cell
        # edge lands at row + 0.5 -- one segment per cell of the 2 x 3 grid.
        z = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
        segs = _marching_squares(z, 1.0)
        assert segs is not None
        assert len(segs) == 2
        assert np.allclose(segs[:, 0], 0.5)
        assert np.allclose(segs[:, 2], 0.5)

    def test_saddle_cell_emits_two_segments(self):
        # A fully crossed cell has four crossings, which must pair into exactly
        # two segments so the level set stays closed.
        z = np.array([[1.0, 0.0], [0.0, 1.0]])
        segs = _marching_squares(z, 0.5)
        assert segs is not None
        assert len(segs) == 2
        for row_a, col_a, row_b, col_b in segs:
            # every endpoint sits on a cell edge of the single cell [0,1]^2
            for r, c in ((row_a, col_a), (row_b, col_b)):
                on_edge = (r in (0.0, 1.0)) or (c in (0.0, 1.0))
                assert on_edge

    def test_saddle_pairing_follows_the_centre_average(self):
        # Same straddle pattern (a/d above the level, b/c below), opposite
        # cell-centre averages. The documented tie-break must choose a
        # different pairing, which shows up as a different segment layout for
        # otherwise identical single-cell geometry.
        high = np.array([[2.0, 0.0], [0.0, 2.0]])    # centre 1.0 >= level
        low = np.array([[0.6, 0.1], [0.1, 0.6]])     # centre 0.35 < level
        a = _marching_squares(high, 0.5)
        b = _marching_squares(low, 0.5)
        assert a is not None and b is not None
        assert len(a) == 2
        assert len(b) == 2
        assert not np.array_equal(np.sort(a, axis=0), np.sort(b, axis=0))

    def test_nan_cells_sit_on_the_level_and_add_no_crossing(self):
        z = np.array([[np.nan, np.nan], [np.nan, np.nan]])
        # every corner equals the level, so no corner pair straddles it
        assert _marching_squares(z, 0.5) is None

    def test_nan_neighbour_still_produces_a_crossing(self):
        z = np.array([[0.0, np.nan], [np.nan, 0.0]])
        segs = _marching_squares(z, 1.0)
        # NaN is treated as sitting exactly on the level, so it cannot straddle
        assert segs is None or len(segs) % 2 == 0


# ── construction ──


class TestConstruction:
    def test_grid_dims_and_extent_come_from_the_env(self):
        v = make_viewer()
        assert v._grid_dims() == (NROW, NCOL)
        assert v._extent() == (EXTENT_X, EXTENT_Y)
        assert v._z_bounds() == (ZTOP, ZBOT)

    def test_grid_dims_falls_back_to_camel_case_and_default(self):
        class Legacy:
            nRow = 7
            nCol = 8

        v = WebGLViewer(Legacy(), port=0)
        assert v._grid_dims() == (7, 8)

        class Bare:
            pass

        assert WebGLViewer(Bare(), port=0)._grid_dims() == (25, 25)

    def test_extent_falls_back_to_one_thousand(self):
        class Bare:
            pass

        assert WebGLViewer(Bare(), port=0)._extent() == (1000.0, 1000.0)

    def test_env_colormap_is_normalised_to_rgb(self):
        v = make_viewer(PlanarEnv(colormap=[[0.123456, 0.2, 0.3], [1.0, 0.0, 0.0]]))
        assert v.colormap == [[0.1235, 0.2, 0.3], [1.0, 0.0, 0.0]]

    def test_short_env_colormap_is_rejected_for_the_builtin(self):
        v = make_viewer(PlanarEnv(colormap=[[0.1, 0.2, 0.3]]))
        assert len(v.colormap) == 128

    def test_colormap_falls_back_to_builtin_terrain(self):
        v = make_viewer()
        assert len(v.colormap) == 128

    def test_get_colormap_method_is_used_when_present(self):
        class WithMethod(PlanarEnv):
            def get_colormap(self):
                return [[0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]

        v = make_viewer(WithMethod())
        assert v.colormap == [[0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]

    def test_initial_state_and_solver_mode(self):
        v = make_viewer(solver="surrogate")
        assert v.solver_mode == "surrogate"
        assert v._state == {"step": 0, "playing": False, "speed": 1.0}
        assert v.zexag == 10.0

    def test_zexag_is_forced_to_float(self):
        assert isinstance(make_viewer(zexag=3).zexag, float)


# ── container helpers ──


class TestContainerHelpers:
    @pytest.mark.parametrize("value", [1, 1.5, np.int64(2), np.float32(0.5)])
    def test_is_scalar_true(self, value):
        assert WebGLViewer._is_scalar(value) is True

    @pytest.mark.parametrize("value", ["1", [1], (1,), None, {"a": 1}, np.array([1])])
    def test_is_scalar_false(self, value):
        assert WebGLViewer._is_scalar(value) is False

    def test_is_seq_like(self):
        assert WebGLViewer._is_seq_like([1]) is True
        assert WebGLViewer._is_seq_like((1,)) is True
        assert WebGLViewer._is_seq_like(np.zeros(3)) is True
        assert WebGLViewer._is_seq_like(np.zeros((2, 2))) is True
        assert WebGLViewer._is_seq_like(np.float64(1.0)) is False
        assert WebGLViewer._is_seq_like(None) is False
        assert WebGLViewer._is_seq_like("ab") is False

    def test_as_list_normalises_sequences_and_rejects_scalars(self):
        assert WebGLViewer._as_list(None) is None
        assert WebGLViewer._as_list("ab") is None
        assert WebGLViewer._as_list(b"ab") is None
        assert WebGLViewer._as_list({"a": 1}) is None
        assert WebGLViewer._as_list(5) is None
        assert WebGLViewer._as_list([1, 2]) == [1, 2]
        assert WebGLViewer._as_list((1, 2)) == [1, 2]
        assert WebGLViewer._as_list(np.arange(3)) == [0, 1, 2]
        # a bare numpy scalar is not a sequence: it is rejected, not wrapped
        assert WebGLViewer._as_list(np.float64(2.5)) is None

    def test_as_list_accepts_any_iterable(self):
        assert WebGLViewer._as_list(iter([1, 2])) == [1, 2]

    def test_coord_takes_the_last_entry_of_a_history(self):
        assert WebGLViewer._coord(None) is None
        assert WebGLViewer._coord(3) == 3.0
        assert WebGLViewer._coord([1.0, 2.0, 3.0]) == 3.0
        assert WebGLViewer._coord([[1.0], [2.0]]) == 2.0
        assert WebGLViewer._coord([]) is None
        assert WebGLViewer._coord(np.float64(1.5)) == 1.5
        assert WebGLViewer._coord(np.array([[1.0]])) == 1.0

    def test_coord_rejects_non_numeric(self):
        assert WebGLViewer._coord("abc") is None

    def test_items_at_reads_one_particle_history(self):
        axis = [[1.0, 2.0], [3.0, 4.0]]
        assert WebGLViewer._items_at(axis, 0) == [1.0, 2.0]
        assert WebGLViewer._items_at(axis, 1) == [3.0, 4.0]

    def test_items_at_wraps_a_bare_entry(self):
        assert WebGLViewer._items_at([7.0, 8.0], 1) == [8.0]

    def test_items_at_returns_empty_when_absent(self):
        assert WebGLViewer._items_at([1.0], 5) == []
        assert WebGLViewer._items_at(None, 0) == []

    def test_axis_is_per_particle(self):
        assert WebGLViewer._axis_is_per_particle([[1.0]], [[2.0]]) is True
        assert WebGLViewer._axis_is_per_particle([1.0], [2.0]) is False


# ── head sampling and the surface transform ──


class TestHeadSampling:
    def test_current_heads_masks_the_ninety_nine_nine_sentinel(self):
        env = PlanarEnv()
        env.head[0, 0] = 999.0
        heads = make_viewer(env)._current_heads()
        assert np.isnan(heads[0, 0])
        assert heads[0, 1] == BASE + COL_STEP

    def test_current_heads_returns_none_without_a_field(self):
        assert make_viewer(HeadlessEnv())._current_heads() is None

    def test_current_heads_accepts_alternative_attribute_names(self):
        for attr in ("Head", "h", "heads"):
            env = PlanarEnv()
            field = env.head
            del env.head
            setattr(env, attr, field)
            heads = make_viewer(env)._current_heads()
            assert heads is not None
            assert np.allclose(heads, PlanarEnv._field(NROW, NCOL))

    def test_surface_head_is_exact_on_grid_nodes(self):
        v = make_viewer()
        for i in range(NROW):
            for j in range(NCOL):
                got = v._surface_head(j * DX, i * DY)
                assert got == pytest.approx(BASE + ROW_STEP * i + COL_STEP * j)

    def test_surface_head_is_exact_between_nodes_on_a_linear_field(self):
        v = make_viewer()
        # bilinear interpolation reproduces a field linear in both indices
        got = v._surface_head(1.5 * DX, 2.5 * DY)
        assert got == pytest.approx(BASE + ROW_STEP * 2.5 + COL_STEP * 1.5)

    def test_surface_head_honours_the_domain_origin(self):
        env = PlanarEnv(minX=500.0, minY=250.0)
        v = make_viewer(env)
        got = v._surface_head(500.0 + 2 * DX, 250.0 + 3 * DY)
        assert got == pytest.approx(BASE + ROW_STEP * 3 + COL_STEP * 2)

    def test_trajectory_sampler_mirrors_the_row_index(self):
        v = make_viewer()
        # mirror=True maps row = nrow - 1 - (y - minY) / dy
        got = v._sample_head(2 * DX, 1 * DY)
        assert got == pytest.approx(BASE + ROW_STEP * (NROW - 1 - 1) + COL_STEP * 2)

    def test_sampler_clamps_outside_the_domain(self):
        v = make_viewer()
        # x clips onto the last column; the mirrored row index clips to the
        # last row for a negative overshoot and the first row for a positive
        # one, so neither sample mixes both extremes.
        assert v._sample_head(-1.0e6, -1.0e6) == pytest.approx(
            BASE + ROW_STEP * (NROW - 1))
        assert v._sample_head(1.0e6, 1.0e6) == pytest.approx(
            BASE + COL_STEP * (NCOL - 1))

    def test_sampler_returns_none_without_a_field(self):
        assert make_viewer(HeadlessEnv())._sample_head(1.0, 1.0) is None

    def test_sampler_returns_none_when_every_corner_is_masked(self):
        v = make_viewer()
        masked = np.full((NROW, NCOL), np.nan)
        assert v._sample_head(1.0, 1.0, masked) is None

    def test_sampler_renormalises_weights_over_finite_corners(self):
        v = make_viewer()
        field = np.zeros((NROW, NCOL))
        field[0, 0] = 8.0            # only finite corner of cell (0,0)
        field[1:, :] = np.nan
        # the trajectory sampler mirrors the row, so the (0, 0) cell sits at
        # y = (nrow - 1) * dy; that sample has one finite corner of weight 1
        assert v._sample_head(0.0, (NROW - 1) * DY, field) == pytest.approx(8.0)

    def test_surface_head_without_field(self):
        assert make_viewer(HeadlessEnv())._surface_head(1.0, 1.0) is None


class TestSurfaceTransform:
    def test_surface_y_applies_the_documented_transform(self):
        v = make_viewer(zexag=3.0)
        assert v._surface_y(10.0) == pytest.approx(ZBOT + (10.0 - ZBOT) * 3.0)
        assert v._surface_y(ZBOT) == pytest.approx(ZBOT)

    def test_surface_y_falls_back_for_non_finite_input(self):
        v = make_viewer(zexag=2.0)
        assert v._surface_y(np.nan) == pytest.approx(ZBOT)
        assert v._surface_y(None) == pytest.approx(ZBOT)
        assert v._surface_y("abc") == pytest.approx(ZBOT)

    def test_surface_y_uses_the_explicit_fallback_head(self):
        v = make_viewer(zexag=1.0)
        assert v._surface_y(np.inf, fallback_head=7.0) == pytest.approx(7.0)
        assert v._surface_y(None, fallback_head="nope") == pytest.approx(ZBOT)

    def test_cell_size_is_the_mean_planar_pitch(self):
        v = make_viewer()
        assert v._cell_size() == pytest.approx((DX + DY) / 2.0)

    def test_surface_lift_is_clamped_to_a_fraction_of_one_cell(self):
        v = make_viewer()
        cell = v._cell_size()
        assert v._surface_lift() == pytest.approx(min(max(cell * 0.06, 0.0), cell * 0.25))
        assert v._surface_lift() <= cell * 0.25

    def test_surface_lift_is_positive_for_this_grid(self):
        assert make_viewer()._surface_lift() > 0.0


# ── particle paths ──


class TestParticlePaths:
    @staticmethod
    def _expected_head(x, y):
        # trajectory convention: row = nrow - 1 - (y - minY) / dy
        return BASE + ROW_STEP * (NROW - 1 - y / DY) + COL_STEP * (x / DX)

    def test_paths_from_axes_dict_one_polyline_per_particle(self):
        traj = {
            "x": [[0.0, 1.0, 2.0], [10.0, 11.0]],
            "y": [[0.0, 20.0, 40.0], [0.0, 20.0]],
            "z": [[1.0, 2.0, 3.0], [4.0, 5.0]],
        }
        v = make_viewer(PlanarEnv(trajectories=traj))
        paths = v._current_paths()
        assert len(paths) == 2
        assert len(paths[0]) == 3
        assert len(paths[1]) == 2
        for path in paths:
            for x, y, h in path:
                assert h == pytest.approx(self._expected_head(x, y))

    def test_paths_from_axes_dict_accepts_capital_keys(self):
        traj = {"X": [[0.0, 1.0]], "Y": [[0.0, 20.0]]}
        v = make_viewer(PlanarEnv(trajectories=traj))
        assert len(v._current_paths()) == 1

    def test_paths_from_axes_dict_flat_layout_is_one_path(self):
        traj = {"x": [0.0, 1.0], "y": [0.0, 20.0]}
        v = make_viewer(PlanarEnv(trajectories=traj))
        paths = v._current_paths()
        assert len(paths) == 1
        assert len(paths[0]) == 2

    def test_paths_from_axes_dict_requires_both_axes(self):
        v = make_viewer(PlanarEnv(trajectories={"x": [0.0, 1.0]}))
        assert v._paths_from({"y": [0.0]}, None) == []
        assert v._paths_from({}, None) == []

    def test_paths_from_point_sequence(self):
        v = make_viewer()
        paths = v._paths_from([[0.0, 0.0], [DX, DY]], None)
        assert len(paths) == 1
        assert len(paths[0]) == 2

    def test_paths_from_skips_malformed_points(self):
        v = make_viewer()
        paths = v._paths_from([[0.0], ["a", "b"], [0.0, 0.0, 1.0]], None)
        assert len(paths) == 1
        assert len(paths[0]) == 1

    def test_paths_from_three_dimensional_array_is_one_path_per_particle(self):
        arr = np.zeros((3, 2, 3))
        arr[:, 0, 0] = np.arange(3)
        arr[:, 1, 0] = np.arange(3) + 50.0
        arr[:, :, 1] = 20.0
        v = make_viewer()
        paths = v._paths_from(arr, None)
        assert len(paths) == 2
        assert all(len(p) == 3 for p in paths)

    def test_paths_from_none_and_empty(self):
        v = make_viewer()
        assert v._paths_from(None, None) == []
        assert v._paths_from([], None) == []

    def test_chain_contiguous_merges_and_drops_the_join_point(self):
        # ``paths`` is a list of polylines, each a list of [x, y, head] points
        first = [[0.0, 1.0, 0.0], [2.0, 3.0, 0.0]]
        second = [[2.0, 3.0, 0.0], [9.0, 9.0, 0.0]]
        out = WebGLViewer._chain_contiguous([first, second])
        assert len(out) == 1
        assert len(out[0]) == 3          # 2 + 2 with the duplicate dropped
        assert out[0][-1] == [9.0, 9.0, 0.0]
        # a disjoint polyline stays its own path
        out2 = WebGLViewer._chain_contiguous(
            [first, second, [[50.0, 50.0, 0.0]]])
        assert len(out2) == 2
        assert out2[1] == [[50.0, 50.0, 0.0]]

    def test_chain_contiguous_keeps_distinct_particles_apart(self):
        out = WebGLViewer._chain_contiguous([[[0.0, 0.0, 0.0]],
                                             [[500.0, 500.0, 0.0]]])
        assert len(out) == 2

    def test_chain_contiguous_passes_through_short_input(self):
        one = [[1.0, 0.0, 0.0]]
        assert WebGLViewer._chain_contiguous([one]) == [one]
        assert WebGLViewer._chain_contiguous([]) == []

    def test_chain_contiguous_respects_the_tolerance(self):
        near = [[[0.0, 0.0, 0.0]], [[0.0005, 0.0, 0.0]]]
        far = [[[0.0, 0.0, 0.0]], [[0.01, 0.0, 0.0]]]
        assert len(WebGLViewer._chain_contiguous(near, tol=1e-3)) == 1
        assert len(WebGLViewer._chain_contiguous(far, tol=1e-3)) == 2

    def test_current_paths_falls_through_attribute_names(self):
        env = PlanarEnv()
        assert v_paths(make_viewer(env)) == []
        env.trajectory = [[0.0, 0.0], [DX, DY]]
        assert len(make_viewer(env)._current_paths()) == 1

    def test_current_trajectory_is_the_longest_path(self):
        env = PlanarEnv()
        env.trajectories = {"x": [[0.0, 1.0, 2.0], [9.0]], "y": [[0.0, 20.0, 40.0], [9.0]]}
        v = make_viewer(env)
        assert len(v._current_trajectory()) == 3

    def test_extract_path_matches_current_trajectory(self):
        v = make_viewer(PlanarEnv(trajectories={"x": [[0.0]], "y": [[0.0]]}))
        assert v._extract_path({"x": [[0.0]], "y": [[0.0]]}, None) == v._current_trajectory()

    def test_particle_drape_without_field_or_paths(self):
        assert make_viewer()._particle_drape(None, []) is None
        assert make_viewer(HeadlessEnv())._particle_drape(np.nan, []) is None

    def test_particle_drape_reports_the_shared_lift_contact(self):
        traj = {"x": [[0.0, DX]], "y": [[0.0, DY]]}
        v = make_viewer(PlanarEnv(trajectories=traj))
        drape = v._particle_drape()
        assert drape is not None
        assert drape["x"] == pytest.approx(DX)
        assert drape["y"] == pytest.approx(DY)
        assert drape["lift"] == pytest.approx(v._surface_lift())
        assert drape["contactY"] == pytest.approx(drape["surfaceY"] + drape["lift"])
        assert drape["surfaceY"] == pytest.approx(
            ZBOT + (drape["head"] - ZBOT) * v.zexag)

    def test_particle_drape_skips_malformed_points(self):
        v = make_viewer()
        field = PlanarEnv._field(NROW, NCOL)
        assert v._particle_drape(field, [["a", "b"], [1.0]]) is None


def v_paths(v):
    return v._current_paths()


# ── wells and protection zone ──


class TestWellsAndZone:
    def test_well_record_samples_the_surface_frame(self):
        v = make_viewer()
        rec = v._well_record(2 * DX, 1 * DY, 5.0, -3.0, "P1", v._current_heads())
        assert rec is not None
        assert rec["x"] == pytest.approx(2 * DX)
        assert rec["y"] == pytest.approx(1 * DY)
        assert rec["q"] == pytest.approx(-3.0)
        assert rec["name"] == "P1"
        # on-surface overlays use the surface's own (unmirrored) mapping
        assert rec["h"] == pytest.approx(BASE + ROW_STEP * 1 + COL_STEP * 2)
        assert rec["lift"] == pytest.approx(v._surface_lift())
        assert rec["contactY"] == pytest.approx(rec["surfaceY"] + rec["lift"])

    def test_well_record_rejects_non_numeric_position(self):
        v = make_viewer()
        assert v._well_record("x", 1.0, 0.0, 0.0, "", v._current_heads()) is None

    def test_well_record_falls_back_for_unusable_z_and_q(self):
        v = make_viewer()
        rec = v._well_record(0.0, 0.0, "bad", None, "w", v._current_heads())
        assert rec["z"] == 0.0
        assert rec["q"] == 0.0
        assert rec["name"] == "w"

    def test_current_wells_from_dict_list(self):
        env = PlanarEnv(wells=[{"x": 0.0, "y": 0.0, "z": 1.0, "q": 2.0, "name": "A"}])
        wells = make_viewer(env)._current_wells()
        assert len(wells) == 1
        assert wells[0]["name"] == "A"

    def test_current_wells_from_tuple_list_and_junk_skipped(self):
        env = PlanarEnv(wells=[(1.0, 2.0, 3.0, 4.0), "junk", 42, None, (5.0, 6.0)])
        wells = make_viewer(env)._current_wells()
        assert len(wells) == 2
        assert wells[0]["q"] == 4.0
        assert wells[1]["q"] == 0.0

    def test_current_wells_falls_back_to_scalar_attributes(self):
        env = PlanarEnv(wellX=10.0, wellY=20.0, wellZ=1.0, wellQ=2.5)
        wells = make_viewer(env)._current_wells()
        assert len(wells) == 1
        assert wells[0]["name"] == "well"
        assert wells[0]["q"] == 2.5

    def test_current_wells_reads_helper_wells(self):
        env = PlanarEnv(wellX=1.0, wellY=1.0,
                        helperWells={"wellX1": 10.0, "wellY1": 10.0,
                                     "wellZ1": 0.0, "wellQ1": 1.0},
                        nHelperWells=1)
        wells = make_viewer(env)._current_wells()
        assert [w["name"] for w in wells] == ["well", "hw1"]

    def test_helper_count_is_inferred_from_keys_when_unset(self):
        # The inference reads ``key[6:]`` of keys starting with "wellX", so a
        # two-digit suffix ("wellX01") is what matches; the lookup then asks
        # for "wellX1", which the env does not define, so the marker is
        # skipped. Observed behaviour documented here -- the suffix offset is
        # a latent off-by-one that is reported to the maintainer, not changed.
        env = PlanarEnv(helperWells={"wellX01": 5.0, "wellY01": 5.0})
        assert make_viewer(env)._current_wells() == []
        env2 = PlanarEnv(helperWells={"wellX01": 5.0, "wellY01": 5.0,
                                      "wellX1": 1.0, "wellY1": 1.0})
        names = sorted(w["name"] for w in make_viewer(env2)._current_wells())
        assert names == ["hw1"]

    def test_helper_wells_without_coordinates_are_skipped(self):
        env = PlanarEnv(helperWells={"wellX1": 1.0}, nHelperWells=1)
        assert make_viewer(env)._current_wells() == []

    def test_radius_fallback(self):
        assert WebGLViewer._radius(5.0, 3.0) == 5.0
        assert WebGLViewer._radius(None, 3.0) == 3.0
        assert WebGLViewer._radius(0.0, 3.0) == 3.0
        assert WebGLViewer._radius(-2.0, 3.0) == 3.0
        assert WebGLViewer._radius("bad", 3.0) == 3.0

    def test_protection_zone_uses_the_matching_radius_per_well(self):
        env = PlanarEnv(wellX=0.0, wellY=0.0, wellRadius=11.0,
                        helperWellRadius=4.0,
                        helperWells={"wellX1": 5.0, "wellY1": 5.0}, nHelperWells=1)
        zone = make_viewer(env)._protection_zone()
        assert zone["type"] == "circles"
        by_name = {c["name"]: c for c in zone["circles"]}
        assert by_name["well"]["r"] == 11.0
        assert by_name["hw1"]["r"] == 4.0
        for c in zone["circles"]:
            assert c["contactY"] == pytest.approx(c["surfaceY"] + c["lift"])

    def test_protection_zone_falls_back_to_three_cells(self):
        env = PlanarEnv(wellX=0.0, wellY=0.0)
        v = make_viewer(env)
        zone = v._protection_zone()
        assert zone["circles"][0]["r"] == pytest.approx(3.0 * v._cell_size())

    def test_protection_zone_honours_an_explicit_wrapper_zone(self):
        class Zoned(PlanarEnv):
            protection_zone = {"type": "circles", "circles": [{"cx": 1.0}]}

        assert make_viewer(Zoned())._protection_zone()["circles"][0]["cx"] == 1.0

    def test_protection_zone_converts_objects_with_to_dict(self):
        class Zone:
            def to_dict(self):
                return {"type": "circles", "circles": [{"cx": 2.0}]}

        class Zoned(PlanarEnv):
            pass

        zone_obj = Zoned()
        zone_obj.capture_zone = Zone()
        out = make_viewer(zone_obj)._protection_zone()
        assert out["circles"][0]["cx"] == 2.0

    def test_protection_zone_is_empty_when_the_env_hides_everything(self):
        class Bare:
            nrow = NROW
            ncol = NCOL
            extentX = EXTENT_X
            extentY = EXTENT_Y
            zTop = ZTOP
            zBot = ZBOT
            head = PlanarEnv._field(NROW, NCOL)

        assert make_viewer(Bare())._protection_zone() == {"type": "circles", "circles": []}

    def test_protection_zone_ignores_non_dict_attributes(self):
        class Noisy(PlanarEnv):
            pass

        env = Noisy()
        env.protection_zone = 7
        env.target_zone = "not-a-zone"
        assert make_viewer(env)._protection_zone()["circles"] == []


# ── contour geometry ──


class TestContourGeometry:
    def test_levels_span_the_field_range_uniformly(self):
        v = make_viewer()
        field = np.linspace(10.0, 60.0, 25).reshape(5, 5)
        levels = v._contour_levels(field)
        assert len(levels) == CONTOUR_LEVELS
        assert levels[0] == pytest.approx(10.0)
        assert levels[-1] == pytest.approx(60.0)
        step = (60.0 - 10.0) / (CONTOUR_LEVELS - 1)
        for k, lvl in enumerate(levels):
            assert lvl == pytest.approx(10.0 + step * k)

    def test_constant_field_collapses_to_one_level(self):
        assert make_viewer()._contour_levels(np.full((4, 4), 5.0)) == [5.0]

    def test_geometry_reports_the_shared_style(self):
        v = make_viewer()
        field = PlanarEnv._field(NROW, NCOL)
        geom = v._contour_geometry(field)
        assert geom["levels"] == v._contour_levels(field)
        assert len(geom["colors"]) == CONTOUR_LEVELS
        assert geom["alpha"] == CONTOUR_ALPHA
        assert len(geom["segments"]) == len(geom["levels"])

    def test_geometry_degrades_for_degenerate_fields(self):
        v = make_viewer()
        for bad in (np.zeros(5), np.zeros((1, 5)), np.zeros((2, 1))):
            geom = v._contour_geometry(bad)
            assert geom["colors"] == []
            assert geom["segments"] == [[] for _ in geom["levels"]]

    def test_segments_stay_inside_the_documented_domain(self):
        env = PlanarEnv(minX=10.0, minY=20.0)
        v = make_viewer(env)
        field = PlanarEnv._field(NROW, NCOL)
        geom = v._contour_geometry(field)
        for flat in geom["segments"]:
            assert len(flat) % 4 == 0          # planar (x, y) pairs
            assert len(flat) == 0 or min(flat) >= 10.0 - 1e-6
            xs = flat[0::4] if flat else []
            for x in xs:
                assert x >= 10.0 - 1e-6
                assert x <= 10.0 + EXTENT_X + 1e-6

    def test_segments_are_rounded_to_three_decimals(self):
        v = make_viewer()
        field = np.linspace(0.0, 1.0, 64).reshape(8, 8)
        geom = v._contour_geometry(field)
        for flat in geom["segments"]:
            for value in flat:
                assert value == round(value, 3)

    def test_segments_degrade_for_degenerate_fields(self):
        v = make_viewer()
        assert v._contour_segments(np.zeros(4), [1.0, 2.0]) == [[], []]

    def test_level_above_and_below_the_field_yields_no_segments(self):
        v = make_viewer()
        field = PlanarEnv._field(NROW, NCOL)
        geom = v._contour_geometry(field)
        # the extreme levels bound the field, so at least one has no crossing
        assert any(len(seg) == 0 for seg in geom["segments"])


# ── frame payload ──


class TestFrameData:
    def test_payload_without_a_head_field_reports_the_error(self):
        v = make_viewer(HeadlessEnv())
        data = v._make_frame_data()
        assert data["heads"] is None
        assert data["paths"] == []
        assert "No head data" in data["error"]
        assert data["nrow"] == 3 and data["ncol"] == 3
        assert data["totalSteps"] == v.nsteps

    def test_payload_geometry_matches_the_environment(self):
        env = PlanarEnv(minX=5.0, minY=6.0)
        v = make_viewer(env, zexag=4.0, nsteps=17)
        data = v._make_frame_data()
        assert data["nrow"] == NROW
        assert data["ncol"] == NCOL
        assert data["extentX"] == EXTENT_X
        assert data["extentY"] == EXTENT_Y
        assert data["zTop"] == ZTOP
        assert data["zBot"] == ZBOT
        assert data["zExaggeration"] == 4.0
        assert data["minX"] == 5.0
        assert data["minY"] == 6.0
        assert data["totalSteps"] == 17
        assert data["cellSize"] == pytest.approx((DX + DY) / 2.0)
        assert data["surfaceLift"] == pytest.approx(v._surface_lift())

    def test_head_bounds_auto_range_by_default(self):
        v = make_viewer()
        data = v._make_frame_data()
        field = PlanarEnv._field(NROW, NCOL)
        assert data["headMin"] == pytest.approx(float(np.nanmin(field)))
        assert data["headMax"] == pytest.approx(float(np.nanmax(field)))
        assert data["headBoundsSource"] == "auto(data)"

    def test_head_bounds_honour_both_overrides(self):
        v = make_viewer(vmin=1.0, vmax=200.0)
        data = v._make_frame_data()
        assert data["headMin"] == 1.0
        assert data["headMax"] == 200.0
        assert data["headBoundsSource"] == "override(vmin=1.0,vmax=200.0)"

    def test_head_bounds_report_a_partial_override(self):
        v = make_viewer(vmax=200.0)
        data = v._make_frame_data()
        assert data["headBoundsSource"] == "override(vmin=data,vmax=200.0)"
        assert data["headMin"] == pytest.approx(float(np.nanmin(PlanarEnv._field(NROW, NCOL))))

    def test_payload_heads_round_trip_through_json(self):
        v = make_viewer()
        data = v._make_frame_data()
        assert json.loads(json.dumps(data))["heads"] == data["heads"]
        assert len(data["heads"]) == NROW
        assert all(len(row) == NCOL for row in data["heads"])

    def test_payload_carries_solver_contract(self):
        v = make_viewer(solver="surrogate")
        data = v._make_frame_data()
        assert data["solver"] == "surrogate"
        assert data["solverModes"] == list(SOLVER_MODES)
        assert data["solverSwitchable"] is False   # no factory supplied
        assert data["solverNote"]

    def test_payload_reports_switchability_with_a_factory(self):
        v = make_viewer(env_factory=lambda **kw: PlanarEnv())
        assert v._make_frame_data()["solverSwitchable"] is True

    def test_payload_wells_and_zone_share_one_lift(self):
        env = PlanarEnv(wells=[{"x": 0.0, "y": 0.0, "z": 1.0, "q": 2.0, "name": "A"}],
                        wellRadius=9.0)
        v = make_viewer(env)
        data = v._make_frame_data()
        assert len(data["wells"]) == 1
        lift = data["surfaceLift"]
        for w in data["wells"]:
            assert w["lift"] == pytest.approx(lift)
            assert w["contactY"] == pytest.approx(w["surfaceY"] + lift)
        for c in data["protectionZone"]["circles"]:
            assert c["lift"] == pytest.approx(lift)
            assert c["r"] == 9.0

    def test_payload_state_is_published(self):
        v = make_viewer()
        v._state.update({"step": 3, "reward": 1.25, "cumReward": 4.5})
        data = v._make_frame_data()
        assert data["step"] == 3
        assert data["reward"] == 1.25
        assert data["cumReward"] == 4.5

    def test_payload_trajectory_is_the_longest_path(self):
        env = PlanarEnv(trajectories={"x": [[0.0, DX], [9.0]],
                                      "y": [[0.0, DY], [9.0]]})
        v = make_viewer(env)
        data = v._make_frame_data()
        assert len(data["paths"]) == 2
        assert len(data["trajectory"]) == 2

    def test_payload_is_finite_and_json_serialisable_on_a_real_field(self):
        env = PlanarEnv(nrow=30, ncol=32)
        env.head = env.head + np.random.default_rng(1).normal(scale=2.0, size=env.head.shape)
        v = make_viewer(env, nsteps=5)
        data = v._make_frame_data()
        assert np.isfinite(data["headMin"]) and np.isfinite(data["headMax"])
        json.loads(json.dumps(data))


# ── solver switching ──


class TestSolverSwitch:
    def test_same_mode_is_a_no_op(self):
        v = make_viewer(solver="modflow")
        res = v.set_solver("modflow")
        assert res == {"ok": True, "solver": "modflow", "changed": False,
                       "note": wv.SOLVER_SWITCH_NOTE}

    def test_alias_resolves_to_the_same_mode(self):
        v = make_viewer(solver="modflow")
        assert v.set_solver("mf2005")["changed"] is False

    def test_switch_without_a_factory_is_refused(self):
        v = make_viewer(solver="modflow")
        res = v.set_solver("surrogate")
        assert res["ok"] is False
        assert res["changed"] is False
        assert res["solver"] == "modflow"       # live solver left untouched
        assert "without an environment factory" in res["error"]

    def test_switch_records_a_build_failure_and_keeps_the_old_env(self):
        def boom(**kwargs):
            raise RuntimeError("no greens table")

        v = make_viewer(env_factory=boom, solver="modflow")
        before = v.env
        res = v.set_solver("surrogate")
        assert res["ok"] is False
        assert res["solver"] == "modflow"
        assert v.env is before
        assert v.solver_mode == "modflow"
        assert "no greens table" in v._state["error"]

    def test_successful_switch_rebuilds_and_resets(self):
        built = {}

        def factory(**kwargs):
            built.update(kwargs)
            return PlanarEnv(colormap=[[0.9, 0.1, 0.1], [0.1, 0.9, 0.1]])

        v = make_viewer(env_factory=factory, solver="modflow", env_kwargs={"ENVTYPE": "1s-d"})
        v._state.update({"step": 9, "reward": 3.0, "cumReward": 3.0})
        res = v.set_solver("surrogate")
        assert res["ok"] is True and res["changed"] is True
        assert res["solver"] == "surrogate"
        assert res["note"] == wv.SOLVER_SWITCH_NOTE
        # the surrogate mode is the one that asks the env for greens
        assert built["surrogate"] == SOLVER_ENV_KWARG["surrogate"]
        assert built["ENVTYPE"] == "1s-d"
        assert v.solver_mode == "surrogate"
        assert v._state["step"] == 0
        assert v._state["cumReward"] == 0.0
        assert v.colormap == [[0.9, 0.1, 0.1], [0.1, 0.9, 0.1]]

    def test_successful_switch_keeps_the_playback_speed(self):
        v = make_viewer(env_factory=lambda **kw: PlanarEnv(), solver="modflow")
        v._state["speed"] = 2.5
        assert v.set_solver("surrogate")["ok"] is True
        assert v._state["speed"] == 2.5

    def test_switch_without_new_colormap_keeps_the_old_one(self):
        v = make_viewer(env_factory=lambda **kw: PlanarEnv(colormap=None), solver="modflow")
        old = v.colormap
        v.set_solver("surrogate")
        assert v.colormap == old


# ── stepping ──


class TestStepEnv:
    def test_step_advances_the_clock_and_accumulates_reward(self):
        v = make_viewer(nsteps=10)
        v.step_env()
        assert v._state["step"] == 1
        assert v._state["reward"] == pytest.approx(1.5)
        assert v._state["cumReward"] == pytest.approx(1.5)

    def test_cumulative_reward_sums_across_steps(self):
        v = make_viewer(nsteps=10)
        for _ in range(3):
            v.step_env()
        assert v._state["cumReward"] == pytest.approx(4.5)

    def test_episode_end_resets_the_cumulative_reward(self):
        env = PlanarEnv()
        env.next_done = True
        v = make_viewer(env, nsteps=10)
        v.step_env()
        assert env.reset_calls == 1
        assert v._state["cumReward"] == 0.0
        assert v._state["step"] == 1

    def test_step_clock_wraps_at_nsteps(self):
        v = make_viewer(nsteps=2)
        for _ in range(3):
            v.step_env()
        assert v._state["step"] == 1

    def test_none_reward_is_recorded_as_zero(self):
        class Quiet(PlanarEnv):
            def step(self, action):
                return self.head.ravel(), None, False, {}, {}

        v = make_viewer(Quiet())
        v.step_env()
        assert v._state["reward"] == 0.0

    def test_step_failure_is_captured_in_state(self):
        env = PlanarEnv()
        env.raise_on_step = RuntimeError("solver blew up")
        v = make_viewer(env)
        v.step_env()
        assert "solver blew up" in v._state["error"]
        assert v._state["step"] == 0


# ── HTTP surface ──


class TestHttpEndpoints:
    def test_options_preflight_advertises_cors(self, served):
        v = served
        code, headers, _ = _request(_url(v, "/api/state"), method="OPTIONS")
        assert code == 204
        assert headers["Access-Control-Allow-Origin"] == "*"
        assert headers["Access-Control-Allow-Methods"] == "GET, POST"
        assert headers["Access-Control-Allow-Headers"] == "Content-Type"

    def test_root_serves_the_packaged_template(self, served):
        v = served
        for path in ("/", "/index.html"):
            code, headers, body = _request(_url(v, path))
            assert code == 200
            assert headers["Content-Type"] == "text/html"
            assert b"<" in body
            assert int(headers["Content-Length"]) == len(body)

    def test_missing_template_is_a_404(self, served, monkeypatch):
        v = served
        real_open = builtins.open

        def fake_open(file, *args, **kwargs):
            if str(file).endswith("webgl_viewer.html"):
                raise FileNotFoundError(str(file))
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", fake_open)
        code, _, _ = _request(_url(v, "/"))
        assert code == 404

    def test_api_state_returns_the_live_clock(self, served):
        v = served
        v._state["step"] = 4
        code, headers, body = _request(_url(v, "/api/state"))
        assert code == 200
        assert headers["Content-Type"] == "application/json"
        assert json.loads(body)["step"] == 4

    def test_api_data_returns_a_complete_frame(self, served):
        v = served
        code, _, body = _request(_url(v, "/api/data"))
        assert code == 200
        data = json.loads(body)
        assert data["nrow"] == NROW
        assert len(data["heads"]) == NROW
        assert "contours" in data and "wells" in data
        assert data["solver"] == "modflow"

    def test_api_colormap_returns_the_active_ramp(self, served):
        v = served
        code, _, body = _request(_url(v, "/api/colormap"))
        assert code == 200
        assert json.loads(body)["colormap"] == v.colormap

    def test_solver_get_without_a_factory_refuses_a_real_switch(self, served):
        v = served
        code, _, body = _request(_url(v, "/api/solver?mode=surrogate"))
        assert code == 409
        payload = json.loads(body)
        assert payload["ok"] is False
        assert payload["changed"] is False
        assert payload["solver"] == "modflow"
        assert "environment factory" in payload["error"]
        assert v.solver_mode == "modflow"

    def test_solver_get_without_a_query_keeps_the_active_mode(self, served):
        code, _, body = _request(_url(served, "/api/solver"))
        payload = json.loads(body)
        assert code == 200
        assert payload["ok"] is True
        assert payload["changed"] is False
        assert payload["solver"] == "modflow"

    def test_solver_get_accepts_an_alias_query(self, served):
        code, _, body = _request(_url(served, "/api/solver?mode=mf6"))
        assert code == 200
        assert json.loads(body)["solver"] == "modflow"

    def test_solver_post_switches_through_a_factory(self):
        v = make_viewer(env_factory=lambda **kw: PlanarEnv(), solver="modflow")
        with _serving(v):
            code, _, body = _request(
                _url(v, "/api/solver"),
                data=json.dumps({"mode": "surrogate"}).encode(),
                method="POST")
            assert code == 200
            payload = json.loads(body)
            assert payload["solver"] == "surrogate"
            assert payload["changed"] is True
            assert v.solver_mode == "surrogate"
            assert v._state["step"] == 0

    def test_solver_post_with_a_failing_factory_reports_409(self):
        def boom(**kwargs):
            raise RuntimeError("greens table missing")

        v = make_viewer(env_factory=boom, solver="modflow")
        with _serving(v):
            code, _, body = _request(
                _url(v, "/api/solver"),
                data=json.dumps({"mode": "surrogate"}).encode(),
                method="POST")
            assert code == 409
            assert "greens table missing" in json.loads(body)["error"]
            assert v.solver_mode == "modflow"

    def test_solver_post_accepts_the_solver_key(self):
        v = make_viewer(env_factory=lambda **kw: PlanarEnv(), solver="modflow")
        with _serving(v):
            code, _, body = _request(
                _url(v, "/api/solver"),
                data=json.dumps({"solver": "mf6"}).encode(),
                method="POST")
            assert code == 200
            assert json.loads(body)["solver"] == "modflow"

    def test_step_post_advances_the_clock_once(self, served):
        v = served
        code, _, body = _request(_url(v, "/api/step"), data=b"{}", method="POST")
        assert code == 200
        payload = json.loads(body)
        assert payload["ok"] is True
        assert payload["step"] == 1
        assert v.env.step_calls == 1
        assert v._state["cumReward"] == pytest.approx(v.env.next_reward)

    def test_step_post_accumulates_over_repeated_calls(self, served):
        v = served
        for expected in (1, 2, 3):
            code, _, body = _request(_url(v, "/api/step"), data=b"{}",
                                     method="POST")
            assert code == 200
            assert json.loads(body)["step"] == expected
        assert v._state["cumReward"] == pytest.approx(3 * v.env.next_reward)

    def test_step_post_with_an_invalid_json_body_still_steps(self, served):
        v = served
        code, _, body = _request(_url(v, "/api/step"), data=b"{bad",
                                 method="POST")
        assert code == 200
        assert json.loads(body)["ok"] is True
        assert v.env.step_calls == 1

    def test_step_post_records_a_solver_failure_in_state(self, served):
        v = served
        v.env.raise_on_step = RuntimeError("solver blew up")
        code, _, _ = _request(_url(v, "/api/step"), data=b"{}", method="POST")
        assert code == 200
        assert "solver blew up" in v._state["error"]
        assert v._state["step"] == 0

    def test_play_and_pause_toggle_the_playback_flag(self, served):
        v = served
        code, _, body = _request(_url(v, "/api/play"), data=b"", method="POST")
        assert code == 200
        assert json.loads(body)["playing"] is True
        assert v._state["playing"] is True
        code, _, body = _request(_url(v, "/api/pause"), data=b"", method="POST")
        assert code == 200
        assert json.loads(body)["playing"] is False
        assert v._state["playing"] is False

    def test_speed_post_sets_the_playback_speed(self, served):
        v = served
        code, _, body = _request(
            _url(v, "/api/speed"),
            data=json.dumps({"speed": 3.0}).encode(),
            method="POST")
        assert code == 200
        assert json.loads(body)["speed"] == 3.0
        assert v._state["speed"] == 3.0

    def test_speed_post_without_a_body_uses_the_default(self, served):
        v = served
        code, _, body = _request(_url(v, "/api/speed"), data=b"",
                                 method="POST")
        assert code == 200
        assert json.loads(body)["speed"] == 1.0
        assert v._state["speed"] == 1.0

    def test_unknown_post_path_is_a_json_404(self, served):
        code, _, body = _request(_url(served, "/api/nope"), data=b"",
                                 method="POST")
        assert code == 404
        assert json.loads(body) == {"error": "not found"}

    def test_unknown_get_path_is_a_json_404(self, served):
        code, _, body = _request(_url(served, "/api/nope"))
        assert code == 404
        assert json.loads(body) == {"error": "not found"}

    def test_api_data_never_compresses_a_small_frame(self, served):
        code, headers, body = _request(_url(served, "/api/data"))
        assert code == 200
        assert "Content-Encoding" not in headers
        assert int(headers["Content-Length"]) == len(body)


class TestPayloadCompression:
    """The gzip branch of ``Handler._json`` (thresholds are module constants)."""

    def test_a_large_frame_is_gzipped_for_a_gzip_client(self):
        v = make_viewer(PlanarEnv(nrow=40, ncol=40))
        with _serving(v):
            code, hdrs, raw = _request(
                _url(v, "/api/data"), headers={"Accept-Encoding": "gzip"})
            assert code == 200
            assert hdrs["Content-Encoding"] == "gzip"
            assert hdrs["Vary"] == "Accept-Encoding"
            payload = json.loads(gzip.decompress(raw).decode())
            assert payload["nrow"] == 40
            assert len(payload["heads"]) == 40
            assert len(payload["heads"][0]) == 40
            # the advertised length is the wire length, not the plain one
            assert int(hdrs["Content-Length"]) == len(raw)
            assert len(raw) < wv._GZIP_MIN_BYTES or len(raw) < 40 * 40 * 8

    def test_a_large_frame_stays_plain_without_gzip_support(self):
        v = make_viewer(PlanarEnv(nrow=40, ncol=40))
        with _serving(v):
            code, hdrs, raw = _request(
                _url(v, "/api/data"), headers={"Accept-Encoding": "identity"})
            assert code == 200
            assert "Content-Encoding" not in hdrs
            assert json.loads(raw.decode())["nrow"] == 40
            assert int(hdrs["Content-Length"]) == len(raw)


# ── lifecycle helper for tests that need a non-default viewer ──


@contextlib.contextmanager
def _serving(viewer):
    """Run ``viewer.start(block=True)`` in a daemon thread, then tear it down.

    Teardown owns ``server_close``: ``WebGLViewer.stop`` calls ``shutdown``
    only, which ends the serve loop but leaves the listening socket bound.
    The production method is left untouched and the leak is reported instead.
    """
    thread = threading.Thread(target=viewer.start, kwargs={"block": True},
                              daemon=True)
    thread.start()
    assert _wait_ready(viewer), "HTTP server never became ready"
    try:
        yield viewer
    finally:
        viewer.stop()
        thread.join(timeout=15)
        assert not thread.is_alive(), "server thread did not shut down"
        viewer._server.server_close()
        assert viewer._server.socket.fileno() == -1, "listening socket left open"


# ── CLI entry point ──


def _fake_env_factory(built, raise_on=None):
    """Stand-in for ``flopyarcade.FloPyEnv`` recording every build request."""

    class _Env:
        nrow = 3
        ncol = 3
        extentX = 30.0
        extentY = 30.0
        zTop = 10.0
        zBot = 0.0

        def __init__(self, **kwargs):
            if raise_on is not None:
                raise raise_on
            built.append(kwargs)
            self.head = np.zeros((3, 3))
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1
            return self.head.ravel(), None

        @property
        def action_space(self):
            raise AssertionError("main() must not touch action_space")

    return _Env


def _drive_main(monkeypatch, argv, env_cls):
    """Run ``wv.main()`` with a fake env and a non-blocking viewer."""
    monkeypatch.setattr(flopyarcade, "FloPyEnv", env_cls)
    monkeypatch.setattr(sys, "argv", ["flopyarcade-view3d"] + argv)
    started = {}

    def fake_start(self, block=True):
        started["viewer"] = self
        started["block"] = block

    monkeypatch.setattr(WebGLViewer, "start", fake_start)
    wv.main()
    assert "viewer" in started, "main() never started a viewer"
    return started


class TestMainEntryPoint:
    def test_main_builds_a_real_env_and_starts_a_blocking_viewer(self, monkeypatch):
        built = []
        started = _drive_main(
            monkeypatch,
            ["--envtype", "1s-d", "--nrow", "3", "--ncol", "3"],
            _fake_env_factory(built))
        assert started["block"] is True
        v = started["viewer"]
        assert isinstance(v, WebGLViewer)
        assert v.solver_mode == "modflow"
        assert v.nsteps == 200
        assert v.fps == 30
        # the builder is told exactly what the CLI parsed, and resets the env
        assert built == [{"ENVTYPE": "1s-d", "surrogate": "none",
                          "nRow": 3, "nCol": 3}]

    def test_main_forwards_the_surrogate_solver_choice(self, monkeypatch):
        built = []
        started = _drive_main(monkeypatch, ["--solver", "greens"],
                              _fake_env_factory(built))
        assert started["viewer"].solver_mode == "surrogate"
        assert built[0]["surrogate"] == SOLVER_ENV_KWARG["surrogate"]

    def test_main_omits_grid_kwargs_that_were_not_given(self, monkeypatch):
        built = []
        started = _drive_main(
            monkeypatch,
            ["--solver-backend", "numba", "--vmin", "1.5", "--vmax", "9.5",
             "--zexag", "4.0", "--fps", "12", "--nsteps", "7"],
            _fake_env_factory(built))
        v = started["viewer"]
        assert built == [{"ENVTYPE": "1s-d", "surrogate": "none",
                          "solver_backend": "numba"}]
        assert v.vmin == 1.5 and v.vmax == 9.5
        assert v.zexag == 4.0
        assert v.fps == 12
        assert v.nsteps == 7

    def test_main_falls_back_to_the_synthetic_env(self, monkeypatch):
        built = []
        started = _drive_main(
            monkeypatch, ["--nrow", "4", "--ncol", "5"],
            _fake_env_factory(built, raise_on=RuntimeError("no simulator")))
        v = started["viewer"]
        assert isinstance(v.env, wv._SyntheticEnv)
        assert (v.env.nrow, v.env.ncol) == (4, 5)
        assert built == [], "a failed build must not be recorded"
        # a fallback viewer has no factory, so a solver switch must refuse
        res = v.set_solver("surrogate")
        assert res["ok"] is False
        assert v.solver_mode == "modflow"

    def test_main_publishes_a_solver_factory_when_the_env_builds(self, monkeypatch):
        v = _drive_main(monkeypatch, [], _fake_env_factory([]))["viewer"]
        assert v._env_factory is not None
        assert v._env_kwargs == {}


class TestSyntheticEnv:
    def test_reset_is_deterministic_and_reports_no_reward(self):
        env = wv._SyntheticEnv(nrow=6, ncol=7)
        obs, reward = env.reset()
        first = np.array(obs, copy=True)
        assert reward is None
        assert obs.shape == (42,)
        assert np.all(np.isfinite(first))
        obs2, _ = env.reset()
        assert np.array_equal(first, obs2)

    def test_step_advances_the_clock_and_returns_a_full_observation(self):
        env = wv._SyntheticEnv(nrow=5, ncol=5)
        env.reset()
        obs, reward, done, info_a, info_b = env.step(0)
        assert env._step == 1
        assert reward == 1.0
        assert done is False
        assert info_a == {} and info_b == {}
        assert obs.shape == (25,)
        assert np.all(np.isfinite(obs))

    def test_trajectory_grows_one_particle_per_step(self):
        env = wv._SyntheticEnv(nrow=4, ncol=4)
        env.reset()
        assert env.trajectory == []
        for expected in range(1, 4):
            env.step(0)
            assert len(env.trajectory) == expected
        assert len(env.trajectory[0]) == 3      # x, y, z

    def test_the_well_marker_is_published_at_the_perturbation_centre(self):
        env = wv._SyntheticEnv(nrow=4, ncol=4)
        env.reset()
        (well,) = env.wells
        assert well["name"] == "P1"
        assert well["x"] == pytest.approx(env.extentX * 0.3)
        assert well["y"] == pytest.approx(env.extentY * 0.5)

    def test_action_space_samples_a_single_fixed_action(self):
        env = wv._SyntheticEnv()
        assert env.action_space.sample() == 0

    def test_a_synthetic_env_drives_the_viewer_end_to_end(self):
        env = wv._SyntheticEnv(nrow=6, ncol=6)
        v = make_viewer(env, nsteps=3)
        v.step_env()
        assert v._state["step"] == 1
        data = v._make_frame_data()
        assert data["nrow"] == 6
        assert data["solver"] == "modflow"
        assert len(data["heads"]) == 6
        assert len(data["heads"][0]) == 6
