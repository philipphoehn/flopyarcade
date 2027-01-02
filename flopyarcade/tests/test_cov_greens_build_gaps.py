"""Behaviour tests for ``flopyarcade/surrogates/greens_build.py`` (roadmap T5).

Why this module needed its own suite
------------------------------------
``greens_build.build_greens_table`` builds a Green's-function table by running
the MODFLOW model once per well position. No test referenced the module, so it
sat at 6% coverage. The module imports ``FloPyEnv`` *inside* the function, which
makes the fake seam a monkeypatch of ``flopyarcade.FloPyEnv`` — no production
change is required to make it testable.

What the assertions are derived from
------------------------------------
A Green's-function table encodes one physical law: **superposition**. The head
field of several wells is the sum of the fields of the individual unit wells.
The fake environment below obeys exactly that law, so every expected value in
this file is computed from the law and from the documented grid bounds — never
recorded from the code under test. Asserting a recorded field would silently
bless whatever the module does today, which is forbidden for golden-adjacent
numerics.

Isolation
---------
* ``build_greens_table`` defaults its output to the package ``data/`` directory.
  Every test passes ``output_dir=tmp_path`` and one test asserts the package
  data directory is untouched, so the 275 MB reference ``.npz`` datasets can
  never be overwritten by a test run.
* Grid sizes are tiny (12x14, 3x3 solve grid) so a full build is 9 fake solves.
* No MODFLOW binary, no solver, no network, no subprocess.
* No golden fixture, snapshot or reference dataset is read or written.
"""

from __future__ import annotations

import sys
from unittest import mock

import numpy as np
import pytest

import flopyarcade
from flopyarcade.surrogates import greens_build

NROW = 12
NCOL = 14
NGRID = 3
WIDTH = 3.0


# ---------------------------------------------------------------------------
# Independent reference: the single-well head field
# ---------------------------------------------------------------------------
def _kernel_field(xs, ys, width=WIDTH):
    """``(nrow, ncol)`` head field produced by a unit well at (x, y).

    ``xs`` are column coordinates, ``ys`` row coordinates. Returns an array of
    shape ``(len(ys), len(xs))``.
    """
    dx = np.asarray(xs, dtype=np.float64)[None, :]
    dy = np.asarray(ys, dtype=np.float64)[:, None]
    return np.exp(-(dx ** 2 + dy ** 2) / (2.0 * width ** 2))


COL_X = np.arange(NCOL, dtype=np.float64)
ROW_Y = np.arange(NROW, dtype=np.float64)


def _expected_field(well_x, well_y, rate):
    """Head field for one well of ``rate`` at (well_x, well_y)."""
    return rate * _kernel_field(COL_X - float(well_x), ROW_Y - float(well_y))


# ---------------------------------------------------------------------------
# Fake environment
# ---------------------------------------------------------------------------
class _FakeLpf:
    def __init__(self, **attrs):
        for key, value in attrs.items():
            setattr(self, key, value)


class _FakeMf:
    def __init__(self, lpf):
        self.lpf = lpf


class FakeGreensEnv:
    """Stand-in whose head field follows linear superposition.

    ``heads = base + sum_i rate_i * kernel(grid - (x_i, y_i))``

    Only the attributes ``greens_build`` actually touches are provided.
    """

    def __init__(
        self,
        nrow=NROW,
        ncol=NCOL,
        n_wells=0,
        main_well=None,
        helper_wells=None,
        heads_ndim=2,
        base=None,
        lpf=None,
        with_update_hooks=True,
    ):
        self.nrow = nrow
        self.ncol = ncol
        self.nHelperWells = n_wells
        self.base = np.zeros((nrow, ncol)) if base is None else np.asarray(base, dtype=np.float64)
        self.heads_ndim = heads_ndim
        self.mf = None if lpf is None else _FakeMf(lpf)
        self.calls = {"run": 0, "cell": 0, "wel": 0}

        if main_well is not None:
            self.wellX, self.wellY, self.wellQ = (float(v) for v in main_well)

        if helper_wells is not None:
            self.helperWells = dict(helper_wells)
        elif n_wells:
            self.helperWells = dict(helper_well_positions(n_wells))
        else:
            self.helperWells = None

        self._with_update_hooks = with_update_hooks
        self.heads = self._render()

    def _update_cell_info(self):
        self.calls["cell"] += 1

    def _update_modflow_wel(self):
        self.calls["wel"] += 1

    def runMODFLOW(self, check=True):  # noqa: N802 - matches the real API
        self.calls["run"] += 1
        self.heads = self._render()

    # -- physics -----------------------------------------------------------
    def _render(self):
        heads = self.base.copy()
        if self.helperWells:
            for i in range(1, int(self.nHelperWells) + 1):
                rate = float(self.helperWells.get(f"wellQ{i}", 0.0))
                if rate:
                    heads += _expected_field(
                        self.helperWells.get(f"wellX{i}", 50.0),
                        self.helperWells.get(f"wellY{i}", 50.0),
                        rate,
                    )
        if hasattr(self, "wellQ") and float(self.wellQ):
            heads += _expected_field(self.wellX, self.wellY, float(self.wellQ))
        if self.heads_ndim == 3:
            return heads[None, :, :]
        return heads


def helper_well_positions(n_wells, with_action_values=True):
    """``helperWells`` dict for ``n_wells`` helper wells, all at zero rate."""
    if not n_wells:
        return None
    wells = {}
    for i in range(1, n_wells + 1):
        wells[f"wellX{i}"] = 50.0
        wells[f"wellY{i}"] = 50.0
        wells[f"wellQ{i}"] = 0.0
        if with_action_values:
            wells[f"actionValueX{i}"] = 50.0
            wells[f"actionValueY{i}"] = 50.0
            wells[f"actionValueQ{i}"] = 0.0
    return wells


@pytest.fixture
def install_fake_env(monkeypatch):
    """Patch ``flopyarcade.FloPyEnv`` — the seam ``build_greens_table`` uses."""

    def _install(**env_kwargs):
        holder = {}

        def _factory(*args, **init_kwargs):
            env = FakeGreensEnv(
                nrow=init_kwargs.get("nRow", NROW),
                ncol=init_kwargs.get("nCol", NCOL),
                **env_kwargs,
            )
            holder["env"] = env
            holder["init_kwargs"] = init_kwargs
            return env

        monkeypatch.setattr(flopyarcade, "FloPyEnv", _factory)
        return holder

    return _install


@pytest.fixture
def package_data_dir_protected():
    """Fail loudly if a test ever writes into the package ``data/`` directory."""
    data_dir = greens_build._DATA_DIR
    before = sorted(p.name for p in data_dir.iterdir()) if data_dir.is_dir() else []
    yield data_dir
    after = sorted(p.name for p in data_dir.iterdir()) if data_dir.is_dir() else []
    assert after == before, f"package data directory changed: {before} -> {after}"


# ---------------------------------------------------------------------------
# Construction contract
# ---------------------------------------------------------------------------
class TestConstruction:
    def test_env_is_requested_without_rendering_or_plotting(self, install_fake_env, tmp_path):
        holder = install_fake_env()
        greens_build.build_greens_table(
            envtype="4s-c", nrow=NROW, ncol=NCOL, n_grid=NGRID,
            output_dir=tmp_path, seed=7,
        )
        assert holder["init_kwargs"] == {
            "ENVTYPE": "4s-c",
            "nRow": NROW,
            "nCol": NCOL,
            "flagRender": False,
            "flagSavePlot": False,
            "initWithSolution": True,
            "_seed": 7,
        }

    def test_output_lands_in_the_requested_directory_only(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        install_fake_env()
        out = greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        assert out.parent == tmp_path
        assert out.exists()
        assert out.name == "greens_1s_d_12x14.npz"

    def test_metadata_is_recorded_for_the_lookup_table(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        install_fake_env()
        out = greens_build.build_greens_table(
            envtype="6r-c", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            assert int(data["nrow"]) == NROW
            assert int(data["ncol"]) == NCOL
            assert str(data["envtype"]) == "6r-c"
            assert data["G"].dtype == np.float32
            assert data["h_base"].dtype == np.float32

    def test_conductive_conductivity_defaults_when_the_model_is_absent(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        install_fake_env()
        out = greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            assert float(data["K"]) == pytest.approx(10.0)

    @pytest.mark.parametrize(
        "attrs,expected",
        [
            ({"hk": np.full((2, 2), 4.0)}, 4.0),
            ({"hk": np.full((2, 2), 12.5)}, 12.5),
            ({}, 10.0),
            ({"hk": "not-a-number"}, 10.0),
            ({"hk": mock.MagicMock()}, 10.0),
        ],
    )
    def test_conductivity_is_read_from_the_model_when_it_is_trustworthy(
        self, install_fake_env, tmp_path, package_data_dir_protected, attrs, expected
    ):
        install_fake_env(lpf=_FakeLpf(**attrs))
        out = greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            assert float(data["K"]) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# No-well environments
# ---------------------------------------------------------------------------
class TestNoWellEnvironments:
    def test_base_field_is_stored_alone(self, install_fake_env, tmp_path, package_data_dir_protected):
        install_fake_env(n_wells=0, helper_wells=None)
        out = greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            assert int(data["n_wells"]) == 0
            assert int(data["n_grid"]) == 1
            assert data["G"].shape == (1, 1, NROW, NCOL)
            assert not data["G"].any()
            np.testing.assert_allclose(data["h_base"], np.zeros((NROW, NCOL)), atol=1e-6)
            np.testing.assert_allclose(data["x_grid"], [50.0], atol=1e-6)
            np.testing.assert_allclose(data["y_grid"], [50.0], atol=1e-6)

    def test_the_model_is_solved_exactly_once(self, install_fake_env, tmp_path, package_data_dir_protected):
        holder = install_fake_env(n_wells=0, helper_wells=None)
        greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        assert holder["env"].calls["run"] == 1

    def test_a_base_field_from_the_model_is_preserved(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        base = np.linspace(-1.0, 1.0, NROW * NCOL).reshape(NROW, NCOL)
        install_fake_env(n_wells=0, helper_wells=None, base=base)
        out = greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            np.testing.assert_allclose(data["h_base"], base, atol=1e-5)

    def test_a_three_dimensional_head_field_is_flattened(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        install_fake_env(n_wells=0, helper_wells=None, heads_ndim=3)
        out = greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            assert data["h_base"].shape == (NROW, NCOL)

    def test_a_none_helper_well_count_is_treated_as_zero(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        install_fake_env(n_wells=None, helper_wells=None)
        out = greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            assert int(data["n_wells"]) == 0


# ---------------------------------------------------------------------------
# Main-well environments: G must equal the analytic unit-well response
# ---------------------------------------------------------------------------
class TestMainWellEnvironments:
    MAIN_WELL = (7.0, 6.0, 2.0)

    def _build(self, install_fake_env, tmp_path, package_data_dir_protected):
        install_fake_env(n_wells=0, main_well=self.MAIN_WELL, helper_wells=None)
        return greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )

    def test_g_matches_the_analytic_unit_well_response(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        out = self._build(install_fake_env, tmp_path, package_data_dir_protected)
        with np.load(out, allow_pickle=True) as data:
            xs, ys, G = data["x_grid"], data["y_grid"], data["G"]
            assert G.shape == (NGRID, NGRID, NROW, NCOL)
            for gi in range(NGRID):
                for gj in range(NGRID):
                    expected = _expected_field(xs[gi], ys[gj], 1.0)
                    np.testing.assert_allclose(
                        G[gi, gj], expected, atol=1e-5,
                        err_msg=f"G[{gi}][{gj}] deviates from the unit-well response",
                    )

    def test_h_base_is_solved_with_the_well_shut_in(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        out = self._build(install_fake_env, tmp_path, package_data_dir_protected)
        with np.load(out, allow_pickle=True) as data:
            np.testing.assert_allclose(data["h_base"], np.zeros((NROW, NCOL)), atol=1e-6)

    def test_the_well_rate_is_restored_after_the_sweep(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        holder = install_fake_env(n_wells=0, main_well=self.MAIN_WELL, helper_wells=None)
        greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        assert holder["env"].wellQ == pytest.approx(self.MAIN_WELL[2])

    def test_grid_bounds_follow_the_documented_margin(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        out = self._build(install_fake_env, tmp_path, package_data_dir_protected)
        with np.load(out, allow_pickle=True) as data:
            xs, ys = data["x_grid"], data["y_grid"]
        margin = max(20, NCOL // 10)
        np.testing.assert_allclose(xs, np.linspace(max(3.0, 7.0 - margin), min(NCOL - 3.0, 7.0 + margin), NGRID), atol=1e-5)
        np.testing.assert_allclose(ys, np.linspace(max(3.0, 6.0 - margin), min(NROW - 3.0, 6.0 + margin), NGRID), atol=1e-5)

    def test_one_solve_per_grid_point(self, install_fake_env, tmp_path, package_data_dir_protected):
        holder = install_fake_env(n_wells=0, main_well=self.MAIN_WELL, helper_wells=None)
        greens_build.build_greens_table(
            envtype="1s-d", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        assert holder["env"].calls["run"] == NGRID * NGRID + 1

    def test_n_wells_is_recorded_as_one(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        out = self._build(install_fake_env, tmp_path, package_data_dir_protected)
        with np.load(out, allow_pickle=True) as data:
            assert int(data["n_wells"]) == 1


# ---------------------------------------------------------------------------
# Helper-well environments
# ---------------------------------------------------------------------------
class TestHelperWellEnvironments:
    N_WELLS = 2

    def _install(self, install_fake_env, xs=(5.0, 9.0), ys=(5.0, 8.0)):
        wells = helper_well_positions(self.N_WELLS)
        for i, (x, y) in enumerate(zip(xs, ys), start=1):
            wells[f"wellX{i}"] = x
            wells[f"wellY{i}"] = y
        return install_fake_env(n_wells=self.N_WELLS, helper_wells=wells)

    def test_g_is_the_response_of_the_swept_well(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        self._install(install_fake_env)
        out = greens_build.build_greens_table(
            envtype="4s-c", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            xs, ys, G = data["x_grid"], data["y_grid"], data["G"]
            for gi in range(NGRID):
                for gj in range(NGRID):
                    np.testing.assert_allclose(
                        G[gi, gj], _expected_field(xs[gi], ys[gj], 1.0), atol=1e-5,
                        err_msg=f"G[{gi}][{gj}] deviates from the unit-well response",
                    )

    def test_superposition_holds_between_sweeps(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        """The defining Green's-function property: responses add linearly."""
        self._install(install_fake_env)
        out = greens_build.build_greens_table(
            envtype="4s-c", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            xs, ys, G = data["x_grid"], data["y_grid"], data["G"]
            combined = 2.0 * G[0, 0] + 3.0 * G[1, 1]
            analytic = _expected_field(xs[0], ys[0], 2.0) + _expected_field(xs[1], ys[1], 3.0)
            np.testing.assert_allclose(combined, analytic, atol=1e-5)

    def test_all_helper_wells_are_zeroed_for_the_base_field(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        self._install(install_fake_env)
        out = greens_build.build_greens_table(
            envtype="4s-c", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            np.testing.assert_allclose(data["h_base"], np.zeros((NROW, NCOL)), atol=1e-6)

    def test_grid_bounds_span_the_well_positions(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        self._install(install_fake_env)
        out = greens_build.build_greens_table(
            envtype="4s-c", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        with np.load(out, allow_pickle=True) as data:
            xs, ys = data["x_grid"], data["y_grid"]
        margin = max(10, NCOL // 10)
        np.testing.assert_allclose(xs, np.linspace(max(3.0, 5.0 - margin), min(NCOL - 3.0, 9.0 + margin), NGRID), atol=1e-5)
        np.testing.assert_allclose(ys, np.linspace(max(3.0, 5.0 - margin), min(NROW - 3.0, 8.0 + margin), NGRID), atol=1e-5)

    def test_action_values_are_kept_in_step_with_the_wells(
        self, install_fake_env, tmp_path, package_data_dir_protected
    ):
        holder = self._install(install_fake_env)
        greens_build.build_greens_table(
            envtype="4s-c", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        env = holder["env"]
        # every solve leaves well 1 at the swept position and everything else at zero
        assert env.helperWells["wellQ2"] == 0.0
        assert env.helperWells["actionValueQ2"] == 0.0
        assert (env.helperWells["wellX1"], env.helperWells["wellY1"]) != (50.0, 50.0)

    def test_update_hooks_are_invoked(self, install_fake_env, tmp_path, package_data_dir_protected):
        holder = self._install(install_fake_env)
        greens_build.build_greens_table(
            envtype="4s-c", nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
        )
        assert holder["env"].calls["cell"] > 0
        assert holder["env"].calls["wel"] > 0


# ---------------------------------------------------------------------------
# Helper functions and their defensive paths
# ---------------------------------------------------------------------------
class TestWellHelpers:
    def test_zero_all_wells_neutralises_every_well(self):
        wells = helper_well_positions(3)
        for i in range(1, 4):
            wells[f"wellX{i}"] = 1.0
            wells[f"wellY{i}"] = 2.0
            wells[f"wellQ{i}"] = 9.0
        env = mock.Mock(helperWells=wells)
        greens_build._zero_all_wells(env, 3)
        for i in range(1, 4):
            assert wells[f"wellX{i}"] == 50.0
            assert wells[f"wellY{i}"] == 50.0
            assert wells[f"wellQ{i}"] == 0.0
            assert wells[f"actionValueX{i}"] == 50.0
            assert wells[f"actionValueQ{i}"] == 0.0

    def test_zero_all_wells_tolerates_missing_action_values(self):
        wells = {"wellX1": 1.0, "wellY1": 1.0, "wellQ1": 4.0}
        env = mock.Mock(helperWells=wells)
        greens_build._zero_all_wells(env, 1)
        assert wells == {"wellX1": 50.0, "wellY1": 50.0, "wellQ1": 0.0}

    def test_zero_all_wells_is_a_no_op_without_helper_wells(self):
        class Bare:
            helperWells = None

        assert greens_build._zero_all_wells(Bare(), 3) is None

    def test_zero_all_wells_tolerates_an_environment_without_update_hooks(self):
        wells = helper_well_positions(1)

        class Bare:
            helperWells = wells

        greens_build._zero_all_wells(Bare(), 1)
        assert wells["wellQ1"] == 0.0

    def test_set_single_well_writes_position_and_rate(self):
        wells = helper_well_positions(2)
        env = mock.Mock(helperWells=wells)
        greens_build._set_single_well(env, 2, 12.5, 7.25, -3.0)
        assert wells["wellX2"] == pytest.approx(12.5)
        assert wells["wellY2"] == pytest.approx(7.25)
        assert wells["wellQ2"] == pytest.approx(-3.0)
        assert wells["actionValueX2"] == pytest.approx(12.5)
        assert wells["actionValueQ2"] == pytest.approx(-3.0)
        # the other well is untouched
        assert wells["wellX1"] == 50.0

    def test_set_single_well_is_a_no_op_without_helper_wells(self):
        class Bare:
            helperWells = None

        assert greens_build._set_single_well(Bare(), 1, 1.0, 2.0, 3.0) is None

    def test_values_are_stored_as_floats(self):
        wells = helper_well_positions(1)
        env = mock.Mock(helperWells=wells)
        greens_build._set_single_well(env, 1, 5, 6, 7)
        assert all(isinstance(wells[k], float) for k in ("wellX1", "wellY1", "wellQ1"))

    def test_envtype_list_excludes_the_zero_single_drain_type(self):
        assert "0s-c" not in greens_build.ALL_ENVTYPES
        assert len(set(greens_build.ALL_ENVTYPES)) == len(greens_build.ALL_ENVTYPES)


# ---------------------------------------------------------------------------
# build_all
# ---------------------------------------------------------------------------
class TestBuildAll:
    @staticmethod
    def _fake_builder(tmp_path, fail_on=()):
        calls = []

        def _build(**kwargs):
            calls.append(kwargs)
            if kwargs["envtype"] in fail_on:
                raise RuntimeError("no solver for " + kwargs["envtype"])
            path = tmp_path / f"greens_{kwargs['envtype'].replace('-', '_')}.npz"
            path.write_bytes(b"x")
            return path

        return _build, calls

    def test_every_envtype_is_requested_when_none_are_given(self, monkeypatch, tmp_path):
        fake, calls = self._fake_builder(tmp_path)
        monkeypatch.setattr(greens_build, "build_greens_table", fake)
        results = greens_build.build_all(
            nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path
        )
        assert sorted(c["envtype"] for c in calls) == sorted(greens_build.ALL_ENVTYPES)
        assert sorted(results) == sorted(greens_build.ALL_ENVTYPES)

    def test_arguments_are_forwarded_untouched(self, monkeypatch, tmp_path):
        fake, calls = self._fake_builder(tmp_path)
        monkeypatch.setattr(greens_build, "build_greens_table", fake)
        greens_build.build_all(
            nrow=20, ncol=30, n_grid=5, output_dir=tmp_path, seed=11,
            envtypes=["1s-d", "4s-c"],
        )
        assert calls[0] == {
            "envtype": "1s-d", "nrow": 20, "ncol": 30, "n_grid": 5,
            "output_dir": tmp_path, "seed": 11,
        }

    def test_a_failing_envtype_is_recorded_as_none(self, monkeypatch, tmp_path, capsys):
        fake, _ = self._fake_builder(tmp_path, fail_on=("4s-c",))
        monkeypatch.setattr(greens_build, "build_greens_table", fake)
        results = greens_build.build_all(
            nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
            envtypes=["1s-d", "4s-c", "6r-c"],
        )
        assert results["1s-d"].exists()
        assert results["6r-c"].exists()
        assert results["4s-c"] is None
        assert "ERROR: 4s-c" in capsys.readouterr().out

    def test_only_successful_tables_are_summarised(self, monkeypatch, tmp_path, capsys):
        fake, _ = self._fake_builder(tmp_path, fail_on=("4s-c",))
        monkeypatch.setattr(greens_build, "build_greens_table", fake)
        greens_build.build_all(
            nrow=NROW, ncol=NCOL, n_grid=NGRID, output_dir=tmp_path,
            envtypes=["1s-d", "4s-c"],
        )
        assert "BUILD COMPLETE: 1/2 tables" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------
class TestMain:
    @staticmethod
    def _recorders(monkeypatch, calls):
        def _build_all(**kwargs):
            calls.append(("build_all", kwargs))

        def _build_one(**kwargs):
            calls.append(("build_greens_table", kwargs))

        monkeypatch.setattr(greens_build, "build_all", _build_all)
        monkeypatch.setattr(greens_build, "build_greens_table", _build_one)

    def test_all_flag_builds_every_envtype(self, monkeypatch, tmp_path):
        calls = []
        self._recorders(monkeypatch, calls)
        monkeypatch.setattr(sys, "argv", ["greens_build", "--all", "--output", str(tmp_path), "--ngrid", "5"])
        greens_build.main()
        assert calls[0][0] == "build_all"
        assert calls[0][1]["n_grid"] == 5
        assert calls[0][1]["output_dir"] == str(tmp_path)
        assert "envtypes" not in calls[0][1]

    def test_envtypes_flag_builds_only_the_listed_types(self, monkeypatch, tmp_path):
        calls = []
        self._recorders(monkeypatch, calls)
        monkeypatch.setattr(sys, "argv", ["greens_build", "--envtypes", "1s-d", "6r-c", "--output", str(tmp_path)])
        greens_build.main()
        assert calls[0][1]["envtypes"] == ["1s-d", "6r-c"]

    def test_single_envtype_flag_builds_one_table(self, monkeypatch, tmp_path):
        calls = []
        self._recorders(monkeypatch, calls)
        monkeypatch.setattr(sys, "argv", ["greens_build", "--envtype", "4s-c", "--output", str(tmp_path), "--seed", "3"])
        greens_build.main()
        assert calls[0][0] == "build_greens_table"
        assert calls[0][1]["envtype"] == "4s-c"
        assert calls[0][1]["seed"] == 3

    def test_no_selection_prints_help_and_exits(self, monkeypatch, capsys):
        calls = []
        self._recorders(monkeypatch, calls)
        monkeypatch.setattr(sys, "argv", ["greens_build"])
        with pytest.raises(SystemExit) as excinfo:
            greens_build.main()
        assert excinfo.value.code == 1
        out = capsys.readouterr().out
        assert calls == []
        assert "specify --envtype, --envtypes, or --all" in out
        assert "--envtype" in out
