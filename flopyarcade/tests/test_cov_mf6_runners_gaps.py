"""Behaviour tests for the MF6 runner backends (roadmap task T8).

Measured baseline before this file existed (``test_mf6_runners.py`` +
``test_cov_runners_actions.py`` under coverage):

    flopyarcade/mf6_mp7_runner.py   118 stmts   4 miss   97 %   (203, 225, 276, 278)
    flopyarcade/mf6_prt_runner.py   151 stmts  89 miss   41 %   (40, 78, 91, 93,
                                                                 102-243, 256-259,
                                                                 268-286)

The audit budgeted ~110 misses for T8; measurement says 93 (89 + 4). This suite
asserts on *contract*, never on a recorded run of the code under test:

* the flopy package constructors are stubbed, so nothing invokes mf6 -- the
  assertions are about which packages get built and with which arguments;
* the track-CSV parser is checked against rows hand-written in the test;
* trajectory/particle updates are checked against the mask the test supplies.

No production file is touched and no golden asset is read or written. The
``mf6_prt`` backend is outside the golden/convention path (those tests
parametrize over ``numba`` and ``direct`` only).
"""

import os

import numpy as np
import pandas as pd
import pytest

import flopyarcade.mf6_prt_runner as prtmod
from flopyarcade.mf6_prt_runner import MF6PRTMixin


# ---------------------------------------------------------------------------
# Stubbed flopy layer
# ---------------------------------------------------------------------------

_SCRIPT = {}


def _reset_script():
    _SCRIPT.clear()
    _SCRIPT.update(
        {
            "run_result": True,
            "run_result_is_tuple": True,
            "csv": "x,y,z,t\n10.0,20.0,0.0,0.0\n15.0,22.0,0.0,1.0\n",
            "csv_name": None,
            "lst": None,
            "extra_csv": None,
        }
    )


class _StubSim:
    """Stand-in for ``MFSimulation`` recording every interaction."""

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        self.ims_packages = []
        self.solution_packages = []
        _SCRIPT.setdefault("sims", []).append(self)

    def register_ims_package(self, pkg, models):
        self.ims_packages.append((pkg, models))

    def register_solution_package(self, pkg, models):
        self.solution_packages.append((pkg, models))

    def write_simulation(self, *args, **kwargs):
        ws = self.kwargs["sim_ws"]
        name = self.kwargs["sim_name"]
        if _SCRIPT["csv"] is not None:
            csv_name = _SCRIPT["csv_name"] or f"{name}.trk.csv"
            with open(os.path.join(ws, csv_name), "w") as handle:
                handle.write(_SCRIPT["csv"])
        if _SCRIPT["extra_csv"] is not None:
            with open(os.path.join(ws, _SCRIPT["extra_csv"]), "w") as handle:
                handle.write(_SCRIPT["csv"])
        if _SCRIPT["lst"] is not None:
            with open(os.path.join(ws, "mfsim.lst"), "w") as handle:
                handle.write(_SCRIPT["lst"])

    def run_simulation(self, *args, **kwargs):
        if _SCRIPT["run_result_is_tuple"]:
            return (_SCRIPT["run_result"], True)
        return _SCRIPT["run_result"]


def _make_pkg_stub(pkg_name, built):
    class _StubPkg:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            built.append((pkg_name, self))

    _StubPkg.__name__ = pkg_name
    return _StubPkg


@pytest.fixture
def flopy(monkeypatch):
    """Replace every flopy name in the runner module with a recording stub."""
    _reset_script()
    built = []
    _SCRIPT["built"] = built
    names = [n for n in dir(prtmod) if n.startswith("Modflow")]
    for name in names:
        monkeypatch.setattr(prtmod, name, _make_pkg_stub(name, built))
    monkeypatch.setattr(prtmod, "MFSimulation", _StubSim)
    return built


# ---------------------------------------------------------------------------
# Host object
# ---------------------------------------------------------------------------


class _Host(MF6PRTMixin):
    """Minimal environment stand-in carrying only what the runner reads."""

    def __init__(self, tmp_path, **overrides):
        self.MODELNAME = "gaps"
        self.nLay = 1
        self.nRow = 5
        self.nCol = 5
        self.dRow = 10.0
        self.dCol = 10.0
        self.zTop = 100.0
        self.periodSteps = 4
        self.wellCellLayer = 1
        self.wellCellRow = 3
        self.wellCellColumn = 3
        self.wellQ = -10.0
        self.nHelperWells = 0
        self.strt = 50.0
        self.particleCoords = [25.0, 25.0, 0.0]
        self.periodLength = 0.5
        self.modelpth = str(tmp_path)
        self.trajectories = {"x": [], "y": [], "z": []}
        self.filter_mask = None
        for key, value in overrides.items():
            setattr(self, key, value)

    def _filterByTime(self, data):
        # The test supplies the mask, so the assertion never mirrors the
        # production implementation.
        return self.filter_mask


def _kwargs_of(built, pkg_name):
    return [(name, pkg.kwargs) for name, pkg in built if name == pkg_name]


# ---------------------------------------------------------------------------
# Executable resolution
# ---------------------------------------------------------------------------


class TestExecutableResolution:
    def test_prefers_the_bundled_binary_when_present(self, tmp_path, monkeypatch):
        host = _Host(tmp_path)
        probed = []

        def fake_exists(path):
            probed.append(path)
            return True

        monkeypatch.setattr(prtmod, "exists", fake_exists)
        result = host._mf6prt_get_exe()
        bundled = os.path.join(
            os.path.dirname(os.path.abspath(prtmod.__file__)),
            'simulators', 'linux', 'mf6')
        # The bundled candidate next to the module is the one that is probed,
        # and it is returned unchanged once it exists.
        assert probed == [bundled]
        assert result == bundled

    def test_falls_back_to_the_relative_path_when_absent(self, tmp_path, monkeypatch):
        """Line 40: the fallback candidate is used when the bundled one is gone."""
        host = _Host(tmp_path)
        probed = []

        def fake_exists(path):
            probed.append(path)
            return False

        monkeypatch.setattr(prtmod, "exists", fake_exists)
        result = host._mf6prt_get_exe()
        bundled = os.path.join(
            os.path.dirname(os.path.abspath(prtmod.__file__)),
            'simulators', 'linux', 'mf6')
        # Only the bundled candidate is probed; the fallback is used as-is.
        assert probed == [bundled]
        assert result == os.path.join(os.getcwd(), 'simulators', 'linux', 'mf6')


# ---------------------------------------------------------------------------
# Coordinate -> cell mapping
# ---------------------------------------------------------------------------


class TestCellFromCoords:
    def test_interior_point_maps_by_integer_division(self, tmp_path):
        host = _Host(tmp_path)
        # Independent arithmetic for a 5x5 grid with 10.0 spacing:
        # col = int(35 / 10) = 3 ; row = nRow - 1 - int(15 / 10) = 4 - 1 = 3
        assert host._mf6prt_cell_from_coords(35.0, 15.0) == (3, 3)

    def test_negative_x_is_clamped_to_the_first_column(self, tmp_path):
        """The clamp must engage: int(-5/10) truncates toward zero to 0."""
        host = _Host(tmp_path)
        assert host._mf6prt_cell_from_coords(-5.0, 25.0) == (2, 0)

    def test_x_past_the_domain_is_clamped_to_the_last_column(self, tmp_path):
        host = _Host(tmp_path, nCol=5, dCol=10.0)
        assert host._mf6prt_cell_from_coords(5000.0, 25.0)[1] == 4

    def test_y_past_the_domain_is_clamped_to_the_first_row(self, tmp_path):
        host = _Host(tmp_path, nRow=5, dRow=10.0)
        assert host._mf6prt_cell_from_coords(25.0, 5000.0)[0] == 0

    def test_north_edge_is_the_first_row(self, tmp_path):
        """Row 0 is north in MF6, so the largest y maps to row 0."""
        host = _Host(tmp_path, nRow=5, dRow=10.0)
        assert host._mf6prt_cell_from_coords(25.0, 45.0)[0] == 0


# ---------------------------------------------------------------------------
# Hydraulic parameter selection
# ---------------------------------------------------------------------------


class TestHydraulicsSelection:
    """``_mf6prt_get_hydraulics`` folds two attribute namings onto one tuple."""

    def test_absent_attributes_take_the_documented_fallbacks(self, tmp_path):
        host = _Host(tmp_path)
        hk, vka, ss, sy, chd_west, chd_east, rch = host._mf6prt_get_hydraulics()
        # The fallback engaged rather than returning None downstream.
        assert hk == 10.0
        assert vka > 0.0 and ss > 0.0 and sy > 0.0
        assert chd_west is None and chd_east is None and rch is None

    def test_a_zero_hk_is_treated_as_absent(self, tmp_path):
        host = _Host(tmp_path, hk=0.0)
        assert host._mf6prt_get_hydraulics()[0] == 10.0

    def test_a_stored_hk_is_preserved(self, tmp_path):
        host = _Host(tmp_path, hk=25.0)
        assert host._mf6prt_get_hydraulics()[0] == 25.0

    def test_head_spec_names_are_used_when_chd_names_absent(self, tmp_path):
        """The general environment stores ``headSpecWest``/``headSpecEast``."""
        host = _Host(tmp_path, headSpecWest=12.0, headSpecEast=8.0)
        _, _, _, _, chd_west, chd_east, _ = host._mf6prt_get_hydraulics()
        assert (chd_west, chd_east) == (12.0, 8.0)

    def test_chd_names_take_precedence_over_head_spec(self, tmp_path):
        host = _Host(tmp_path, chd_west=12.0, chd_east=8.0,
                     headSpecWest=99.0, headSpecEast=99.0)
        _, _, _, _, chd_west, chd_east, _ = host._mf6prt_get_hydraulics()
        assert (chd_west, chd_east) == (12.0, 8.0)

    def test_recharge_falls_back_to_the_recharge_alias(self, tmp_path):
        host = _Host(tmp_path, recharge=0.002)
        assert host._mf6prt_get_hydraulics()[-1] == 0.002

    def test_rch_rate_wins_over_the_alias(self, tmp_path):
        host = _Host(tmp_path, rch_rate=0.001, recharge=0.002)
        assert host._mf6prt_get_hydraulics()[-1] == 0.001


# ---------------------------------------------------------------------------
# Well stress assembly
# ---------------------------------------------------------------------------


class TestWellStressAssembly:
    """Environment well indices are 1-based; MF6 packages are 0-based."""

    def test_the_primary_well_is_converted_to_zero_based(self, tmp_path):
        host = _Host(tmp_path)  # layer 1, row 3, column 3
        wells = host._mf6prt_get_wells()
        assert len(wells) == 1
        cell, q = wells[0]
        assert cell == (0, 2, 2)
        assert q == -10.0

    def test_helper_wells_append_and_read_one_based_keys(self, tmp_path):
        host = _Host(tmp_path, nHelperWells=2, helperWells={
            'l1': 1, 'r1': 2, 'c1': 3, 'wellQ1': -5.0,
            'l2': 1, 'r2': 4, 'c2': 5, 'wellQ2': -3.0})
        wells = host._mf6prt_get_wells()
        assert len(wells) == 3
        assert wells[1] == [(0, 1, 2), -5.0]
        assert wells[2] == [(0, 3, 4), -3.0]

    def test_a_missing_primary_attribute_yields_no_wells(self, tmp_path):
        host = _Host(tmp_path)
        del host.wellCellLayer
        assert host._mf6prt_get_wells() == []

    def test_helper_count_without_a_helper_dict_is_skipped(self, tmp_path):
        host = _Host(tmp_path, nHelperWells=3)  # no helperWells attribute
        assert len(host._mf6prt_get_wells()) == 1


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


def _built_names(built):
    return [name for name, _ in built]


def _only_kwargs(built, pkg_name):
    matches = [pkg.kwargs for name, pkg in built if name == pkg_name]
    assert len(matches) == 1, '%s built %d times' % (pkg_name, len(matches))
    return matches[0]


class TestModelConstruction:
    def test_the_full_gwf_and_prt_package_set_is_built(self, tmp_path, flopy):
        host = _Host(tmp_path)
        frame = host._mf6prt_build_and_run(str(tmp_path / 'run'))
        names = _built_names(flopy)
        for expected in ('ModflowTdis', 'ModflowGwfdis', 'ModflowGwfic',
                         'ModflowGwfnpf', 'ModflowGwfsto', 'ModflowGwfwel',
                         'ModflowGwfoc', 'ModflowIms', 'ModflowPrtdis',
                         'ModflowPrtmip', 'ModflowPrtprp', 'ModflowPrtoc',
                         'ModflowEms', 'ModflowGwfprt'):
            assert expected in names, expected
        assert isinstance(frame, pd.DataFrame)

    def test_ims_is_registered_for_gwf_and_ems_for_prt(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        sim = _SCRIPT['sims'][-1]
        assert sim.ims_packages and sim.ims_packages[0][1] == ['gwf']
        assert sim.solution_packages and sim.solution_packages[0][1] == ['prt']

    def test_the_release_point_uses_the_current_particle_position(self, tmp_path, flopy):
        host = _Host(tmp_path, particleCoords=[35.0, 15.0, 0.0])
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        kw = _only_kwargs(flopy, 'ModflowPrtprp')
        assert kw['nreleasepts'] == 1
        lay, per, row, col, x, y, z = kw['packagedata'][0]
        # Recomputed independently: x=35 -> col 3; y=15 -> row 4-1-1 = 2.
        assert (row, col) == (host.nRow - 1 - int(15.0 / 10.0), int(35.0 / 10.0))
        assert (lay, per) == (0, 0)
        assert (x, y, z) == (35.0, 15.0, 0.0)

    def test_no_well_package_without_a_well(self, tmp_path, flopy):
        host = _Host(tmp_path)
        del host.wellCellLayer
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        assert 'ModflowGwfwel' not in _built_names(flopy)

    def test_well_package_carries_maxbound_and_period_data(self, tmp_path, flopy):
        host = _Host(tmp_path, nHelperWells=1,
                     helperWells={'l1': 1, 'r1': 2, 'c1': 3, 'wellQ1': -5.0})
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        kw = _only_kwargs(flopy, 'ModflowGwfwel')
        assert kw['maxbound'] == 2
        assert set(kw['stress_period_data']) == {0}
        assert len(kw['stress_period_data'][0]) == 2

    def test_recharge_skipped_without_recharge(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        assert 'ModflowGwfrcha' not in _built_names(flopy)

    def test_recharge_skipped_at_zero_recharge(self, tmp_path, flopy):
        host = _Host(tmp_path, rch_rate=0.0)
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        assert 'ModflowGwfrcha' not in _built_names(flopy)

    def test_recharge_array_covers_the_whole_model(self, tmp_path, flopy):
        host = _Host(tmp_path, rch_rate=0.002)
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        arr = _only_kwargs(flopy, 'ModflowGwfrcha')['recharge']
        assert arr.shape == (host.nLay, host.nRow, host.nCol)
        assert np.all(arr == 0.002)

    def test_constant_head_rows_cover_every_row_on_both_sides(self, tmp_path, flopy):
        host = _Host(tmp_path, chd_west=12.0, chd_east=8.0)
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        rec = _only_kwargs(flopy, 'ModflowGwfchd')['stress_period_data']
        assert len(rec) == 2 * host.nRow
        assert sorted({cell[2] for cell, _ in rec}) == [0, host.nCol - 1]

    def test_one_constant_head_writes_one_row_per_model_row(self, tmp_path, flopy):
        host = _Host(tmp_path, chd_west=12.0)
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        rec = _only_kwargs(flopy, 'ModflowGwfchd')['stress_period_data']
        assert len(rec) == host.nRow
        assert {cell[2] for cell, _ in rec} == {0}

    def test_no_constant_head_package_without_boundaries(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        assert 'ModflowGwfchd' not in _built_names(flopy)

    def test_a_scalar_start_is_passed_through(self, tmp_path, flopy):
        host = _Host(tmp_path, strt=42.5)
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        assert _only_kwargs(flopy, 'ModflowGwfic')['strt'] == 42.5

    def test_an_array_start_is_averaged_to_a_scalar(self, tmp_path, flopy):
        host = _Host(tmp_path, strt=np.array([10.0, 20.0, 30.0]))
        host._mf6prt_build_and_run(str(tmp_path / 'run'))
        assert _only_kwargs(flopy, 'ModflowGwfic')['strt'] == pytest.approx(20.0)

    def test_a_boolean_run_result_is_accepted(self, tmp_path, flopy):
        _SCRIPT['run_result_is_tuple'] = False
        host = _Host(tmp_path)
        frame = host._mf6prt_build_and_run(str(tmp_path / 'run'))
        assert isinstance(frame, pd.DataFrame)

    def test_a_failed_run_reports_the_listing_file(self, tmp_path, flopy):
        _SCRIPT['run_result'] = False
        _SCRIPT['csv'] = None
        _SCRIPT['lst'] = 'some header\nno error here\n'
        host = _Host(tmp_path)
        with pytest.raises(RuntimeError, match='mfsim.lst'):
            host._mf6prt_build_and_run(str(tmp_path / 'run'))

    def test_an_error_line_in_the_listing_is_surfaced(self, tmp_path, flopy):
        _SCRIPT['run_result'] = False
        _SCRIPT['csv'] = None
        _SCRIPT['lst'] = 'INFO line\nERROR in package XTY\n'
        host = _Host(tmp_path)
        with pytest.raises(RuntimeError, match='ERROR in package XTY'):
            host._mf6prt_build_and_run(str(tmp_path / 'run'))

    def test_a_differently_named_track_csv_is_found_by_glob(self, tmp_path, flopy):
        _SCRIPT['csv_name'] = 'custom.trk.csv'
        host = _Host(tmp_path)
        frame = host._mf6prt_build_and_run(str(tmp_path / 'run'))
        assert len(frame) == 2

    def test_a_missing_track_csv_is_reported(self, tmp_path, flopy):
        _SCRIPT['csv'] = None
        host = _Host(tmp_path)
        with pytest.raises(RuntimeError, match='Track CSV not found'):
            host._mf6prt_build_and_run(str(tmp_path / 'run'))

    def test_a_stale_workdir_is_recreated(self, tmp_path, flopy):
        workdir = tmp_path / 'run'
        workdir.mkdir()
        (workdir / 'stale.txt').write_text('leftover')
        host = _Host(tmp_path)
        host._mf6prt_build_and_run(str(workdir))
        assert not (workdir / 'stale.txt').exists()


# ---------------------------------------------------------------------------
# Track CSV parsing
# ---------------------------------------------------------------------------


class TestTrackCsvParsing:
    """The parser is checked against rows written by the test itself."""

    def test_rows_become_a_typed_frame(self, tmp_path):
        host = _Host(tmp_path)
        path = tmp_path / 'track.csv'
        path.write_text('x,y,z,t\n1.5,2.5,3.5,0.25\n')
        frame = host._mf6prt_parse_track_csv(str(path))
        assert list(frame.columns) == ['x', 'y', 'z', 'time']
        assert frame['x'].tolist() == [1.5]
        assert frame['time'].tolist() == [0.25]

    def test_rows_with_unparseable_numbers_are_skipped(self, tmp_path):
        """One bad row must not discard the good ones around it."""
        host = _Host(tmp_path)
        path = tmp_path / 'track.csv'
        path.write_text(
            'x,y,z,t\n'
            '1.0,2.0,3.0,0.0\n'
            'not_a_number,2.0,3.0,0.0\n'
            '7.0,8.0,9.0,0.0\n'
        )
        frame = host._mf6prt_parse_track_csv(str(path))
        assert frame['x'].tolist() == [1.0, 7.0]

    @pytest.mark.xfail(
        strict=True,
        reason='D3: a short row yields None for the missing columns and '
               'float(None) raises TypeError, which the parser guard '
               '(ValueError, KeyError) does not catch, so the whole track '
               'is lost instead of just the bad row.',
    )
    def test_a_short_row_should_be_skipped_like_a_bad_number(self, tmp_path):
        host = _Host(tmp_path)
        path = tmp_path / 'track.csv'
        path.write_text('x,y,z,t\n4.0,5.0\n7.0,8.0,9.0,0.0\n')
        frame = host._mf6prt_parse_track_csv(str(path))
        assert frame['x'].tolist() == [7.0]

    def test_an_all_bad_file_is_reported_as_empty(self, tmp_path):
        host = _Host(tmp_path)
        path = tmp_path / 'track.csv'
        path.write_text('x,y,z,t\nbad,bad,bad,bad\n')
        with pytest.raises(RuntimeError, match='Track CSV is empty'):
            host._mf6prt_parse_track_csv(str(path))


# ---------------------------------------------------------------------------
# Pipeline stage integration
# ---------------------------------------------------------------------------


class TestStepRunSimulation:
    def test_every_valid_position_is_appended_to_the_trajectories(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host.filter_mask = pd.Series([True, True])
        host._step_run_simulation_mf6prt()
        appended = host.trajectories['x'][0]
        # Values come from the CSV the stub wrote, not from production code.
        assert appended.tolist() == [10.0, 15.0]
        assert host.trajectories['y'][0].tolist() == [20.0, 22.0]

    def test_the_time_column_is_never_stored_as_a_coordinate(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host.filter_mask = pd.Series([True, True])
        host._step_run_simulation_mf6prt()
        assert sorted(host.trajectories) == ['x', 'y', 'z']

    def test_the_particle_moves_to_the_last_valid_position(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host.filter_mask = pd.Series([True, False])
        host._step_run_simulation_mf6prt()
        assert host.particleCoords == [10.0, 20.0, 0.0]

    def test_the_last_row_is_used_when_all_rows_are_valid(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host.filter_mask = pd.Series([True, True])
        host._step_run_simulation_mf6prt()
        assert host.particleCoords == [15.0, 22.0, 0.0]

    def test_the_scratch_directory_is_removed_afterwards(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host.filter_mask = pd.Series([True, True])
        host._step_run_simulation_mf6prt()
        assert not os.path.exists(os.path.join(str(tmp_path), 'mf6prt_run'))

    def test_two_steps_accumulate_independently(self, tmp_path, flopy):
        host = _Host(tmp_path)
        host.filter_mask = pd.Series([True, True])
        host._step_run_simulation_mf6prt()
        host._step_run_simulation_mf6prt()
        assert len(host.trajectories['x']) == 2


# ---------------------------------------------------------------------------
# MODPATH 7 runner: the four lines the existing suite does not reach
# ---------------------------------------------------------------------------


class _MP7Host:
    def __init__(self, **overrides):
        self.MODELNAME = 'mp7_gaps'
        self.model_ws = None
        self.exe_name = 'mf6'
        for key, value in overrides.items():
            setattr(self, key, value)


class TestMp7RunnerGaps:
    def _runner(self, **overrides):
        from flopyarcade.mf6_mp7_runner import MF6MP7Runner
        return MF6MP7Runner(_MP7Host(**overrides))

    def test_a_pandas_head_array_is_converted_to_numpy(self, tmp_path):
        """Line 203: ``run_modflow`` must normalise a lazy head container."""
        import flopyarcade.mf6_mp7_runner as mod

        class _Head:
            def get_data(self):
                return pd.DataFrame({'a': [1.0, 2.0]})

        class _Output:
            head = _Head()  # flopy exposes this as an attribute, not a method

        class _Gwf:
            def output(self):
                return _Output()

        class _Sim:
            def __init__(self):
                self.calls = []

            def run_sim(self, *args, **kwargs):
                self.calls.append(kwargs)

        host = _MP7Host(model_ws=str(tmp_path))
        host.sim = _Sim()
        host.gwf = _Gwf()
        mod.MF6MP7Runner(host).run_modflow()
        # The observable contract: a lazy container becomes an ndarray.
        assert isinstance(host.heads, np.ndarray)
        assert not isinstance(host.heads, pd.DataFrame)
        assert host.heads.ravel().tolist() == [1.0, 2.0]
        assert host.sim.calls == [{'silent': True}]

    def test_a_native_head_array_is_left_untouched(self, tmp_path):
        class _Head:
            def get_data(self):
                return np.array([[3.0, 4.0]])

        class _Output:
            head = _Head()  # flopy exposes this as an attribute, not a method

        class _Gwf:
            def output(self):
                return _Output()

        class _Sim:
            def run_sim(self, *args, **kwargs):
                return None

        host = _MP7Host(model_ws=str(tmp_path))
        host.sim = _Sim()
        host.gwf = _Gwf()
        mod = __import__('flopyarcade.mf6_mp7_runner', fromlist=['MF6MP7Runner'])
        mod.MF6MP7Runner(host).run_modflow()
        assert isinstance(host.heads, np.ndarray)
        assert host.heads.tolist() == [[3.0, 4.0]]

    def test_a_missing_mp7_binary_is_reported_with_a_download_hint(self, tmp_path, monkeypatch):
        """Line 225. The binary is genuinely absent here, but the test does
        not depend on that: ``exists`` is patched to be explicit."""
        import flopyarcade.mf6_mp7_runner as mod
        monkeypatch.setattr(mod, 'exists', lambda path: False)
        runner = self._runner(model_ws=str(tmp_path))
        with pytest.raises(FileNotFoundError, match='Download from'):
            runner._init_mp7()

    def test_particle_data_falls_back_to_the_ptc_file(self, tmp_path):
        """Line 276: no ``.pth`` -> the ``.ptc`` variant is read."""
        ptc = tmp_path / 'mp7_gaps.ptc'
        ptc.write_text('1.0,2.0,3.0\n4.0,5.0,6.0\n')
        runner = self._runner(model_ws=str(tmp_path))
        frame = runner.load_particle_data()
        assert frame.shape == (2, 3)

    def test_the_pth_file_is_preferred_when_both_exist(self, tmp_path):
        pth = tmp_path / 'mp7_gaps.pth'
        pth.write_text('9.0,8.0\n')
        ptc = tmp_path / 'mp7_gaps.ptc'
        ptc.write_text('1.0,2.0,3.0\n4.0,5.0,6.0\n')
        runner = self._runner(model_ws=str(tmp_path))
        frame = runner.load_particle_data()
        assert frame.shape == (1, 2)

    def test_no_output_file_is_reported(self, tmp_path):
        """Line 278."""
        runner = self._runner(model_ws=str(tmp_path))
        with pytest.raises(FileNotFoundError, match='MP7 output file not found'):
            runner.load_particle_data()
