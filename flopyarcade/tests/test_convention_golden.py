"""Golden regression: solver index/BC conventions locked against silent drift.

Two conventions were inverted in the direct solver before 0.8.7:

1. **Well cell indexing is 1-based.** ``wellCellRow`` / ``wellCellColumn`` use
   the flopy cell convention (same as ``modflow_runner._createWellPackage``,
   which writes ``l-1, r-1, c-1`` into WEL6). The direct solver used to feed the
   raw values to its flat sink index, placing the WEL sink one cell off.
2. **MODFLOW binds CHD by array row, not by name.** Array row 0 carries
   ``actionValueSouth`` and the last row ``actionValueNorth`` (see the
   ``strt[:, 0]`` / ``strt[:, -1]`` assignment in ``env_base``), so the MODFLOW
   "north" value physically lives on the LAST row. ``run_direct_solver`` must
   bind its CHD terms by array row to match.

Both are locked here:

* ``test_head_field_matches_modflow`` — 1s-d head field, surrogate ``greens``
  vs MODFLOW, max-abs-diff < 1e-3 (a 1-cell well shift or an N/S swap shows up
  as an O(1) head error, so this is the physical guard).
* ``test_well_index_matches_modflow_wel6`` — the flat sink index the direct
  solver computes equals the cell MODFLOW actually writes into its WEL package
  file (parsed from disk, no full solve needed).
* ``test_well_index_mapping_is_1_based`` — the same mapping, derived without
  any MODFLOW binary, so the convention is locked even where simulators are
  absent.

Runs in the fast tier: guards skip when the MODFLOW binary or the Green's
function table is unavailable (mirrors ``test_solver_parity.py``).
"""

import os
import glob

import numpy as np
import pytest


ENVTYPE = '1s-d'
GRID = 100
SEED = 42


def _modflow_binary_valid():
    """Check if a real (non-empty) MODFLOW binary exists."""
    try:
        import flopyarcade
    except ImportError:
        return False
    sim_dir = os.path.join(os.path.dirname(flopyarcade.__file__), 'simulators')
    for platform_dir in ['linux', 'mac']:
        mf = os.path.join(sim_dir, platform_dir, 'mf2005')
        if os.path.isfile(mf) and os.path.getsize(mf) > 0 and os.access(mf, os.X_OK):
            return True
    return False


requires_modflow = pytest.mark.skipif(
    not _modflow_binary_valid(),
    reason="Real MODFLOW binary not available (empty or missing)"
)


def _greens_table_available():
    """True when the shipped Green's function table for this grid exists.

    Resolves ``flopyarcade/surrogates/data`` from the package location so the
    guard does not depend on a private symbol being re-exported.
    """
    try:
        import flopyarcade.surrogates
    except Exception:
        return False
    pkg_dir = os.path.dirname(os.path.abspath(flopyarcade.surrogates.__file__))
    table = f"greens_{ENVTYPE.replace('-', '_')}_{GRID}x{GRID}.npz"
    return os.path.isfile(os.path.join(pkg_dir, 'data', table))


requires_greens_table = pytest.mark.skipif(
    not _greens_table_available(),
    reason="No Green's function table for 1s-d at this grid"
)


def _parse_wel_records(wel_path):
    """Return the well stress records (>=4 numeric fields) in a WEL file.

    flopy writes an MF2005-style free-format file with a header line, one
    "<period> <nrec>" line and one record per well:
    ``layer row col q`` using 1-based cell indices. Comment lines start '#'.
    Non-numeric or too-short lines are ignored.
    """
    records = []
    with open(wel_path, 'r') as fh:
        for line in fh:
            line = line.split('#')[0].strip()
            if not line:
                continue
            toks = line.split()
            try:
                fields = tuple(float(t) for t in toks)
            except ValueError:
                continue
            if len(fields) >= 4:
                records.append(fields)
    return records


def _main_wel_file(env):
    """Locate the WEL6/WEL1 package file MODFLOW is actually about to solve."""
    model_ws = getattr(getattr(env, 'mf', None), 'model_ws', None)
    if not model_ws or not os.path.isdir(model_ws):
        return None
    candidates = sorted(glob.glob(os.path.join(model_ws, '*.wel')))
    return candidates[0] if candidates else None


def _head_field(env):
    """Current head field as a (GRID, GRID) float64 array."""
    return np.asarray(env.heads, dtype=np.float64).reshape(GRID, GRID)


class TestWellCellIndexConvention:
    """wellCellRow/Column are 1-based; the sink cell must match MODFLOW's."""

    def test_well_index_mapping_is_1_based(self):
        """_collect_wells maps (r, c) -> (r-1) * nCol + (c-1), not raw.

        Binary-free: builds a bare mixin instance carrying only the attributes
        _collect_wells reads, so the convention is locked in CI without
        MODFLOW binaries.
        """
        from flopyarcade.direct_solver import DirectSolverMixin

        env = object.__new__(DirectSolverMixin)
        env.nRow = 100
        env.nCol = 100
        env.nLay = 1
        env.wellCellRow = 30       # 1-based (flopy convention)
        env.wellCellColumn = 68    # 1-based (flopy convention)
        env.wellQ = -1766.0

        wells = env._collect_wells()
        assert len(wells) == 1, f"expected exactly one well, got {wells}"
        flat_idx, q = wells[0]

        assert q == pytest.approx(env.wellQ)
        # 0-based conversion, identical to modflow_runner._createWellPackage.
        assert flat_idx == (env.wellCellRow - 1) * env.nCol + (env.wellCellColumn - 1)
        # The row/col must round-trip back to the 1-based cell attributes.
        assert flat_idx // env.nCol == env.wellCellRow - 1
        assert flat_idx % env.nCol == env.wellCellColumn - 1
        # Guard against a silent revert to the raw (1-based) values.
        assert flat_idx != env.wellCellRow * env.nCol + env.wellCellColumn

    @requires_modflow
    def test_well_index_matches_modflow_wel6(self):
        """Direct solver sink cell == the cell MODFLOW's WEL package writes."""
        from flopyarcade import FloPyEnv

        env = FloPyEnv(ENVTYPE=ENVTYPE, nRow=GRID, nCol=GRID, flagRender=False,
                       _seed=SEED, NAGENTSTEPS=5)
        env.reset(seed=SEED)
        env.step(0)

        wel_path = _main_wel_file(env)
        try:
            assert wel_path is not None, "MODFLOW wrote no WEL package file"
            records = _parse_wel_records(wel_path)
            assert records, f"could not parse any well record from {wel_path}"

            # flopy writes 1-based indices; MODFLOW's own convention is
            # layer/row/col in that order on the stress-period line(s).
            main = records[0]
            assert len(main) >= 4, f"unexpected WEL record width: {main}"
            layer, row1, col1, q = main[0], main[1], main[2], main[3]

            # The file must carry the same 1-based cell the env reports.
            assert int(row1) == env.wellCellRow
            assert int(col1) == env.wellCellColumn
            assert q == pytest.approx(env.wellQ, rel=1e-4)

            # ...and the direct solver must sink at the 0-based equivalent.
            wells = env._collect_wells()
            assert len(wells) == 1, f"expected one well, got {wells}"
            flat_idx = wells[0][0]
            expected = (int(row1) - 1) * env.nCol + (int(col1) - 1)
            assert flat_idx == expected, (
                f"direct solver WEL index {flat_idx} != MODFLOW WEL6 cell "
                f"(row={int(row1)}, col={int(col1)}) -> {expected}"
            )
            assert int(layer) >= 1
        finally:
            env.close()


class TestHeadFieldParity:
    """Green's surrogate head field must match MODFLOW's, not just its minima."""

    @requires_greens_table
    def test_head_field_matches_modflow(self):
        """1s-d head field: surrogate 'greens' vs MODFLOW, max-abs-diff < 1e-3.

        A one-cell well-index shift or an N/S boundary swap produces an O(1)
        head error, so this tolerance is loose enough for float noise yet tight
        enough to catch either convention regressing.
        """
        from flopyarcade import FloPyEnv

        def field(surrogate):
            env = FloPyEnv(ENVTYPE=ENVTYPE, nRow=GRID, nCol=GRID, flagRender=False,
                           flagSavePlot=False, flagManualControl=False,
                           initWithSolution=True, _seed=SEED, surrogate=surrogate)
            env.step(0)
            try:
                return _head_field(env)
            finally:
                env.close()

        h_mf = field('none')
        h_sur = field('greens')

        assert h_mf.shape == (GRID, GRID)
        assert h_sur.shape == (GRID, GRID)

        diff = np.abs(h_mf - h_sur)
        max_diff = float(diff.max())
        assert max_diff < 1e-3, (
            f"1s-d head field diverged: max-abs-diff={max_diff:.6e} >= 1e-3 "
            f"(well index or CHD N/S convention regressed?)"
        )

    @requires_greens_table
    def test_chd_boundary_rows_follow_modflow_binding(self):
        """Array row 0 = south value, last row = north value in BOTH paths.

        Locks patch 2 directly: MODFLOW binds actionValueSouth to array row 0 and
        actionValueNorth to the last row, so the surrogate must agree row-wise.
        """
        from flopyarcade import FloPyEnv

        def edges(surrogate):
            env = FloPyEnv(ENVTYPE=ENVTYPE, nRow=GRID, nCol=GRID, flagRender=False,
                           flagSavePlot=False, flagManualControl=False,
                           initWithSolution=True, _seed=SEED, surrogate=surrogate)
            env.step(0)
            try:
                h = _head_field(env)
                return float(h[0, :].mean()), float(h[-1, :].mean())
            finally:
                env.close()

        mf_row0, mf_rowlast = edges('none')
        sur_row0, sur_rowlast = edges('greens')

        assert sur_row0 == pytest.approx(mf_row0, abs=1e-3)
        assert sur_rowlast == pytest.approx(mf_rowlast, abs=1e-3)
        # The two edge rows must not be interchangeable: swapping them is the
        # exact bug patch 2 fixed.
        assert mf_row0 != pytest.approx(mf_rowlast, abs=1e-6)
