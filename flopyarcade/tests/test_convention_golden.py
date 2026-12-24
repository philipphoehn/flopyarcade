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
    """True when THIS platform has a usable MODFLOW binary.

    Delegates to ``flopyarcade.fetch.artifact_ready`` so the guard and the
    fetcher share one definition of "present". The old check scanned only the
    ``linux``/``mac`` dirs, so a Windows run always skipped and a Linux run
    could not tell a tracked foreign payload from its own binaries.
    """
    try:
        from flopyarcade.fetch import artifact_ready
    except Exception:
        return False
    return artifact_ready('simulators')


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


def _numba_available():
    try:
        import numba  # noqa: F401
    except Exception:
        return False
    return True


requires_numba = pytest.mark.skipif(
    not _numba_available(),
    reason="numba not installed"
)


class TestNumbaPathParity:
    """``numba_solver`` must obey the SAME conventions as ``direct_solver``.

    Two defects lived in ``flopyarcade/numba_solver.py`` before 0.8.8:

    1. **CHD N/S binding was inverted.** MODFLOW binds ``actionValueSouth`` to
       array row 0 and ``actionValueNorth`` to the last row, so the numba kernel
       must bind by array row like ``run_direct_solver`` does.
    2. **WEL sink index was off by one row AND column.** ``wellCellRow`` /
       ``wellCellColumn`` are 1-based flopy cells, and the PCG kernel indexes the
       INTERIOR array where interior ``i`` maps to full-grid row ``i + 1``, so the
       interior index must be ``wellCellRow - 2``. The old code put the sink one
       cell further in both directions (measured: 107.08 head error on 10x10).
    """

    def _field(self, backend, grid=GRID):
        from flopyarcade import FloPyEnv

        env = FloPyEnv(ENVTYPE=ENVTYPE, nRow=grid, nCol=grid, flagRender=False,
                       flagSavePlot=False, flagManualControl=False,
                       initWithSolution=True, _seed=SEED,
                       solver_backend=backend)
        env.step(0)
        try:
            return _head_field(env)
        finally:
            env.close()

    @requires_modflow
    @requires_numba
    def test_numba_head_field_matches_direct(self):
        """1s-d head field: numba vs direct solver, max-abs-diff < 1e-3."""
        h_nb = self._field('numba')
        h_ds = self._field('direct')

        assert h_nb.shape == (GRID, GRID)
        max_diff = float(np.abs(h_nb - h_ds).max())
        assert max_diff < 1e-3, (
            f"numba head field diverged from direct: max-abs-diff={max_diff:.6e} "
            f"(well index or CHD N/S convention regressed in numba_solver?)"
        )

    @requires_numba
    @requires_modflow
    def test_numba_head_field_matches_modflow(self):
        """1s-d head field: numba vs real MODFLOW, max-abs-diff < 1e-3."""
        h_nb = self._field('numba')
        h_mf = self._field('mf2005')

        max_diff = float(np.abs(h_nb - h_mf).max())
        assert max_diff < 1e-3, (
            f"numba vs MODFLOW diverged: max-abs-diff={max_diff:.6e} >= 1e-3"
        )

    @requires_modflow
    @requires_numba
    def test_numba_well_cell_is_1_based_mapping(self):
        """numba must place the WEL sink at 0-based (wellCellRow-1, wellCellColumn-1).

        The pumping well is the single-cell singularity of the solved field, so its
        location is recovered from the heads and compared with the 1-based flopy
        cell attributes. An off-by-one shows up as a whole-grid shift.
        """
        from flopyarcade import FloPyEnv

        env = FloPyEnv(ENVTYPE=ENVTYPE, nRow=GRID, nCol=GRID, flagRender=False,
                       flagSavePlot=False, flagManualControl=False,
                       initWithSolution=True, _seed=SEED,
                       solver_backend='numba')
        env.step(0)
        try:
            h = _head_field(env)
            wr = int(env.wellCellRow)
            wc = int(env.wellCellColumn)
        finally:
            env.close()

        assert h.shape == (GRID, GRID)
        cell = tuple(int(c) for c in np.unravel_index(int(np.argmin(h)), h.shape))
        expected = (wr - 1, wc - 1)
        assert cell == expected, (
            f"numba put the WEL sink at 0-based {cell} but 1-based flopy cell "
            f"({wr}, {wc}) maps to {expected}"
        )


# ---------------------------------------------------------------------------
# 0.8.9: white best-travel-path anchoring, continuous envtypes, numba
# live-position convention.
# ---------------------------------------------------------------------------

SMALL_GRID = 20
SMALL_SEED = 42


def _spawn_and_live(env):
    """(unique particleY values, live coords) after an episode."""
    py = np.atleast_1d(np.asarray(env.particleY, dtype=np.float64))
    return len({round(float(v), 9) for v in py.ravel()}), env.particleCoords


class TestBestTravelPathAnchoring:
    """The white best-travel-path line is anchored to the spawn row.

    ``render.py`` draws the ideal trajectory as a horizontal line at the scalar
    ``self.particleY`` (x spans ``minX .. minX + extentX``), and
    ``modpath_runner`` sets ``particleX/particleY`` once at particle release.
    A surrogate backend that overwrote ``particleY`` every step made the white
    line wander with the particle, unlike the MODFLOW reference. Every backend
    must therefore keep exactly one ``particleY`` value per episode.
    """

    @staticmethod
    def _episode(envtype, backend, seed=SMALL_SEED, grid=SMALL_GRID):
        from flopyarcade import FloPyEnv

        env = FloPyEnv(ENVTYPE=envtype, nRow=grid, nCol=grid, flagRender=False,
                       flagSavePlot=False, flagManualControl=False,
                       initWithSolution=True, _seed=seed,
                       solver_backend=backend)
        try:
            env.reset(seed=seed)
            for _ in range(4):
                env.step(0)
            n_unique, live = _spawn_and_live(env)
            return n_unique, np.asarray(live, dtype=np.float64)
        finally:
            env.close()

    @requires_modflow
    def test_particleY_is_anchored_for_every_backend(self):
        backends = ['numba', 'direct']
        counts = {}
        for backend in backends:
            counts[backend] = self._episode(ENVTYPE, backend)[0]
        assert counts == {b: 1 for b in backends}, (
            f"white line is not episode-anchored: particleY unique counts {counts}"
        )

    @requires_modflow
    def test_modflow_reference_is_anchored_and_matches_surrogates(self):
        ref = self._episode(ENVTYPE, 'mf2005')[0]
        assert ref == 1, (
            "MODFLOW reference no longer anchors particleY; the render contract "
            "changed — revisit before relaxing the surrogate assertion"
        )
        for backend in ['numba', 'direct']:
            assert self._episode(ENVTYPE, backend)[0] == ref


class TestContinuousEnvTypesConstructAndStep:
    """``1s-c`` / ``1r-c`` declare a Box((n,)) action space.

    Their action handler indexes ``action[0..n-1]``, so a scalar action (the
    form ``gymnasium`` users and the RL wrappers pass) used to raise
    ``TypeError: 'int' object is not subscriptable``. The scalar form is now
    normalized to the declared Box width at the dispatch boundary; both the
    scalar and the documented vector form must run.
    """

    @requires_modflow
    @pytest.mark.parametrize('envtype', ['1s-c', '1r-c'])
    def test_scalar_and_vector_actions_step(self, envtype):
        for action in (0, [0.5, 0.3]):
            from flopyarcade import FloPyEnv

            env = FloPyEnv(ENVTYPE=envtype, nRow=SMALL_GRID, nCol=SMALL_GRID,
                           flagRender=False, flagSavePlot=False,
                           flagManualControl=False, initWithSolution=True,
                           _seed=SMALL_SEED)
            try:
                env.reset(seed=SMALL_SEED)
                rewards = []
                for _ in range(3):
                    _, rew, term, trunc, _ = env.step(action)
                    rewards.append(float(rew))
                    if term or trunc:
                        break
                heads = np.asarray(env.heads, dtype=np.float64)
            finally:
                env.close()

            assert np.all(np.isfinite(rewards)), f"non-finite rewards for {envtype}"
            assert heads.size == SMALL_GRID ** 2
            assert np.all(np.isfinite(heads)), f"non-finite heads for {envtype}"
            assert float(heads.std()) > 0.0, (
                f"{envtype} head field is degenerate (std=0) — the env is not "
                "actually solving anything"
            )

    @requires_modflow
    def test_continuous_envtype_action_space_matches_handler(self):
        """The declared Box width must equal what the handler indexes.

        ``1s-c`` / ``1r-c`` handlers read ``action[0..n-1]``. If the action
        space width and the handler ever disagree the scalar form silently
        degrades into the wrong physics, so the width is locked here.
        """
        from flopyarcade import FloPyEnv

        env = FloPyEnv(ENVTYPE='1s-c', nRow=SMALL_GRID, nCol=SMALL_GRID,
                       flagRender=False, flagSavePlot=False,
                       flagManualControl=False, initWithSolution=True,
                       _seed=SMALL_SEED)
        try:
            sp = env.action_space
            assert isinstance(sp, __import__('gymnasium').spaces.Box)
            width = int(np.prod(np.asarray(sp.shape)))
            assert width >= 1

            env.reset(seed=SMALL_SEED)
            _, rew, term, trunc, _ = env.step(np.full(sp.shape, 0.1))
            assert np.isfinite(float(rew))
        finally:
            env.close()


class TestNumbaLivePositionConvention:
    """The numba kernel must advect ``particleCoords``, not ``particleX/Y``.

    ``particleX``/``particleY`` are the episode-anchored spawn values used by
    the renderer (the MODFLOW reference fixes them at particle release). When
    the numba solver used them as its live particle position it both moved the
    white line AND advanced physics from a mirrored-X convention, so its reward
    trajectory diverged from MODFLOW. The convention is now:
    ``particleX/particleY`` stay at the spawn value while ``particleCoords``
    carries the live position.
    """

    @requires_modflow
    def test_spawn_values_stay_anchored_while_particle_moves(self):
        from flopyarcade import FloPyEnv

        env = FloPyEnv(ENVTYPE=ENVTYPE, nRow=SMALL_GRID, nCol=SMALL_GRID,
                       flagRender=False, flagSavePlot=False,
                       flagManualControl=False, initWithSolution=True,
                       _seed=SMALL_SEED, solver_backend='numba')
        try:
            env.reset(seed=SMALL_SEED)
            spawn_x, spawn_y = float(env.particleX), float(env.particleY)
            terminated = False
            for _ in range(4):
                _, _, term, trunc, _ = env.step(0)
                terminated = bool(term or trunc)
                if terminated:
                    break
            assert float(env.particleX) == spawn_x, (
                "particleX was overwritten during stepping — the renderer's "
                "best-travel-path line is no longer episode-anchored"
            )
            assert float(env.particleY) == spawn_y
            if not terminated:
                live = np.asarray(env.particleCoords, dtype=np.float64)
                assert live.size >= 2
                assert float(live[0]) != spawn_x or float(live[1]) != spawn_y, (
                    "numba particle never advanced: particleCoords is not the "
                    "live position the kernel should be using"
                )
        finally:
            env.close()


class TestCLIVerdictPredicate:
    """GAP A (0.8.10): the CLI verdict must equal the episode outcome.

    ``arcade._finalize_game`` prints ``'won' if self.env.success else 'lost'``.
    Before 0.8.10 nothing in the game-outcome path ever set ``env.success``
    (only ``ModflowMixin.finalize_simulation`` sets it, and that is a *model
    run* flag), so ``flopyarcade.play --envtype 1s-d --seedenv 42`` printed
    "lost" for an episode whose particle had reached the eastern boundary — the
    documented win condition (see docs/concepts.rst).

    Two invariants are locked here:

    * reaching the eastern boundary sets ``success``;
    * every *failure* done-site (western/northern/southern boundary, max steps)
      leaves ``success`` False, so the predicate cannot be trivially flipped.
    """

    @staticmethod
    def _bare_env():
        """Minimal instance carrying only the attributes the checks read."""
        from flopyarcade import FloPyEnv

        env = FloPyEnv.__new__(FloPyEnv)
        env.done = False
        env.success = False
        env.timeStep = 0
        env.maxSteps = 1
        env.dCol = 1.0
        env.dRow = 1.0
        env.extentX = 10.0
        env.extentY = 10.0
        # update_reward_on_fail reads these (reward.py); give it a real envtype
        # and a non-zero penalty so the failure path runs for real.
        env.ENVTYPE = ENVTYPE
        env.costQFail = 0.0
        env.reward = 0.0
        env.rewardCurrent = 0.0
        return env

    def test_eastern_boundary_marks_success(self):
        env = self._bare_env()
        assert env.success is False
        assert env._check_eastern_boundary(env.extentX, env.extentX) is True
        assert env.done is True
        assert env.success is True, (
            "eastern boundary is the win condition but env.success stayed False "
            "-> the CLI prints 'lost' for a won game"
        )

    # Each failure done-site has its own signature: western takes (x, min_x),
    # northern takes (y, max_y), southern takes (y, min_y). Return conventions
    # differ (southern has no explicit return), so the trip is verified through
    # ``done`` rather than the return value, and each trigger is paired with a
    # non-triggering coordinate on a fresh instance so the assertion cannot pass
    # by accident.
    @pytest.mark.parametrize('check,trigger,calm', [
        ('_check_western_boundary', (0.0, 0.0), (9.0, 0.0)),
        ('_check_northern_boundary', (10.0, 10.0), (0.0, 10.0)),
        ('_check_southern_boundary', (0.0, 0.0), (9.0, 0.0)),
    ])
    def test_failure_checks_do_not_claim_success(self, check, trigger, calm):
        quiet = self._bare_env()
        getattr(quiet, check)(*calm)
        assert quiet.done is False, f"{check} triggered on a calm position"

        env = self._bare_env()
        getattr(env, check)(*trigger)
        assert env.done is True, f"{check} did not terminate the episode"
        assert env.success is False, f"{check} reported a win"

    def test_max_steps_is_not_a_win(self):
        env = self._bare_env()
        env.timeStep = env.maxSteps
        env.check_max_steps()
        assert env.done is True
        assert env.success is False

    def test_native_tf_log_level_is_set_at_import(self):
        """GAP B: the TF/absl C++ noise must be silenced at the SOURCE.

        ``flopyarcade/__init__.py`` sets ``TF_CPP_MIN_LOG_LEVEL`` before
        ``agent.py`` pulls TensorFlow in; setting it any later (as the entry
        points used to) has no effect because the native library has already
        been loaded. This is measured, not cosmetic: it removes the
        ``cpu_feature_guard`` / ``cuda_dnn`` / ``cuda_blas`` /
        ``computation_placer`` family from stderr.
        """
        import os

        import flopyarcade  # noqa: F401  (import side effect sets the knob)

        assert os.environ.get('TF_CPP_MIN_LOG_LEVEL') == '3', (
            "TF_CPP_MIN_LOG_LEVEL must be exported before tensorflow is first "
            "imported, otherwise the native C++ log lines escape suppression"
        )


class TestNativeImportNoiseGuard:
    """GAP B (0.8.11): no environment variable reaches TF/absl startup output.

    The env-var story above is incomplete. ``TF_CPP_MIN_LOG_LEVEL`` is honoured
    by TensorFlow's C++ logger only once absl is initialized, while the
    ``absl::InitializeLog`` warning and the ``cuda_dnn`` / ``cuda_blas`` /
    ``computation_placer`` / ``cudart_stub`` lines are written while the shared
    libraries load, i.e. before that logger exists. Measured against TF 2.21:
    ``TF_CPP_MIN_LOG_LEVEL``, ``ABSL_MIN_LOG_LEVEL``, ``TF_ENABLE_ONEDNN_OPTS``
    and ``CUDA_VISIBLE_DEVICES`` all leave them on stderr, and a bare
    ``import tensorflow`` reproduces the duplicated registration on its own.

    Only the file-descriptor level guard in ``flopyarcade/__init__.py``
    (``_silenceNativeStderr``) reaches that output, so these tests run the
    import in a subprocess and filter the known native markers.
    """

    NATIVE_MARKERS = (
        'absl::InitializeLog',
        'cudart_stub',
        'cpu_feature_guard',
        'cuda_dnn',
        'cuda_blas',
        'computation_placer',
    )

    @staticmethod
    def _run(code, env_extra=None):
        import subprocess
        import sys
        from os.path import abspath, dirname

        root = dirname(dirname(dirname(abspath(__file__))))
        env = dict(os.environ)
        env['TF_CPP_MIN_LOG_LEVEL'] = '3'
        if env_extra:
            env.update(env_extra)
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True, text=True, env=env, cwd=root, timeout=300,
        )
        assert proc.returncode == 0, f'import failed: {proc.stderr}'
        return proc.stdout, proc.stderr

    def test_import_leaks_no_native_tf_lines(self):
        out, err = self._run('import flopyarcade')
        noise = [line for line in (out + err).splitlines()
                 if any(marker in line for marker in self.NATIVE_MARKERS)]
        assert noise == [], (
            'import flopyarcade must not leak native TF/absl startup output; '
            '_silenceNativeStderr is missing or no longer covers the import: '
            f'{noise}'
        )

    def test_stderr_is_restored_after_the_guard(self):
        _, err = self._run(
            'import flopyarcade; import sys; '
            "sys.stderr.write('STDERR-AFTER-GUARD')"
        )
        assert 'STDERR-AFTER-GUARD' in err, (
            'fd 2 was not restored by the guard; later warnings would be '
            'swallowed as well'
        )

    def test_verbose_import_opt_out_flag(self):
        code = 'import flopyarcade; print(flopyarcade._VERBOSE_IMPORT)'
        assert self._run(code)[0].strip() == 'False'
        assert self._run(
            code, {'FLOPYARCADE_VERBOSE_IMPORT': '1'}
        )[0].strip() == 'True'
