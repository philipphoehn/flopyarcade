"""Numba JIT PCG groundwater flow solver.

Replaces MODFLOW subprocess with in-process Numba-compiled PCG iterative solver.
Zero external dependencies (no C binaries, no SciPy sparse). Valid for
single-layer, uniform-K, CHD-boundary environments (1s-d, 1s-c, 1r-d, 1r-c).

Physics: backward-Euler finite-difference discretization of
:math:`Sy/dt * (h_new - h_old) = -div(K * grad(h_new)) + q`.

The linear system is

.. code-block:: text

    A @ h_new_int = b

where

.. code-block:: text

    A has diagonal    = 4*beta + Sy/dt   (constant for uniform grid)
    off-diagonals     = -beta             (4-neighbor stencil)
    b                 = (Sy/dt)*h_old + CHD_contributions + well_source

PCG with Jacobi preconditioner (diagonal is constant → trivial M^{-1}).
Using h_old as initial guess gives 1-3 iterations for similar RHS.
"""

import numpy as np
from numba import njit

# Effective porosity used by MODPATH (prsity=0.2). Numba freezes module
# globals as compile-time constants, so @njit kernels can read it.
_EFFECTIVE_POROSITY = 0.2

# Hard cap on Pollock face crossings per particle step. Bounds the
# walk in a stagnation/divide cell. Numba freezes module globals as
# compile-time constants, so @njit kernels can read it.
_POLLOCK_MAX_CROSSINGS = 64
from time import time


@njit(cache=True)
def _pcg_matvec(x, nrow, ncol, beta_x, beta_y, alpha, chd_w, chd_e, chd_n, chd_s):
    """Compute A @ x for interior cells using inline 5-point stencil.

    LINEAR operator: CHD boundary effects are NOT included here.
    They are added to the RHS in _pcg_solve instead.
    This keeps the matvec a proper linear map (required for PCG).

    x: (nrow-2, ncol-2) interior heads
    Returns: (nrow-2, ncol-2) result
    """
    nr = nrow - 2
    nc = ncol - 2
    res = np.empty((nr, nc), dtype=np.float64)
    diag = 2.0 * beta_x + 2.0 * beta_y + alpha

    for i in range(nr):
        for j in range(nc):
            val = diag * x[i, j]

            # Interior neighbors only (CHD handled in RHS)
            if j > 0:
                val -= beta_x * x[i, j - 1]
            if j < nc - 1:
                val -= beta_x * x[i, j + 1]
            if i > 0:
                val -= beta_y * x[i - 1, j]
            if i < nr - 1:
                val -= beta_y * x[i + 1, j]

            res[i, j] = val

    return res


@njit(cache=True)
def _pcg_solve(h_old_int, nrow, ncol, beta_x, beta_y, alpha,
               chd_w, chd_e, chd_n, chd_s,
               well_i_arr, well_j_arr, well_q_arr, n_wells, tol, maxiter):
    """Solve A @ h_new = b using PCG with Jacobi preconditioner.

    Args:
        h_old_int: (nrow-2, ncol-2) previous step interior heads (used as initial guess)
        nrow, ncol: full grid dimensions
        beta_x: K / dCol^2
        beta_y: K / dRow^2
        alpha: Sy / dt
        chd_w, chd_e, chd_n, chd_s: boundary head values
        well_i_arr: (n_wells,) interior row indices of wells (-1 if on boundary)
        well_j_arr: (n_wells,) interior col indices of wells (-1 if on boundary)
        well_q_arr: (n_wells,) well flow rates
        n_wells: number of wells
        tol: relative tolerance
        maxiter: max PCG iterations

    Returns:
        h_new_int: (nrow-2, ncol-2) new interior heads
    """
    nr = nrow - 2
    nc = ncol - 2
    diag = 2.0 * beta_x + 2.0 * beta_y + alpha

    # Build RHS: b = alpha * h_old + CHD contributions + well
    b = np.empty((nr, nc), dtype=np.float64)
    for i in range(nr):
        for j in range(nc):
            b[i, j] = alpha * h_old_int[i, j]

    # CHD boundary contributions (added to RHS to keep matvec linear)
    for i in range(nr):
        b[i, 0] += beta_x * chd_w       # west boundary
        b[i, nc - 1] += beta_x * chd_e  # east boundary
    for j in range(nc):
        b[0, j] += beta_y * chd_n       # north boundary
        b[nr - 1, j] += beta_y * chd_s  # south boundary

    # Well sources (loop over all wells)
    # well_i_arr/well_j_arr are full-grid coords; convert to interior (subtract 1)
    for w in range(n_wells):
        wi = well_i_arr[w]
        wj = well_j_arr[w]
        wq = well_q_arr[w]
        if 0 <= wi < nr and 0 <= wj < nc:  # interior coords (caller already converted)
            b[wi, wj] += wq

    # Initial guess: h_old (good for similar RHS)
    x = h_old_int.copy()

    # r = b - A @ x
    Ax = _pcg_matvec(x, nrow, ncol, beta_x, beta_y, alpha, chd_w, chd_e, chd_n, chd_s)
    r = b - Ax

    # Jacobi precondition: z = r / diag (constant)
    inv_diag = 1.0 / diag
    z = r * inv_diag

    # rz = dot(r, z)
    rz = 0.0
    for i in range(nr):
        for j in range(nc):
            rz += r[i, j] * z[i, j]

    # Check initial residual
    b_norm = 0.0
    for i in range(nr):
        for j in range(nc):
            b_norm += b[i, j] * b[i, j]
    b_norm = np.sqrt(b_norm)
    r_norm = np.sqrt(rz * inv_diag)  # ||r|| = sqrt(rz/diag) since z=r/diag

    if r_norm < tol * b_norm:
        return x

    # p = z
    p = z.copy()

    for k in range(maxiter):
        # Ap = A @ p
        Ap = _pcg_matvec(p, nrow, ncol, beta_x, beta_y, alpha, chd_w, chd_e, chd_n, chd_s)

        # pAp = dot(p, Ap)
        pAp = 0.0
        for i in range(nr):
            for j in range(nc):
                pAp += p[i, j] * Ap[i, j]

        if pAp == 0.0:
            break

        # alpha_k = rz / pAp
        ak = rz / pAp

        # x += alpha_k * p
        for i in range(nr):
            for j in range(nc):
                x[i, j] += ak * p[i, j]

        # r -= alpha_k * Ap
        for i in range(nr):
            for j in range(nc):
                r[i, j] -= ak * Ap[i, j]

        # Check convergence
        r_norm = 0.0
        for i in range(nr):
            for j in range(nc):
                r_norm += r[i, j] * r[i, j]
        r_norm = np.sqrt(r_norm)

        if r_norm < tol * b_norm:
            break

        # z = r / diag
        z = r * inv_diag

        # rz_new = dot(r, z)
        rz_new = 0.0
        for i in range(nr):
            for j in range(nc):
                rz_new += r[i, j] * z[i, j]

        # beta_k = rz_new / rz
        bk = rz_new / rz
        rz = rz_new

        # p = z + beta_k * p
        for i in range(nr):
            for j in range(nc):
                p[i, j] = z[i, j] + bk * p[i, j]

    return x


@njit(cache=True)
def _pollock_head(h_int, i, j, nrow, ncol, chd_w, chd_e, chd_n, chd_s):
    """Head at full-grid cell (i, j) with the true-CHD boundary fallback.

    Out-of-range neighbours take the TRUE constant-head value. Clamping them
    onto the nearest interior cell collapses h_w onto h_c at boundary-adjacent
    cells and halves the gradient (direct_solver uses this same fallback).

    i and j may sit one cell OUTSIDE the grid, which a Pollock face walk
    reaches by design, and the j tests come first so a j one past the east
    edge cannot alias into the next row.
    """
    if j <= 0:
        return chd_w
    if j >= ncol - 1:
        return chd_e
    if i <= 0:
        return chd_n
    if i >= nrow - 1:
        return chd_s
    return h_int[i - 1, j - 1]


@njit(cache=True)
def _advect_particle_kernel(h_int, px, py, nrow, ncol, K, dRow, dCol, dt,
                            extentX, extentY,
                            chd_w=0.0, chd_e=0.0, chd_n=0.0, chd_s=0.0,
                            collect=False):
    """MODPATH-style Pollock (1989) semi-analytical face tracking.

    Inside one cell the seepage velocity is CONSTANT, so the particle is
    advanced analytically to the face it leaves instead of by one Euler jump:

        t_face = distance_to_face / v_face
        f      = min(t_x, t_y, remaining_dt)

    After a crossing the walk continues in the ADJACENT cell using THAT cell's
    gradient, so a step may cross several faces instead of one long chord.

    Velocity is the CENTERED 4-point gradient (the pre-Pollock stencil), NOT a
    one-sided face flux. Settled by measurement on the 25x25 1s-d reference:
    centered-inside-the-face-walk reproduces the pre-Pollock step-0 reward gap
    exactly (1.9843e-04), while a one-sided MODPATH face flux doubles it
    (4.2883e-04) and the faithful half-cell form truncates the episode.

    Cell indices are carried across iterations instead of being re-derived from
    the float position: a particle sitting exactly on a cell face has zero
    time-to-face there, and re-deriving the cell from that position can pick a
    neighbour whose velocity points back through the same face, trapping the
    particle (measured: every later step moved exactly 0.000000).

    This is the SAME scheme as DirectSolverMixin._direct_advect_particle, so
    the two backends stay interchangeable.

    h_int: (nrow-2, ncol-2) interior heads
    px, py: particle position in model coords
    chd_w, chd_e, chd_n, chd_s: constant-head boundary values, with chd_n on
        array row 0 and chd_s on the last row (the same mapping _pcg_solve and
        the caller use). Production callers MUST pass the solved CHD values;
        the zero defaults exist only so this private kernel's older
        11-argument call sites stay valid, and no production path relies on
        them (the single solver caller passes the real boundary heads).
    collect: when True the face-crossing vertices are STORED into cx/cy.
        numba folds this literal, so collect=False compiles the stores away.

    Returns: (px_new, py_new, cx, cy, n_cross) ALWAYS -- see the buffer note
        below for why this cannot be conditional. The Python wrapper
        _advect_particle trims it back to (px_new, py_new) unless the caller
        passes collect=True.
    """
    n_e = _EFFECTIVE_POROSITY
    km = K / n_e
    last_row = nrow - 1
    last_col = ncol - 1

    x = px
    y = py
    rem = dt

    # MODPATH records ONE vertex per face crossing, not one chord per step.
    # These buffers are allocated UNCONDITIONALLY on purpose. An njit function
    # has ONE static return type, so branching on `collect` to return a
    # 2-tuple on one path and a 5-tuple on the other is a hard TypingError
    # ("Can't unify return type from the following types", measured on numba
    # 0.68.0 / numpy 2.5.5 with cache=True). Only the STORES are guarded by
    # the collect literal, which numba constant-folds per specialisation, and
    # the Python wrapper below trims the tuple for collect=False callers.
    cx = np.empty(_POLLOCK_MAX_CROSSINGS, dtype=np.float64)
    cy = np.empty(_POLLOCK_MAX_CROSSINGS, dtype=np.float64)
    n_cross = 0

    # MODFLOW numbers rows 1..nrow from NORTH to south, so array row 0 is the
    # northern edge (y = extentY) and the array row of a particle at height py
    # is nrow-1-int(py/dRow). Indexing with int(py/dRow) instead evaluates the
    # stencil in a mirror-image row (row 15 vs row 9 at the spawn cell).
    col = int(px / dCol)
    row = nrow - 1 - int(py / dRow)
    if col < 0:
        col = 0
    elif col > last_col:
        col = last_col
    if row < 0:
        row = 0
    elif row > last_row:
        row = last_row

    for _it in range(_POLLOCK_MAX_CROSSINGS):
        # Center read goes through the same fallback getter: a face walk can
        # place the particle on a ring cell, which has no interior slot.
        h_c = _pollock_head(h_int, row, col, nrow, ncol,
                            chd_w, chd_e, chd_n, chd_s)
        h_e = _pollock_head(h_int, row, col + 1, nrow, ncol,
                            chd_w, chd_e, chd_n, chd_s)
        h_w = _pollock_head(h_int, row, col - 1, nrow, ncol,
                            chd_w, chd_e, chd_n, chd_s)
        h_n = _pollock_head(h_int, row - 1, col, nrow, ncol,
                            chd_w, chd_e, chd_n, chd_s)
        h_s = _pollock_head(h_int, row + 1, col, nrow, ncol,
                            chd_w, chd_e, chd_n, chd_s)

        # Seepage (pore) velocity: MODPATH advects v = q / n_e, not the bare
        # Darcy flux q = -K*grad(h). Advecting with q alone moves n_e times too
        # slowly per step.
        vx = -km * (h_e - h_w) / (2.0 * dCol)
        vy = -km * (h_n - h_s) / (2.0 * dRow)

        # Time to leave this cell. y grows north and row 0 is the north edge,
        # so a northward velocity heads for the cell's TOP face and DEcreases
        # the array row.
        xlo = col * dCol
        ylo = (last_row - row) * dRow
        tx = 1e300
        ty = 1e300
        if vx > 0.0:
            tx = (xlo + dCol - x) / vx
        elif vx < 0.0:
            tx = (x - xlo) / (-vx)
        if vy > 0.0:
            ty = (ylo + dRow - y) / vy
        elif vy < 0.0:
            ty = (y - ylo) / (-vy)

        f = tx if tx < ty else ty
        if not (f > 0.0):
            # Zero or negative time-to-face: stagnation/divide cell, or a cell
            # whose flow points back through the face just crossed. Stop rather
            # than oscillate; the caller clips to the active box.
            break
        if f >= rem:
            x += vx * rem
            y += vy * rem
            break

        x += vx * f
        y += vy * f
        rem -= f

        # MODPATH emits ONE vertex per face crossing, so record the point here:
        # the walk has just landed ON the face and the cell state has not
        # advanced yet. The caller supplies the step start and the clipped
        # endpoint, giving [start, crossings..., end] rather than MODPATH's own
        # [start, start, crossings..., end, end]. The dropped endpoint
        # duplicates are provably neutral: calculatePathLength (env_base.py)
        # sums sqrt(dx**2 + dy**2) over i=1..n-1, so a zero-length segment
        # contributes exactly 0.0.
        if collect:
            cx[n_cross] = x
            cy[n_cross] = y
            n_cross += 1

        # Advance the cell state across the face.
        if tx < ty:
            if vx > 0.0:
                col += 1
            elif vx < 0.0:
                col -= 1
            if col < 0 or col > last_col:
                break
        else:
            if vy > 0.0:
                row -= 1
            elif vy < 0.0:
                row += 1
            if row < 0 or row > last_row:
                break

    # Clip to domain. The caller then clips to the ACTIVE-CELL box.
    if x < 0.0:
        x = 0.0
    if x > extentX:
        x = extentX
    if y < 0.0:
        y = 0.0
    if y > extentY:
        y = extentY

    return x, y, cx, cy, n_cross


def _advect_particle(h_int, px, py, nrow, ncol, K, dRow, dCol, dt,
                     extentX, extentY,
                     chd_w=0.0, chd_e=0.0, chd_n=0.0, chd_s=0.0,
                     collect=False):
    """Python front end for the njit kernel _advect_particle_kernel.

    Exists only to preserve the historical (px_new, py_new) return contract.
    An njit function cannot return a variable-length Python list and cannot
    unify two different tuple shapes across a branch, so the kernel always
    returns (px_new, py_new, cx, cy, n_cross) and THIS function trims it:

        collect=False -> (px_new, py_new)
        collect=True  -> (px_new, py_new, cx, cy, n_cross)

    cx/cy are length-_POLLOCK_MAX_CROSSINGS buffers; only the first n_cross
    entries are meaningful. The extra Python frame costs about a microsecond
    per particle step, i.e. far below the PCG solve it wraps.

    See _advect_particle_kernel for the physics, the velocity scheme and the
    north-origin row convention; the arguments are passed through unchanged.
    """
    x_new, y_new, cx, cy, n_cross = _advect_particle_kernel(
        h_int, px, py, nrow, ncol, K, dRow, dCol, dt,
        extentX, extentY, chd_w, chd_e, chd_n, chd_s, collect,
    )
    if collect:
        return x_new, y_new, cx, cy, n_cross
    return x_new, y_new


class NumbaSolverMixin:
    """Mixin providing `run_numba_solver()` as a drop-in for `runMODFLOW()`.

    Uses Numba JIT PCG with inline 5-point stencil.
    Zero external dependencies. No fill-in. O(N x iterations) per solve.
    """

    def _numba_setup(self):
        """Compute solver constants (called once at first step)."""
        nrow = self.nRow
        ncol = self.nCol

        # Extract K and S from the FloPy model's LPF package
        K = 0.05  # fallback
        S = 0.15  # fallback (specific yield for unconfined)
        if hasattr(self, 'mf') and self.mf is not None:
            try:
                lpf = self.mf.get_package('lpf')
                if lpf is not None:
                    if lpf.hk is not None:
                        K = float(lpf.hk.array[0, 0, 0])
                    M = 50.0
                    if hasattr(self, 'zTop') and hasattr(self, 'zBot'):
                        M = float(self.zTop) - float(self.zBot)
                    if lpf.ss is not None:
                        S = float(lpf.ss.array[0, 0, 0]) * M
                    elif hasattr(lpf, 'sy') and lpf.sy is not None:
                        if hasattr(lpf.sy, 'array'):
                            S = float(lpf.sy.array[0, 0, 0])
                        else:
                            S = float(lpf.sy)
            except Exception:
                pass

        Sy = S  # storage coefficient (confined: SS*M, unconfined: Sy)
        dt = self.dt if hasattr(self, 'dt') and self.dt else 1.0
        dRow = self.dRow
        dCol = self.dCol

        self._nb_M = M
        self._nb_K = K
        self._nb_Sy = Sy
        self._nb_dt = dt
        self._nb_dRow = dRow
        self._nb_dCol = dCol
        self._nb_beta_x = (K * M) / (dCol * dCol)  # x-direction (col), T/dx^2
        self._nb_beta_y = (K * M) / (dRow * dRow)  # y-direction (row), T/dy^2
        self._nb_alpha = Sy / dt
        self._nb_nrow = nrow
        self._nb_ncol = ncol
        self._nb_h_prev = None  # (nrow-2, ncol-2) interior heads
        self._nb_ready = True

        # Pre-allocate working arrays to avoid re-allocation
        nr = nrow - 2
        nc = ncol - 2
        self._nb_nr = nr
        self._nb_nc = nc

    def run_numba_solver(self):
        """Drop-in replacement for runMODFLOW() + runMODPATH() + evaluateParticleTracking()."""
        t_start = time()

        if not hasattr(self, '_nb_ready') or not self._nb_ready:
            self._numba_setup()

        nr = self._nb_nr
        nc = self._nb_nc
        beta_x = self._nb_beta_x
        beta_y = self._nb_beta_y
        alpha = self._nb_alpha
        K = self._nb_K
        dRow = self._nb_dRow
        dCol = self._nb_dCol
        dt = self._nb_dt

        # CHD values
        chd_w = self.headSpecWest
        chd_e = self.headSpecEast
        chd_n = self.actionValueSouth
        chd_s = self.actionValueNorth

        # Collect all wells (main + helpers) as numpy arrays for Numba
        well_rows = []
        well_cols = []
        well_rates = []
        # Main well
        wr = self.wellCellRow
        wc = self.wellCellColumn
        if wr >= 1 and wr <= self.nRow - 2 and wc >= 1 and wc <= self.nCol - 2:
            well_rows.append(wr - 2)
            well_cols.append(wc - 2)
            well_rates.append(self.wellQ)
        # Helper wells
        if hasattr(self, 'helperWells') and self.helperWells:
            n_hw = getattr(self, 'nHelperWells', 0)
            for i in range(1, n_hw + 1):
                hr = self.helperWells.get(f'r{i}')
                hc = self.helperWells.get(f'c{i}')
                hq = self.helperWells.get(f'wellQ{i}')
                if hr is not None and hc is not None and hq is not None:
                    if 1 <= hr <= self.nRow - 2 and 1 <= hc <= self.nCol - 2:
                        well_rows.append(hr - 2)
                        well_cols.append(hc - 2)
                        well_rates.append(hq)
        n_wells = len(well_rows)
        if n_wells > 0:
            well_i_arr = np.array(well_rows, dtype=np.int64)
            well_j_arr = np.array(well_cols, dtype=np.int64)
            well_q_arr = np.array(well_rates, dtype=np.float64)
            # Volumetric rate -> specific discharge: the matrix rows are
            # MODFLOW's cell equations divided by the cell area (conductance
            # = K*M/dx^2, storage = Sy/dt), so Q [L^3/T] must enter as
            # Q / (dRow * dCol) [L/T]. Raw Q over-strengthens the sink by
            # 1/(dRow*dCol). At 100x100 that factor is 1.0, which hid the
            # defect from 100x100 parity checks.
            well_q_arr = well_q_arr / (self._nb_dRow * self._nb_dCol)
        else:
            well_i_arr = np.array([], dtype=np.int64)
            well_j_arr = np.array([], dtype=np.int64)
            well_q_arr = np.array([], dtype=np.float64)

        # Previous heads (interior)
        if self._nb_h_prev is None:
            # First step: use starting head
            if hasattr(self, 'strt'):
                h_full = self.strt[0]  # (nrow, ncol)
            else:
                h_full = np.ones((self.nRow, self.nCol), dtype=np.float64)
            h_prev_int = h_full[1:-1, 1:-1].copy()
        else:
            h_prev_int = self._nb_h_prev

        # Solve with Numba PCG
        h_new_int = _pcg_solve(
            h_prev_int, self.nRow, self.nCol, beta_x, beta_y, alpha,
            chd_w, chd_e, chd_n, chd_s,
            well_i_arr, well_j_arr, well_q_arr, n_wells,
            1e-8, 200
        )

        # Reconstruct full head field
        h_full = np.zeros((self.nRow, self.nCol), dtype=np.float64)
        h_full[1:-1, 1:-1] = h_new_int

        # Fill boundaries
        h_full[:, 0] = chd_w
        h_full[:, -1] = chd_e
        h_full[0, :] = chd_n
        h_full[-1, :] = chd_s

        h_3d = h_full.reshape(1, self.nRow, self.nCol)

        # Advect particle. Read the live position from particleCoords:
        # particleX/particleY hold the episode-anchored spawn values that
        # modpath_runner (the MODFLOW reference) fixes at particle release
        # and never overwrites, so they must not drive the physics position.
        px, py = self.particleCoords[0], self.particleCoords[1]
        px_new, py_new, cx, cy, n_cross = _advect_particle(
            h_new_int, px, py,
            self.nRow, self.nCol, K, dRow, dCol, dt,
            self.extentX, self.extentY,
            chd_w, chd_e, chd_n, chd_s,
            collect=True
        )

        # Clip to the ACTIVE-CELL extent, matching the direct solver and the
        # MODPATH reference: ibound <= 0 cells are impassable, so crediting
        # displacement inside them inflates the path length (and the reward).
        # Done at the call site so the njit kernel signature is unchanged.
        xmin, xmax, ymin, ymax = self.surrogate_active_box()
        px_new = max(xmin, min(xmax, px_new))
        py_new = max(ymin, min(ymax, py_new))
        # Clip every recorded crossing with the SAME box as the endpoint, so a
        # vertex can never claim travel inside an impassable ibound <= 0 cell
        # that the endpoint itself was denied (MODPATH never enters one).
        cx = np.clip(cx[:n_cross], xmin, xmax)
        cy = np.clip(cy[:n_cross], ymin, ymax)

        # Update state (particleX/particleY stay spawn-anchored, as modpath_runner does)
        self.particleCoords = [px_new, py_new, self.particleZ]

        # MODPATH-style vertex list for this step: [start, crossings..., end].
        # MODPATH's own format duplicates both endpoints ([start, start, ...,
        # end, end]); those duplicates are deliberately dropped because they
        # contribute EXACTLY zero to calculatePathLength, which sums
        # sqrt(dx**2 + dy**2) over consecutive pairs. When n_cross == 0 this
        # reduces bit-identically to the previous 2-point chord array.
        #
        # z MUST carry the same length as x and y: render.py builds polylines
        # from trajectories['x']/['y'] indexed against 'z', so a shorter z
        # desynchronises every polyline.
        xs = np.concatenate(([float(px)], cx, (float(px_new),)))
        ys = np.concatenate(([float(py)], cy, (float(py_new),)))
        zs = np.full(xs.shape[0], self.particleZ, dtype=np.float64)

        self.trajectories['x'].append(xs)
        self.trajectories['y'].append(ys)
        self.trajectories['z'].append(zs)

        self.heads = h_3d
        self.times = [1.0]
        self.success_modflow = True
        self.buff = ''
        self.t_simulate = time() - t_start

        # Store for next step
        self._nb_h_prev = h_new_int.copy()

    def numba_reset(self):
        """Reset solver state for new episode."""
        self._nb_h_prev = None
        self._nb_ready = False
