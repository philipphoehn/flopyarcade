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
def _advect_particle(h_int, px, py, nrow, ncol, K, dRow, dCol, dt, extentX, extentY):
    """Euler advection: v = -K * grad(h), x += v*dt.

    h_int: (nrow-2, ncol-2) interior heads
    px, py: particle position in model coords
    Returns: (px_new, py_new)
    """
    nr = nrow - 2
    nc = ncol - 2

    # Convert to cell indices (full grid)
    col_f = px / dCol
    row_f = py / dRow

    col = int(col_f)  # 0-based full grid col
    row = int(row_f)  # 0-based full grid row

    # Clamp to interior (1..nrow-2, 1..ncol-2 in full grid)
    col = max(1, min(col, ncol - 2))
    row = max(1, min(row, nrow - 2))

    # Interior indices
    ii = row - 1  # 0-based interior row
    jj = col - 1  # 0-based interior col

    # Get 4 neighbor heads for central difference
    def _get_h(i, j):
        # i, j are full grid indices
        ii2 = i - 1
        jj2 = j - 1
        if ii2 < 0:
            ii2 = 0
        if ii2 >= nr:
            ii2 = nr - 1
        if jj2 < 0:
            jj2 = 0
        if jj2 >= nc:
            jj2 = nc - 1
        return h_int[ii2, jj2]

    h_c = h_int[ii, jj]
    h_e = _get_h(row, col + 1)
    h_w = _get_h(row, col - 1)
    h_n = _get_h(row - 1, col)
    h_s = _get_h(row + 1, col)

    dh_dx = (h_e - h_w) / (2.0 * dCol)
    dh_dy = (h_n - h_s) / (2.0 * dRow)

    # Seepage (pore) velocity: MODPATH advects v = q / n_e, not the bare Darcy
    # flux q = -K*grad(h). Advecting with q alone moves n_e times too slowly.
    n_e = _EFFECTIVE_POROSITY
    vx = -(K / n_e) * dh_dx
    vy = -(K / n_e) * dh_dy

    x_new = px + vx * dt
    y_new = py + vy * dt

    # Clip to domain
    if x_new < 0.0:
        x_new = 0.0
    if x_new > extentX:
        x_new = extentX
    if y_new < 0.0:
        y_new = 0.0
    if y_new > extentY:
        y_new = extentY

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
        px_new, py_new = _advect_particle(
            h_new_int, px, py,
            self.nRow, self.nCol, K, dRow, dCol, dt,
            self.extentX, self.extentY
        )

        # Update state (particleX/particleY stay spawn-anchored, as modpath_runner does)
        self.particleCoords = [px_new, py_new, self.particleZ]

        self.trajectories['x'].append(np.array([px, px_new]))
        self.trajectories['y'].append(np.array([py, py_new]))
        self.trajectories['z'].append(np.array([self.particleZ, self.particleZ]))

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
