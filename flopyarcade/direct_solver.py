"""Direct pre-factorized groundwater flow solver.

Replaces MODFLOW subprocess with in-process SciPy sparse LU solve.
Valid for: single-layer, uniform-K, CHD-boundary environments (1s-d, 1s-c, 1r-d, 1r-c).

Physics: Backward-Euler finite-difference discretization of
    Sy/dt * (h_new - h_old) = -div(K * grad(h_new)) + q
which gives the linear system:
    A @ h_new = (Sy/dt) * h_old + b_chd + b_well

A is constant (depends only on grid + K + Sy/dt), so we factorize once.
"""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import splu
from time import time
from copy import copy


class DirectSolverMixin:
    """Mixin providing `run_direct_solver()` as a drop-in for `runMODFLOW()`.

    Expected attributes on self (set by env_base / modflow_runner):
        nLay, nRow, nCol  – grid dimensions
        dRow, dCol        – cell sizes (delr, delc)
        hk                – hydraulic conductivity (uniform)
        Sy                – specific yield (0.15)
        dt                – timestep (periodLength, 1.0)
        periodSteps       – timesteps per episode (11)
        headSpecWest, headSpecEast  – CHD values
        actionValueSouth, actionValueNorth – CHD values
        wellCellLayer, wellCellColumn, wellCellRow – 0-based well cell
        wellQ             – well flow rate (negative = pumping)
        extentX, extentY  – domain extent
        minX, minY        – domain origin
        zBot, zTop        – vertical extent
        particleX, particleY, particleZ – particle position
        trajectories      – dict of position lists
        timeStep          – current step index (0-based)
        ENVTYPE           – environment type string
    """

    def _direct_build_matrix(self):
        """Build and factorize the constant coefficient matrix A.

        For 1s-d: all 4 boundaries are CHD (ibound=-1).
        Interior cells: rows 1..nRow-2, cols 1..nCol-2.
        """
        nrow, ncol = self.nRow, self.nCol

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

        Sy = S
        dt = self.dt if hasattr(self, 'dt') and self.dt else 1.0
        dRow = self.dRow  # delr
        dCol = self.dCol  # delc

        # Transmissivity T = K * M (aquifer thickness)
        # M = zTop - zBot
        M = 50.0
        if hasattr(self, 'zTop') and hasattr(self, 'zBot'):
            M = float(self.zTop) - float(self.zBot)
        Tx = K * M  # transmissivity (same in x and y for isotropic K)
        Ty = K * M

        # Interior mask: exclude all boundary cells
        N = nrow * ncol
        int_mask = np.ones(N, dtype=bool)
        # Row boundaries (top and bottom)
        int_mask[0 * ncol:(0 + 1) * ncol] = False       # row 0
        int_mask[(nrow - 1) * ncol:(nrow) * ncol] = False  # row nrow-1
        # Col boundaries (left and right)
        for r in range(nrow):
            int_mask[r * ncol + 0] = False
            int_mask[r * ncol + (ncol - 1)] = False

        int_idx = np.where(int_mask)[0]
        Nint = len(int_idx)

        # Mapping: flat index → interior index
        flat_to_int = np.full(N, -1, dtype=np.int32)
        for i, f in enumerate(int_idx):
            flat_to_int[f] = i

        # Build A (LIL for easy construction)
        A = lil_matrix((Nint, Nint))
        self._b_chd = np.zeros(Nint)  # constant CHD contribution (values change per episode)

        # Correct physics: beta = T/dx² where T = K*M (transmissivity)
        # For uniform grid (dRow == dCol == dx): beta = K*M/dx²
        if dRow == dCol:
            beta_x = (K * M) / (dRow ** 2)
            beta_y = beta_x
        else:
            beta_x = (K * M) / (dRow ** 2)  # x-direction (col)
            beta_y = (K * M) / (dCol ** 2)  # y-direction (row)
        diag_val = 2.0 * beta_x + 2.0 * beta_y + Sy / dt

        for ii, flat in enumerate(int_idx):
            r = flat // ncol
            c = flat % ncol

            # West neighbor (c-1)
            if c - 1 == 0:
                pass  # CHD: no off-diagonal, contribution in RHS
            else:
                j = flat_to_int[r * ncol + (c - 1)]
                if j >= 0:
                    A[ii, j] = -beta_x

            # East neighbor (c+1)
            if c + 1 == ncol - 1:
                pass  # CHD
            else:
                j = flat_to_int[r * ncol + (c + 1)]
                if j >= 0:
                    A[ii, j] = -beta_x

            # North neighbor (r-1)
            if r - 1 == 0:
                pass  # CHD
            else:
                j = flat_to_int[(r - 1) * ncol + c]
                if j >= 0:
                    A[ii, j] = -beta_y

            # South neighbor (r+1)
            if r + 1 == nrow - 1:
                pass  # CHD
            else:
                j = flat_to_int[(r + 1) * ncol + c]
                if j >= 0:
                    A[ii, j] = -beta_y

            # Diagonal: ALWAYS 4*beta + alpha (unchanged by CHD neighbors)
            A[ii, ii] = diag_val

        A = A.tocsr()

        # Factorize (one-time cost ~20ms for 9604x9604)
        self._direct_lu = splu(A.tocsc())

        # Store metadata
        self._direct_Nint = Nint
        self._direct_beta_x = beta_x
        self._direct_beta_y = beta_y
        self._direct_flat_to_int = flat_to_int
        self._direct_int_idx = int_idx
        self._direct_int_mask = int_mask
        self._direct_K = K
        self._direct_Sy = Sy
        self._direct_dt = dt
        self._direct_chd = (0.0, 0.0, 0.0, 0.0)
        # Effective porosity for particle advection; must match MODPATH prsity.
        self._direct_porosity = float(getattr(self, '_surrogate_porosity', 0.2))
        self._direct_Tx = Tx
        self._direct_Ty = Ty
        self._direct_nrow = nrow
        self._direct_ncol = ncol
        self._direct_head_field = None  # will be set after first solve

        # Store which interior cells are adjacent to each CHD boundary
        # for efficient RHS computation
        self._chd_west_cells = []   # (ii, head_value_slot)
        self._chd_east_cells = []
        self._chd_north_cells = []
        self._chd_south_cells = []

        for ii, flat in enumerate(int_idx):
            r = flat // ncol
            c = flat % ncol
            if c == 1:      # adjacent to west boundary (col 0)
                self._chd_west_cells.append(ii)
            if c == ncol - 2:  # adjacent to east boundary (col ncol-1)
                self._chd_east_cells.append(ii)
            if r == 1:      # adjacent to north boundary (row 0)
                self._chd_north_cells.append(ii)
            if r == nrow - 2:  # adjacent to south boundary (row nrow-1)
                self._chd_south_cells.append(ii)

        # Convert to arrays for vectorized RHS
        self._chd_west_cells = np.array(self._chd_west_cells, dtype=np.int32)
        self._chd_east_cells = np.array(self._chd_east_cells, dtype=np.int32)
        self._chd_north_cells = np.array(self._chd_north_cells, dtype=np.int32)
        self._chd_south_cells = np.array(self._chd_south_cells, dtype=np.int32)

        self._direct_built = True

    def _collect_wells(self):
        """Collect all wells (main + helper) as list of (flat_idx, q) pairs."""
        wells = []
        # Main well: wellCellRow/Column are 1-based (flopy cell convention),
        # same as MODFLOW's WEL6 conversion (wellCellRow - 1, wellCellColumn - 1)
        wr = self.wellCellRow - 1
        wc = self.wellCellColumn - 1
        well_flat = wr * self.nCol + wc
        if 0 <= well_flat < self.nRow * self.nCol:
            wells.append((well_flat, self.wellQ))
        # Helper wells
        if hasattr(self, 'helperWells') and self.helperWells:
            n_hw = getattr(self, 'nHelperWells', 0)
            for i in range(1, n_hw + 1):
                hr = self.helperWells.get(f'r{i}')
                hc = self.helperWells.get(f'c{i}')
                hq = self.helperWells.get(f'wellQ{i}')
                if hr is not None and hc is not None and hq is not None:
                    hflat = hr * self.nCol + hc
                    if 0 <= hflat < self.nRow * self.nCol:
                        wells.append((hflat, hq))
        return wells

    def _direct_solve_step(self, h_old_flat, wells,
                           chd_west, chd_east, chd_north, chd_south):
        """Solve one timestep: A @ h_new = Sy/dt * h_old + b_chd + b_wells.

        Args:
            h_old_flat: (Nint,) previous heads (interior cells only)
            wells: list of (flat_idx, q) pairs for all wells
            chd_west, chd_east, chd_north, chd_south: boundary head values

        Returns:
            h_new: (Nint,) new heads (interior cells only)
        """
        Sy = self._direct_Sy
        dt = self._direct_dt
        Tx = self._direct_Tx
        Ty = self._direct_Ty

        # RHS = Sy/dt * h_old
        b = (Sy / dt) * h_old_flat

        # Add CHD contributions (vectorized)
        b[self._chd_west_cells] += self._direct_beta_x * chd_west
        b[self._chd_east_cells] += self._direct_beta_x * chd_east
        b[self._chd_north_cells] += self._direct_beta_y * chd_north
        b[self._chd_south_cells] += self._direct_beta_y * chd_south

        # Add well sources (main + helpers)
        for wflat, wq in wells:
            if wflat < len(self._direct_flat_to_int):
                wi = self._direct_flat_to_int[wflat]
                if wi >= 0:
                    b[wi] += wq

        # Solve
        h_new = self._direct_lu.solve(b)
        return h_new

    def _direct_advect_particle(self, h_int, particle_x, particle_y, dt):
        """Euler advection of particle using head gradient.

        v = -K * grad(h)
        x_new = x + vx * dt
        y_new = y + vy * dt

        Args:
            h_int: (Nint,) interior heads
            particle_x, particle_y: current position (model coordinates)
            dt: timestep

        Returns:
            (x_new, y_new)
        """
        nrow = self._direct_nrow
        ncol = self._direct_ncol
        K = self._direct_K
        dRow = self.dRow  # delr (row size in y-direction)
        dCol = self.dCol  # delc (col size in x-direction)

        # Convert particle position to cell indices
        # Display coords: x in [0, extentX), y in [0, extentY) (y=0 is south)
        # Grid: col = x/dCol, row = nrow-1-y/dRow (row 0 = north = y=extentY)
        col_f = particle_x / dCol
        row_f = nrow - 1 - int(particle_y / dRow)

        col = int(col_f)
        row = row_f

        # Clamp to interior
        col = max(1, min(col, ncol - 2))
        row = max(1, min(row, nrow - 2))

        # Get head at 4 neighbors for central difference
        def get_head(r, c):
            flat = r * ncol + c
            idx = self._direct_flat_to_int[flat]
            if idx >= 0:
                return h_int[idx]
            # Boundary cell: use the true CHD head. Clamping to the nearest
            # interior head zeroed the boundary-parallel gradient term, which
            # made advection too slow for particles sitting on a CHD boundary.
            chd_w, chd_e, chd_n, chd_s = self._direct_chd
            if c <= 0:
                return chd_w
            if c >= ncol - 1:
                return chd_e
            if r <= 0:
                return chd_n
            return chd_s

        # Central difference gradient
        h_c = get_head(row, col)
        h_e = get_head(row, col + 1)
        h_w = get_head(row, col - 1)
        h_n = get_head(row - 1, col)
        h_s = get_head(row + 1, col)

        dh_dx = (h_e - h_w) / (2.0 * dCol)
        dh_dy = (h_n - h_s) / (2.0 * dRow)

        # Seepage (pore) velocity. MODPATH advects with v = q / n_e, where
        # q = -K*grad(h) is the Darcy flux (specific discharge) and n_e is the
        # effective porosity (MODPATH prsity=0.2). Advecting with the bare Darcy
        # flux made the surrogate particle travel n_e times too slowly per step.
        n_e = self._direct_porosity
        vx = -(K / n_e) * dh_dx
        vy = -(K / n_e) * dh_dy

        # Euler step
        x_new = particle_x + vx * dt
        y_new = particle_y + vy * dt

        return x_new, y_new

    def run_direct_solver(self):
        """Drop-in replacement for runMODFLOW() + runMODPATH() + evaluateParticleTracking().

        Solves the flow equation using pre-factorized matrix and advects
        the particle using Euler method.
        """
        t_start = time()

        # Build matrix on first call
        if not hasattr(self, '_direct_built') or not self._direct_built:
            self._direct_build_matrix()

        # Get CHD boundary values (handles all env types: 1s-d, 2s-d, 3s-d)
        chd_west = self.headSpecWest
        chd_east = self.headSpecEast
        # MODFLOW binds array row 0 to actionValueSouth and the last row to
        # actionValueNorth (env_base.py: strt[:, 0] / strt[:, -1]), i.e. its
        # "north" value lives on the LAST row. Bind by array row for parity.
        chd_north = getattr(self, 'actionValueSouth', getattr(self, 'headSpecSouth', self.headSpecWest))
        chd_south = getattr(self, 'actionValueNorth', getattr(self, 'headSpecNorth', self.headSpecEast))

        # Collect all wells (main + helpers)
        wells = self._collect_wells()

        # Get previous heads (interior)
        if not hasattr(self, '_direct_h_prev') or self._direct_h_prev is None:
            # First step: use starting head (strt)
            h_full = self.strt if hasattr(self, 'strt') else np.ones((1, self.nRow, self.nCol), dtype=np.float64)
            h_flat = h_full.flatten()
            h_prev_int = h_flat[self._direct_int_idx]
        else:
            h_prev_int = self._direct_h_prev

        # Solve
        h_new_int = self._direct_solve_step(
            h_prev_int, wells,
            chd_west, chd_east, chd_north, chd_south
        )

        # Reconstruct full head field (1, nRow, nCol)
        h_full = np.zeros(1 * self.nRow * self.nCol, dtype=np.float64)
        h_full[self._direct_int_idx] = h_new_int

        # Fill boundary cells with CHD values
        for r in range(self.nRow):
            # West (col 0)
            h_full[r * self.nCol + 0] = chd_west
            # East (col nCol-1)
            h_full[r * self.nCol + (self.nCol - 1)] = chd_east
        for c in range(self.nCol):
            # North (row 0)
            h_full[0 * self.nCol + c] = chd_north
            # South (row nRow-1)
            h_full[(self.nRow - 1) * self.nCol + c] = chd_south

        # Store CHD heads for the advection gradient stencil (boundary cells).
        self._direct_chd = (
            float(np.mean(chd_west)), float(np.mean(chd_east)),
            float(np.mean(chd_north)), float(np.mean(chd_south)),
        )
        h_3d = h_full.reshape(1, self.nRow, self.nCol)

        # Advect particle (use particleCoords which are in display/standard space)
        px, py = self.particleCoords[0], self.particleCoords[1]
        dt = self._direct_dt
        px_new, py_new = self._direct_advect_particle(h_new_int, px, py, dt)

        # Clip to domain
        px_new = max(0.0, min(self.extentX, px_new))
        py_new = max(0.0, min(self.extentY, py_new))

        # Update state. modpath_runner (the MODFLOW reference path) fixes
        # particleX/particleY once at particle release and never overwrites
        # them, which keeps the ideal best-travel-path line episode-anchored.
        # Mirror that convention: track the live position in particleCoords.
        self.particleCoords = [px_new, py_new, self.particleZ]

        # Update trajectories
        self.trajectories['x'].append(np.array([px, px_new]))
        self.trajectories['y'].append(np.array([py, py_new]))
        self.trajectories['z'].append(np.array([self.particleZ, self.particleZ]))

        # Set outputs expected by the rest of the code
        self.heads = h_3d
        self.times = [1.0]  # dummy (MF2005 reads from .hds)
        self.success_modflow = True
        self.buff = ''
        self.t_simulate = time() - t_start

        # Store for next step
        self._direct_h_prev = h_new_int.copy()

    def direct_reset(self):
        """Reset solver state for new episode."""
        self._direct_h_prev = None
        self._direct_built = False
        if hasattr(self, '_direct_lu'):
            del self._direct_lu
