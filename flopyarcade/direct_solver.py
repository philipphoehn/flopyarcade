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


# --- Pollock advection configuration ------------------------------------
# Velocity variant for the face-tracking walk (see _direct_advect_particle):
#   'face'   one-sided MODPATH face flux, (K / n_e) * (h_C - h_nb) / d.
#   'center' the previous centered 4-point gradient inside the face walk.
# Winning variant, settled by measurement (see PARITY_NOTES / commit message):
# the CENTERED 4-point gradient inside the Pollock face walk reproduces the
# pre-Pollock step-0 gap exactly (1.9843e-04), while a one-sided MODPATH
# face FLUX makes it 2.16x worse (4.2883e-04) and the faithful half-cell
# form truncates the episode. 'face' is kept only as a measured alternative.
_POLLOCK_VELOCITY = 'center'

# MODPATH evaluates the head at the cell FACE as the MEAN of the two
# adjacent cell heads, so the centre-to-face drop is spread over d/2 and
# the seepage velocity is 2*(K/n_e)*(h_c - h_nb)/d. This scale exposes that
# factor: 1.0 = plain cell spacing (under-scaled by 2), 2.0 = faithful
# MODPATH half-cell face gradient. Measured, not assumed: see report.
_POLLOCK_FACE_SCALE = 2.0

# Hard cap on face crossings per particle step, as a safety bound. Measured
# crossings/step on the 25x25 and 100x100 reference fields is reported with
# the benchmark; the cap only prevents an infinite walk.
_POLLOCK_MAX_CROSSINGS = 64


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

        # Add well sources (main + helpers).
        # The matrix rows are MODFLOW's cell equations divided by the cell
        # area (conductance = K*M/dx^2, storage = Sy/dt), so a volumetric
        # source Q [L^3/T] must enter as Q / (dRow * dCol) [L/T]. Injecting
        # the raw rate over-strengthens the sink by 1/(dRow*dCol). At 100x100
        # that factor is 1.0, which hid the defect from 100x100 parity checks.
        cell_area = self.dRow * self.dCol
        for wflat, wq in wells:
            if wflat < len(self._direct_flat_to_int):
                wi = self._direct_flat_to_int[wflat]
                if wi >= 0:
                    b[wi] += wq / cell_area

        # Solve
        h_new = self._direct_lu.solve(b)
        return h_new

    def _direct_advect_particle(self, h_int, particle_x, particle_y, dt,
                                collect=False):
        """MODPATH-style Pollock (1989) semi-analytical face tracking.

        Inside one cell the seepage velocity is CONSTANT, so the particle is
        advanced analytically to the face it leaves instead of by one Euler
        jump:

            t_face = distance_to_face / v_face
            f      = min(t_x, t_y, remaining_dt)

        After a crossing the walk continues in the ADJACENT cell using THAT
        cell's fluxes. This is MODPATH's face-tracking geometry: the pathline is
        piecewise linear per cell and never overshoots a face.

        Cell indices are carried across iterations instead of being recomputed
        from the float position. A particle sitting exactly on a cell face has
        zero time-to-face there, and re-deriving the cell from that position can
        select a neighbour whose velocity points back through the same face,
        which traps the particle. Measured with a position-derived walk: every
        step after the first face landing moved exactly 0.000000 (final x froze
        at 23.546238 instead of reaching the x=96.0 MODPATH face).

        Velocity variants, module constant _POLLOCK_VELOCITY:
          'face'   one-sided face flux, MODPATH's own: the head drop from the
                   cell centre to the LOWER neighbour across that face, over
                   the cell spacing. Continuous across a shared face (both
                   sides read the same two heads), so a crossing does not
                   reverse the flow.
          'center' the previous centered 4-point gradient placed inside the
                   face walk. Its velocity is discontinuous across faces.

        Args:
            h_int: (Nint,) interior heads
            particle_x, particle_y: current position (model coordinates)
            dt: timestep
            collect: when True also return the face-crossing vertices the walk
                already computed, so the caller can record a MODPATH-style
                polyline instead of a single chord per step. Default False
                preserves the historical (x_new, y_new) contract exactly.

        Returns:
            (x_new, y_new), or (x_new, y_new, cx, cy, n_cross) when
            collect=True. cx/cy are length-_POLLOCK_MAX_CROSSINGS float64
            buffers; only the first n_cross entries are meaningful.
        """
        nrow = self._direct_nrow
        ncol = self._direct_ncol
        dRow = self.dRow  # delr (row size in y-direction)
        dCol = self.dCol  # delc (col size in x-direction)
        # Seepage scale K / n_e (MODPATH prsity). Bound once here: the walk must
        # not re-read self._direct_* attributes on every face crossing.
        km = self._direct_K / self._direct_porosity
        f2i = self._direct_flat_to_int
        h = h_int
        chd_w, chd_e, chd_n, chd_s = self._direct_chd
        one_sided = _POLLOCK_VELOCITY == 'face'
        last_row = nrow - 1
        last_col = ncol - 1

        x = float(particle_x)
        y = float(particle_y)
        rem = float(dt)

        # MODPATH records ONE vertex per face crossing, not one chord per
        # step. Buffers are allocated only when the caller asked for the
        # crossings, so collect=False pays nothing and keeps the 2-tuple
        # return contract untouched.
        cx = cy = None
        n_cross = 0
        if collect:
            cx = np.empty(_POLLOCK_MAX_CROSSINGS, dtype=np.float64)
            cy = np.empty(_POLLOCK_MAX_CROSSINGS, dtype=np.float64)

        # North-origin rows: array row 0 is the northern edge (y = extentY).
        col = int(x / dCol)
        row = last_row - int(y / dRow)
        if col < 0:
            col = 0
        elif col > last_col:
            col = last_col
        if row < 0:
            row = 0
        elif row > last_row:
            row = last_row

        for _ in range(_POLLOCK_MAX_CROSSINGS):
            base = row * ncol

            # ---- heads around THIS cell ----
            # The old get_head is inlined with explicit bounds checks: a Pollock
            # cell can sit on the domain edge, where col + 1 would alias into
            # the next row. Out-of-grid neighbours take the TRUE constant-head
            # value; clamping them onto h_c collapses the boundary-parallel
            # gradient (measured: dx drops from 0.2/n_e to 0).
            # Heads for all five stencil cells, with ONE explicit ordering that
            # matches numba's _pollock_head: the j (column) tests come FIRST, so
            # a cell one past the east edge resolves to chd_e instead of aliasing
            # into the next row, and a ring cell resolves identically in both
            # backends. Out-of-grid neighbours take the TRUE constant-head value;
            # clamping them onto the nearest interior cell collapses the gradient
            # (measured: dx drops from 0.2/n_e to 0). In-grid but inactive cells
            # fall back to chd_s, unchanged.
            #
            # The uniform ordering matters. A Pollock walk reaches ring cells,
            # where f2i is -1. The previous per-branch fallbacks returned chd_s
            # for (row-1, ring) but chd_e for (row+1, ring), splitting the
            # vertical gradient by 1.5 head over 2*dRow (vy = -9.36). That drove
            # the measured -5.79 terminal-step y plunge which made direct book
            # reward 0.00000 at step 46 where numba booked 8.20286.
            # ---- h_w : cell (row, col - 1) ----
            if col - 1 <= 0:
                h_w = chd_w
            elif col - 1 >= last_col:
                h_w = chd_e
            elif row <= 0:
                h_w = chd_n
            elif row >= last_row:
                h_w = chd_s
            else:
                iw = f2i[base + col - 1]
                h_w = h[iw] if iw >= 0 else chd_s

            # ---- h_e : cell (row, col + 1) ----
            if col + 1 <= 0:
                h_e = chd_w
            elif col + 1 >= last_col:
                h_e = chd_e
            elif row <= 0:
                h_e = chd_n
            elif row >= last_row:
                h_e = chd_s
            else:
                ie = f2i[base + col + 1]
                h_e = h[ie] if ie >= 0 else chd_s

            # ---- h_c : cell (row, col) ----
            if col <= 0:
                h_c = chd_w
            elif col >= last_col:
                h_c = chd_e
            elif row <= 0:
                h_c = chd_n
            elif row >= last_row:
                h_c = chd_s
            else:
                ic = f2i[base + col]
                h_c = h[ic] if ic >= 0 else chd_s

            # ---- h_n : cell (row - 1, col) ----
            if col <= 0:
                h_n = chd_w
            elif col >= last_col:
                h_n = chd_e
            elif row - 1 <= 0:
                h_n = chd_n
            elif row - 1 >= last_row:
                h_n = chd_s
            else:
                ino = f2i[base - ncol + col]
                h_n = h[ino] if ino >= 0 else chd_s

            # ---- h_s : cell (row + 1, col) ----
            if col <= 0:
                h_s = chd_w
            elif col >= last_col:
                h_s = chd_e
            elif row + 1 <= 0:
                h_s = chd_n
            elif row + 1 >= last_row:
                h_s = chd_s
            else:
                iso = f2i[base + ncol + col]
                h_s = h[iso] if iso >= 0 else chd_s

            # ---- constant velocity inside this cell ----
            if one_sided:
                vx = 0.0
                if h_c > h_e:
                    vx = km * (_POLLOCK_FACE_SCALE / dCol) * (h_c - h_e)
                elif h_c > h_w:
                    vx = -km * (_POLLOCK_FACE_SCALE / dCol) * (h_c - h_w)
                vy = 0.0
                if h_c > h_n:
                    vy = km * (_POLLOCK_FACE_SCALE / dRow) * (h_c - h_n)
                elif h_c > h_s:
                    vy = -km * (_POLLOCK_FACE_SCALE / dRow) * (h_c - h_s)
            else:
                vx = -km * (h_e - h_w) / (2.0 * dCol)
                vy = -km * (h_n - h_s) / (2.0 * dRow)

            # ---- time to leave this cell ----
            # Display coords: y grows north and row 0 is the north edge, so a
            # northward velocity heads for the cell's TOP face and DEcreases the
            # array row.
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
                # Zero or negative time-to-face: stagnation/divide cell, or a
                # cell whose flow points back through the face just crossed.
                # Stop rather than oscillate; the caller clips to the active box.
                break
            if f >= rem:
                x += vx * rem
                y += vy * rem
                break

            x += vx * f
            y += vy * f
            rem -= f

            # MODPATH emits ONE vertex per face crossing, so record the point
            # here: the walk has just landed ON the face and the cell state has
            # not advanced yet. The caller supplies the step start and the
            # clipped endpoint, giving [start, crossings..., end] instead of
            # MODPATH's own [start, start, crossings..., end, end]. The dropped
            # endpoint duplicates are provably neutral: calculatePathLength
            # (env_base.py:1859) sums sqrt(dx**2+dy**2) over i=1..n-1, so a
            # zero-length segment contributes exactly 0.0.
            if collect:
                cx[n_cross] = x
                cy[n_cross] = y
                n_cross += 1

            # ---- advance the cell state across the face ----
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

        if collect:
            # Full buffers, not a trimmed view: the caller slices [:n_cross]
            # and clips every vertex to the active-cell box itself.
            return x, y, cx, cy, n_cross
        return x, y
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
        px_new, py_new, cx, cy, n_cross = self._direct_advect_particle(
            h_new_int, px, py, dt, collect=True
        )

        # Clip to the ACTIVE-CELL extent, not the domain extent. MODPATH cannot
        # advect a particle into a cell with ibound <= 0, so its pathline is
        # truncated at the active face (measured: MODPATH's raw pathline never
        # exceeds x = 96.0 = extentX - dCol on a 25x25 1s-d grid). Clipping to
        # [0, extentX] instead let the surrogate advect into the impassable
        # column and book the whole overshoot as travelled path length, which
        # inflated the terminal-step reward 8.447 -> 21.492.
        xmin, xmax, ymin, ymax = self.surrogate_active_box()
        px_new = max(xmin, min(xmax, px_new))
        py_new = max(ymin, min(ymax, py_new))
        # Clip every recorded crossing with the SAME box as the endpoint, so a
        # vertex can never claim travel inside an impassable ibound <= 0 cell
        # that the endpoint itself was denied (MODPATH never enters one).
        cx = np.clip(cx[:n_cross], xmin, xmax)
        cy = np.clip(cy[:n_cross], ymin, ymax)

        # Update state. modpath_runner (the MODFLOW reference path) fixes
        # particleX/particleY once at particle release and never overwrites
        # them, which keeps the ideal best-travel-path line episode-anchored.
        # Mirror that convention: track the live position in particleCoords.
        self.particleCoords = [px_new, py_new, self.particleZ]

        # Update trajectories. MODPATH-style vertex list for this step:
        # [start, crossings..., end]. MODPATH's own format duplicates both
        # endpoints ([start, start, ..., end, end]); those duplicates are
        # deliberately dropped because they contribute EXACTLY zero to
        # calculatePathLength, which sums sqrt(dx**2 + dy**2) over consecutive
        # pairs. When n_cross == 0 this reduces bit-identically to the previous
        # 2-point chord array.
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
