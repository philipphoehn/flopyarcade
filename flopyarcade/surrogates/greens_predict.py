#!/usr/bin/env python3
"""Green's-function head-field surrogate: bilinear-interpolated linear superposition.

For steady-state 2D groundwater flow with constant K and multiple wells:
    h(p) = h_base(p) + sum_k Q_k * G(p | pos_k)

where G is the Green's function (head response at cell p due to unit-rate
well at pos_k). The Green's table is pre-computed on a position grid and
bilinearly interpolated at runtime.

This module provides:
  - GreensSurrogate: load a .npz table and predict head fields
  - rk4_darcy_step: pure-numpy RK4 particle advection (no MODPATH needed)

No ML framework required. Pure numpy + scipy.interpolate.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.interpolate import RegularGridInterpolator


# ---------------------------------------------------------------------------
# Package data path
# ---------------------------------------------------------------------------

_DATA_DIR = Path(__file__).parent / "data"


def _release_artifacts_url() -> str:
    """Page that publishes the Green's-function tables as release assets."""
    try:
        from flopyarcade.fetch import BASE_URL
        return BASE_URL.replace("/download", "")
    except Exception:
        return "https://github.com/philipphoehn/FloPyArcade/releases"


def _missing_table_hint(candidate: Path) -> str:
    """Actionable message for a table that is neither local nor obtainable."""
    stem = candidate.name[len("greens_"):-len(".npz")]
    parts = stem.split("_")
    if len(parts) > 1 and parts[-1].split("x")[-1].isdigit():
        parts = parts[:-1]
    envtype = "-".join(parts)
    return (
        f"No Green's table at {candidate}.\n"
        "The tables total about 280 MB and are gitignored, so they are not in\n"
        "raw file URL can serve them. Obtain them from the published release\n"
        "artifact, or build just this table locally:\n"
        "    python -m flopyarcade.fetch --surrogates\n"
        f"    python -m flopyarcade.surrogates.greens_build --envtype {envtype}\n"
        f"Release artifacts: {_release_artifacts_url()}"
    )


def _download_table(candidate: Path) -> Path:
    """Obtain a .npz table on demand through the published artifact channel.

    The tables are gitignored (``.gitignore`` prunes
    ``flopyarcade/surrogates/data/``), so they were never committed and no
    raw file URL can serve them: the previous
    ``raw.githubusercontent.com/.../master/flopyarcade/surrogates/data``
    answered 404 for every ref, which made auto-download dead code that only
    ever produced a misleading "download failed" error. ``flopyarcade.fetch``
    is the channel that exists: it resolves the latest release, verifies the
    asset against the digest GitHub publishes for it, and installs it into
    this package's ``data/`` directory. It never raises, and
    ``FLOPYARCADE_NO_AUTO_FETCH=1`` disables it.
    """
    try:
        from flopyarcade.fetch import ensure_artifact
    except Exception as exc:
        raise FileNotFoundError(_missing_table_hint(candidate)) from exc

    if os.environ.get("FLOPYARCADE_NO_AUTO_FETCH"):
        raise FileNotFoundError(_missing_table_hint(candidate))

    print("[surrogates] Requesting the 'surrogates' release artifact...")
    ensure_artifact("surrogates")

    if candidate.exists():
        return candidate
    raise FileNotFoundError(_missing_table_hint(candidate))


def _find_table(envtype: str, nrow: int, ncol: int) -> Path:
    """Locate the pre-built .npz table for a given env type and grid size."""
    candidate = _DATA_DIR / f"greens_{envtype.replace('-', '_')}_{nrow}x{ncol}.npz"
    if candidate.exists():
        return candidate
    candidate2 = _DATA_DIR / f"greens_{envtype.replace('-', '_')}.npz"
    if candidate2.exists():
        return candidate2
    # Try auto-download from GitHub
    for c in (candidate, candidate2):
        try:
            return _download_table(c)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        f"No Green's table found for envtype='{envtype}', grid={nrow}x{ncol}. "
        f"The gitignored tables could not be obtained from the release "
        f"artifacts. Obtain them with:\n"
        f"    python -m flopyarcade.fetch --surrogates\n"
        f"or build just this table with:\n"
        f"    python -m flopyarcade.surrogates.greens_build --envtype {envtype} "
        f"--nrow {nrow} --ncol {ncol}\n"
        f"or place the .npz file at {candidate}"
    )


# ---------------------------------------------------------------------------
# Core surrogate
# ---------------------------------------------------------------------------

class GreensSurrogate:
    """Pre-computed Green's-function head-field surrogate.

    Parameters
    ----------
    table_path : str or Path
        Path to a .npz file containing the Green's table.
    method : str
        Interpolation method: 'linear' (default) or 'cubic'.

    Attributes (loaded from .npz)
    -----------------------------
    G : ndarray (n_grid, n_grid, nrow, ncol)
        Green's function table (unit-rate well response).
    h_base : ndarray (nrow, ncol)
        Boundary-condition-only head field.
    x_grid, y_grid : ndarray (n_grid,)
        Well position grid axes.
    K : float
        Hydraulic conductivity.
    nrow, ncol : int
        Grid dimensions.
    n_wells : int
        Number of helper wells.
    """

    def __init__(self, table_path: str | Path, method: str = "linear"):
        self.table_path = Path(table_path)
        self.method = method
        self._load()

    def _load(self) -> None:
        data = np.load(self.table_path, allow_pickle=False)
        self.G: np.ndarray = data["G"]
        self.h_base: np.ndarray = data["h_base"]
        self.x_grid: np.ndarray = data["x_grid"]
        self.y_grid: np.ndarray = data["y_grid"]
        self.K: float = float(data.get("K", 10.0))
        self.nrow: int = int(data.get("nrow", self.h_base.shape[0]))
        self.ncol: int = int(data.get("ncol", self.h_base.shape[1]))
        self.n_wells: int = int(data.get("n_wells", 0))
        self.envtype: str = str(data.get("envtype", ""))

        self._interp = RegularGridInterpolator(
            (self.x_grid, self.y_grid),
            self.G,
            method=self.method,
            bounds_error=False,
            fill_value=None,
        )

    @classmethod
    def from_env(
        cls,
        envtype: str,
        nrow: int = 100,
        ncol: int = 100,
        method: str = "linear",
        data_dir: Optional[str | Path] = None,
    ) -> "GreensSurrogate":
        """Create a surrogate from a known env type (auto-discovers .npz).

        Parameters
        ----------
        envtype : str
            FloPyArcade environment type, e.g. '4s-c', '6r-c'.
        nrow, ncol : int
            Grid dimensions the table was built for.
        method : str
            Interpolation: 'linear' or 'cubic'.
        data_dir : str or Path, optional
            Override the data directory (default: package data/).
        """
        if data_dir is not None:
            candidate = Path(data_dir) / f"greens_{envtype.replace('-', '_')}_{nrow}x{ncol}.npz"
            if not candidate.exists():
                candidate = Path(data_dir) / f"greens_{envtype.replace('-', '_')}.npz"
        else:
            candidate = _find_table(envtype, nrow, ncol)
        return cls(candidate, method=method)

    def predict(self, well_positions: list[tuple[float, float]],
                well_rates: list[float]) -> np.ndarray:
        """Predict the head field given well positions and rates.

        Parameters
        ----------
        well_positions : list of (x, y) tuples
            Current position of each helper well (in meters).
        well_rates : list of float
            Rate (m³/d) of each helper well.

        Returns
        -------
        ndarray (nrow, ncol)
            Predicted head field.
        """
        h = self.h_base.copy()
        for (x, y), q in zip(well_positions, well_rates):
            if q == 0.0:
                continue
            point = np.array([x, y])
            G_interp = self._interp(point)
            if G_interp.ndim == 3:
                G_interp = G_interp[0]
            h += q * G_interp
        return h

    def predict_from_env(self, env) -> np.ndarray:
        """Predict head field by reading well state from a FloPyEnv instance.

        Handles both single-well envs (wellX/wellY/wellQ as direct attrs)
        and multi-well envs (helperWells dict).
        """
        positions = []
        rates = []
        n_helper = getattr(env, 'nHelperWells', 0)

        if n_helper > 0 and hasattr(env, 'helperWells'):
            # Multi-well envs (4s-c, 6r-c, etc.)
            for i in range(1, self.n_wells + 1):
                x = float(env.helperWells.get(f"wellX{i}", 50.0))
                y = float(env.helperWells.get(f"wellY{i}", 50.0))
                q = float(env.helperWells.get(f"wellQ{i}", 0.0))
                positions.append((x, y))
                rates.append(q)
        else:
            # Single-well envs (1s-d, 2s-d, 3s-d, 1r-d, 2r-d, 3r-d)
            x = float(getattr(env, 'wellX', 50.0))
            y = float(getattr(env, 'wellY', 50.0))
            q = float(getattr(env, 'wellQ', 0.0))
            positions.append((x, y))
            rates.append(q)

        return self.predict(positions, rates)

    @property
    def grid_spacing(self) -> float:
        """Approximate grid spacing in meters."""
        if len(self.x_grid) > 1:
            return float(self.x_grid[1] - self.x_grid[0])
        return 0.0

    @property
    def table_size_mb(self) -> float:
        """Raw table size in MB."""
        return self.G.nbytes / 1e6

    def __repr__(self) -> str:
        return (
            f"GreensSurrogate(envtype='{self.envtype}', "
            f"grid={len(self.x_grid)}x{len(self.y_grid)}, "
            f"domain={self.nrow}x{self.ncol}, "
            f"n_wells={self.n_wells}, "
            f"spacing={self.grid_spacing:.2f}m, "
            f"table={self.table_size_mb:.0f}MB)"
        )


# ---------------------------------------------------------------------------
# RK4 Darcy particle step (no MODPATH dependency)
# ---------------------------------------------------------------------------

def rk4_darcy_step(
    head: np.ndarray,
    px: float,
    py: float,
    K: float,
    porosity: float,
    cell_r: float,
    cell_c: float,
    nrow: int,
    ncol: int,
    dt: float = 1.0,
    n_substeps: int = 8,
) -> tuple[float, float]:
    """Advance a particle by one RK4-integrated Darcy advection step.

    Pure numpy, no solver binary required.
    """
    extent_x = ncol * cell_c
    extent_y = nrow * cell_r
    ds = dt / n_substeps

    def velocity(x: float, y: float) -> tuple[float, float]:
        c = int(np.clip(x / cell_c, 0, ncol - 1))
        r = nrow - 1 - int(np.clip(y / cell_r, 0, nrow - 1))
        c0, c1 = max(c - 1, 0), min(c + 1, ncol - 1)
        r0, r1 = max(r - 1, 0), min(r + 1, nrow - 1)
        dc = (c1 - c0) * cell_c if c1 != c0 else cell_c
        dr = (r1 - r0) * cell_r if r1 != r0 else cell_r
        dhdx = (head[r, c1] - head[r, c0]) / dc
        dhdy = -(head[r1, c] - head[r0, c]) / dr
        return -(K / porosity) * dhdx, -(K / porosity) * dhdy

    for _ in range(n_substeps):
        v1 = velocity(px, py)
        v2 = velocity(px + 0.5 * ds * v1[0], py + 0.5 * ds * v1[1])
        v3 = velocity(px + 0.5 * ds * v2[0], py + 0.5 * ds * v2[1])
        v4 = velocity(px + ds * v3[0], py + ds * v3[1])
        px = float(np.clip(px + (ds / 6.0) * (v1[0] + 2*v2[0] + 2*v3[0] + v4[0]), 0, extent_x))
        py = float(np.clip(py + (ds / 6.0) * (v1[1] + 2*v2[1] + 2*v3[1] + v4[1]), 0, extent_y))

    return px, py
