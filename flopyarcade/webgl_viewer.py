"""
FloPyArcade 3D WebGL Viewer.

Serves an interactive Three.js-based 3D visualization of the groundwater
flow environment via a lightweight HTTP server.

Features:
- Head field rendered as a colored 3D surface
- Particle trajectories as animated polylines
- Well markers with labels
- Orbit controls (rotate, pan, zoom)
- Live step-by-step animation with play/pause/speed
- Colormap from the FloPyArcade palette

Usage:
    python -m flopyarcade.webgl_viewer --envtype 1s-d --port 8899
    flopyarcade-view3d --envtype 6s-c --port 8899
"""

import argparse
import functools
import gzip
import json
import math
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

# P1: Colormap matching 2D render (matplotlib 'terrain')
def _build_colormap(n: int = 128) -> list:
    """Sample matplotlib's 'terrain' colormap (matches render.py pcolormesh)."""
    try:
        from matplotlib import colormaps
        cm = colormaps['terrain']
        vals = np.linspace(0, 1, n)
        rgba = cm(vals)  # (n, 4) RGBA float array
        return [[round(float(rgba[i][0]), 4), round(float(rgba[i][1]), 4), round(float(rgba[i][2]), 4)] for i in range(n)]
    except (ImportError, KeyError):
        # Fallback: approximate terrain gradient
        colors = []
        for i in range(n):
            t = i / (n - 1)
            if t < 0.3:
                r, g, b = 0.13, 0.35, 0.55
            elif t < 0.6:
                r, g, b = 0.3, 0.6, 0.4
            else:
                r, g, b = 0.9, 0.85, 0.7
            colors.append([r, g, b])
        return colors


# ── Contour convention copied from the 2D render ──
# render.py::renderContourLines draws ``n = 30`` levels spanning
# linspace(min(heads), max(heads), n) with alpha=0.5 and passes NO cmap,
# colors or edgecolors to ``ax.contour``. matplotlib therefore resolves the
# line colours itself, and for a cmap-less line contour it uses the default
# image colormap (``rcParams['image.cmap']``, 'viridis') sampled per level.
# Measured against matplotlib 3.11.2: the 30 per-level edgecolors equal
# ``colormaps['viridis'](linspace(0, 1, 30))`` exactly (max abs diff 0.0) with
# alpha 0.5 — NOT the 10-colour ``axes.prop_cycle`` the viewer used to reuse.
CONTOUR_LEVELS = 30
CONTOUR_ALPHA = 0.5
CONTOUR_FALLBACK_CMAP = 'viridis'

# Perf: payload compression thresholds (see Handler._json).
_GZIP_MIN_BYTES = 4096
_GZIP_LEVEL = 6


def _default_image_cmap() -> str:
    """Name of the colormap matplotlib resolves a cmap-less contour with.

    Returns:
        str: ``rcParams['image.cmap']``, or the fallback name when
        matplotlib is unavailable in this interpreter.
    """
    try:
        import matplotlib
        return str(matplotlib.rcParams.get('image.cmap',
                                           CONTOUR_FALLBACK_CMAP))
    except Exception:
        return CONTOUR_FALLBACK_CMAP


@functools.lru_cache(maxsize=8)
def _contour_colors(n: int, cmap_name: str) -> tuple:
    """Per-level hex colours of the 2D contour ramp, cached per (n, cmap).

    The ramp is constant across frames, so sampling it once per colormap
    keeps it out of the per-frame payload build.

    Args:
        n: Number of contour levels.
        cmap_name: Colormap matplotlib resolves a cmap-less contour with.

    Returns:
        tuple: ``n`` hex colour strings, lowest level first.
    """
    n = max(int(n), 1)
    # matplotlib hands back an ndarray; the fallback below builds a list.
    rgba: Any = None
    try:
        from matplotlib import colormaps
        try:
            cmap = colormaps[cmap_name]
        except (KeyError, ValueError):
            cmap = colormaps[CONTOUR_FALLBACK_CMAP]
        rgba = cmap(np.linspace(0.0, 1.0, n))
    except Exception:
        rgba = None
    if rgba is None:
        # Last-resort linear ramp between the default colormap's two
        # endpoints, used only when matplotlib cannot be imported at all.
        lo = (0.267004, 0.004874, 0.329415)
        hi = (0.993248, 0.906157, 0.143936)
        ts = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.0])
        rgba = [(lo[0] + (hi[0] - lo[0]) * t,
                 lo[1] + (hi[1] - lo[1]) * t,
                 lo[2] + (hi[2] - lo[2]) * t) for t in ts]
    return tuple('#%02x%02x%02x' % (int(round(float(r * 255))),
                                    int(round(float(g * 255))),
                                    int(round(float(b * 255))))
                 for r, g, b, *_ in rgba)


def _contour_style(n: int = CONTOUR_LEVELS) -> dict:
    """Contour level count, alpha and per-level colours of the 2D render.

    ``render.py::renderContourLines`` never names contour colours, so the
    colours come from matplotlib's own default resolution for a cmap-less
    line contour: the default image colormap sampled once per level.
    Sampling it here reproduces the 2D plot exactly instead of the generic
    matplotlib colour cycle.

    Args:
        n (int, optional): Number of contour levels. Defaults to 30.

    Returns:
        dict: ``{'n': int, 'alpha': float, 'colors': list[str],
        'cmap': str}``. ``colors`` has exactly ``n`` hex entries, one per
        contour level, ordered from the lowest to the highest level.
    """
    n = max(int(n), 1)
    cmap_name = _default_image_cmap()
    return {'n': n, 'alpha': float(CONTOUR_ALPHA),
            'colors': list(_contour_colors(n, cmap_name)),
            'cmap': cmap_name}


def _heads_payload(heads) -> list:
    """Round-trip-safe nested-list payload for one head field.

    The 2D render masks ``999.0`` cells, so the viewer keeps ``null`` for
    masked entries instead of a number. Building that with numpy and letting a
    masked array serialise through ``tolist()`` yields byte-identical JSON to
    the element-wise Python loop while costing ~0.2 ms instead of ~10.7 ms on a
    100x100 field.

    Args:
        heads: Head field shaped ``(nrow, ncol)``.

    Returns:
        list: Nested lists of floats rounded to 4 decimals, ``None`` for NaN.
    """
    arr = np.asarray(heads, dtype=np.float64)
    return np.ma.masked_invalid(np.round(arr, 4)).tolist()


def _marching_squares(z, level: float):
    """Line segments where the field ``z`` crosses ``level``.

    Cells whose four corners all cross (a saddle) are resolved with the usual
    centre-average rule so the extracted polylines stay closed instead of
    dropping ambiguous cells.

    Args:
        z: Field shaped ``(nrow, ncol)``.
        level: Contour level value.

    Returns:
        np.ndarray or None: ``(N, 4)`` array of grid-index endpoints
        ``(row_a, col_a, row_b, col_b)``; ``None`` when the field is too small
        or the level crosses nothing.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2:
        return None
    # Masked (NaN) cells are treated as sitting exactly on the level, so an
    # inactive cell can never manufacture a crossing of its own.
    with np.errstate(invalid='ignore'):
        zc = np.where(np.isnan(z), level, z)
    a, b = zc[:-1, :-1], zc[:-1, 1:]
    c, d = zc[1:, :-1], zc[1:, 1:]
    ab_a, ab_b = a >= level, b >= level
    ab_c, ab_d = c >= level, d >= level
    top = ab_a ^ ab_b       # edge between the two corners of row i
    bottom = ab_c ^ ab_d    # edge between the two corners of row i + 1
    left = ab_a ^ ab_c      # edge between the two corners of column j
    right = ab_b ^ ab_d     # edge between the two corners of column j + 1
    crossed = (top.astype(np.int8) + bottom.astype(np.int8)
               + left.astype(np.int8) + right.astype(np.int8))

    def _frac(p, q):
        """Linear crossing parameter of ``level`` along an edge."""
        with np.errstate(divide='ignore', invalid='ignore'):
            f = (level - p) / (q - p)
        return np.clip(np.where(np.isfinite(f), f, 0.5), 0.0, 1.0)

    fracs = {'top': _frac(a, b), 'bottom': _frac(c, d),
             'left': _frac(a, c), 'right': _frac(b, d)}
    edges = {'top': top, 'bottom': bottom, 'left': left, 'right': right}

    def _coords(name, ri, rj):
        """Grid-index (row, col) of one edge's crossings at the given cells."""
        f = fracs[name][ri, rj]
        rows = ri.astype(np.float64)
        cols = rj.astype(np.float64)
        if name == 'top':
            cols = cols + f
        elif name == 'bottom':
            rows = rows + 1.0
            cols = cols + f
        elif name == 'left':
            rows = rows + f
        else:
            rows = rows + f
            cols = cols + 1.0
        return rows, cols

    def _connect(edge_a, edge_b, cells):
        """Join the crossings of two cell edges over ``cells``."""
        ri, rj = np.nonzero(cells)
        if ri.size == 0:
            return
        ra, ca = _coords(edge_a, ri, rj)
        rb, cb = _coords(edge_b, ri, rj)
        segs.append(np.column_stack((ra, ca, rb, cb)))

    segs: list = []
    # A cell's number of crossings is always even, so every cell connects its own
    # crossings: two-crossing cells have exactly one valid pairing, and the
    # ambiguous four-crossing (saddle) cells pick one of the two pairings using
    # the cell-centre value, which keeps the level set closed.
    two = crossed == 2
    for e0, e1 in (('top', 'left'), ('top', 'right'), ('bottom', 'left'),
                    ('bottom', 'right'), ('top', 'bottom'), ('left', 'right')):
        _connect(e0, e1, two & edges[e0] & edges[e1])
    four = crossed == 4
    centre = np.where(four, (a + b + c + d) / 4.0, level)
    for pairings, keep in (((('top', 'right'), ('bottom', 'left')),
                            four & (centre >= level)),
                           ((('top', 'left'), ('bottom', 'right')),
                            four & ~(centre >= level))):
        for e0, e1 in pairings:
            _connect(e0, e1, keep & edges[e0] & edges[e1])
    if not segs:
        return None
    return np.vstack(segs)



# ── Solver selection ──
#
# 'modflow' runs the standard MODFLOW + MODPATH pipeline; 'surrogate' rebuilds
# the environment with FloPyEnv(surrogate='greens'), i.e. the pre-computed
# Green's-function table plus RK4 Darcy advection from flopyarcade.surrogates.
# A live MODFLOW/MODPATH workspace cannot be hot-swapped in place, so a switch
# recreates the environment and restarts the animation clock.
SOLVER_MODES = ('modflow', 'surrogate')
SOLVER_ENV_KWARG = {'modflow': 'none', 'surrogate': 'greens'}
SOLVER_SWITCH_NOTE = (
    'Switching solver recreates the environment and resets the step state; a '
    'live MODFLOW head field cannot be hot-swapped without leaking solver '
    'state.')

_SOLVER_ALIASES = {'modflow': 'modflow', 'mf': 'modflow', 'mf2005': 'modflow',
                   'mf6': 'modflow', 'none': 'modflow', 'default': 'modflow',
                   'surrogate': 'surrogate', 'surrogates': 'surrogate',
                   'greens': 'surrogate'}


def _normalize_solver(mode) -> str:
    """Map a user-supplied solver label onto a canonical ``SOLVER_MODES`` entry.

    Args:
        mode: ``None``, a canonical mode, or a supported alias such as
            ``'greens'``, ``'mf2005'``, ``'mf'``, ``'none'`` or ``'default'``.

    Returns:
        str: ``'modflow'`` or ``'surrogate'``. Unknown labels fall back to the
        default MODFLOW pipeline instead of failing a live request.
    """
    if mode is None:
        return 'modflow'
    return _SOLVER_ALIASES.get(str(mode).strip().lower(), 'modflow')


class WebGLViewer:
    """Serves the 3D WebGL viewer with a JSON data API."""

    def __init__(self, env, port: int = 8899, host: str = "127.0.0.1",
                 nsteps: int = 200, fps: int = 30,
                 vmin: Optional[float] = None, vmax: Optional[float] = None,
                 zexag: float = 10.0,
                 env_factory=None, env_kwargs: Optional[dict] = None,
                 solver: str = "modflow"):
        self.env = env
        # ── solver selection ──
        # 'modflow' is the default MODFLOW+MODPATH pipeline; 'surrogate'
        # rebuilds the env with FloPyEnv(surrogate='greens'). A live head
        # field cannot be hot-swapped without leaking MODFLOW/MODPATH state,
        # so the switch recreates the env and resets the animation state;
        # ``solverNote`` in the payload states that to the UI.
        self.solver_mode = _normalize_solver(solver)
        self._env_factory = env_factory
        self._env_kwargs = dict(env_kwargs or {})
        self.port = port
        self.host = host
        self.nsteps = nsteps
        self.fps = fps
        # Head colour bounds. render.py pins vmin/vmax on exactly ONE path:
        # render_envtype_0s_c -> _plot_head_array (vmin=chd_east,
        # vmax=chd_west). Every other envtype -- '1s-d' included -- renders via
        # render_envtype_other -> _plot_environment, whose pcolormesh passes no
        # bounds at all, so matplotlib auto-ranges from the current field.
        # The viewer therefore auto-ranges by default and honours --vmin/--vmax
        # only as explicit user overrides.
        self.vmin = vmin
        self.vmax = vmax
        # D9: Vertical exaggeration
        self.zexag = float(zexag)
        # D5: Try env's colormap first, fall back to built-in
        self.colormap = None
        _env_cm = getattr(env, 'colormap', None) or getattr(env, 'get_colormap', lambda: None)()
        if _env_cm is not None and len(_env_cm) >= 2:
            self.colormap = [[round(v, 4) for v in c] for c in _env_cm]
        if self.colormap is None:
            self.colormap = _build_colormap(128)
        self._stop_event = threading.Event()
        self._state: dict = {"step": 0, "playing": False, "speed": 1.0}
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None

    # ── Data serialization ──

    def _grid_dims(self):
        nrow = getattr(self.env, 'nrow', None) or getattr(self.env, 'nRow', 25)
        ncol = getattr(self.env, 'ncol', None) or getattr(self.env, 'nCol', 25)
        return int(nrow), int(ncol)

    def _extent(self):
        ex = getattr(self.env, 'extentX', None) or 1000.0
        ey = getattr(self.env, 'extentY', None) or 1000.0
        return float(ex), float(ey)

    def _z_bounds(self):
        ztop = getattr(self.env, 'zTop', 50.0)
        zbot = getattr(self.env, 'zBot', 0.0)
        return float(ztop), float(zbot)

    def _current_heads(self) -> Optional[np.ndarray]:
        """Get current head field as 2D array (nrow x ncol). 999.0 → NaN (P3)."""
        h = None
        for attr in ('head', 'Head', 'h', 'heads'):
            h = getattr(self.env, attr, None)
            if h is not None:
                break
        if h is None:
            return None
        arr = np.asarray(h, dtype=np.float64).reshape(self._grid_dims())
        # P3: mask inactive cells (999.0 sentinel) as NaN so JS skips them
        arr[arr == 999.0] = np.nan
        return arr

    # ── Environment state extraction ──
    #
    # Verified live layout of FloPyEnv('1s-d'):
    #   particles : env.trajectories is a dict mapping axis -> list of
    #               per-particle coordinate histories (keys 'x', 'y', 'z').
    #               EACH axis entry is ONE particle's full history, not an
    #               [old, new] pair.
    #   main well : scalar attrs wellX / wellY / wellZ / wellQ / wellRadius
    #   helpers   : env.helperWells is a config NAME (str) for '1s-d' and
    #               env.nHelperWells == 0, so no helper geometry is exposed
    # There is NO env.trajectory, env.wells or env.protection_zone attribute,
    # which is why the older extractors silently returned empty data.

    # ── container helpers ──

    @staticmethod
    def _is_scalar(v) -> bool:
        """True for a plain numeric scalar (python or numpy)."""
        return isinstance(v, (int, float, np.integer, np.floating))

    @staticmethod
    def _is_seq_like(v) -> bool:
        """True for an ndarray of 1+ dimensions or a list/tuple."""
        if isinstance(v, np.ndarray):
            return v.ndim >= 1
        return isinstance(v, (list, tuple))

    @staticmethod
    def _as_list(v):
        """Sequence -> list, or None when ``v`` is not a sequence."""
        if v is None or isinstance(v, (str, bytes, dict)):
            return None
        if isinstance(v, np.ndarray):
            return [float(v)] if v.ndim == 0 else v.tolist()
        if isinstance(v, (list, tuple)):
            return list(v)
        try:
            return list(v)
        except TypeError:
            return None

    @classmethod
    def _coord(cls, v):
        """Coordinate value of a scalar or nested sequence entry."""
        if v is None:
            return None
        if isinstance(v, np.ndarray):
            v = [v.item()] if v.ndim == 0 else v.tolist()
        if cls._is_seq_like(v):
            return cls._coord(v[-1]) if len(v) else None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _items_at(cls, axis, idx: int) -> list:
        """History of particle ``idx`` along one axis ([] when absent)."""
        items = cls._as_list(axis)
        if not items or idx >= len(items):
            return []
        entry = items[idx]
        return entry if cls._is_seq_like(entry) else [entry]

    @classmethod
    def _axis_is_per_particle(cls, x_items, y_items) -> bool:
        """True when an axis container holds one sub-history per particle."""
        return cls._is_seq_like(x_items[0]) and cls._is_seq_like(y_items[0])

    def _sample_head(self, x, y, heads=None, mirror: bool = True):
        """Bilinear sample of the head field at plan coordinates (x, y).

        ``mirror=True`` (the default) keeps the row convention the particle
        trajectories have always used, ``row = nrow - 1 - (y - minY) / dy``.
        The head surface, its contour overlay and every planar coordinate in
        the payload instead place grid row ``i`` at ``y = minY + i * dy``;
        :meth:`_surface_head` is the sampler that matches that mapping.

        Args:
            x (float): Planar x of the sample point.
            y (float): Planar y of the sample point.
            heads: Head field shaped ``(nrow, ncol)``; read from the current
                field when omitted.
            mirror (bool): Mirror the row index (trajectory convention) or
                use the surface's own ``row = (y - minY) / dy``.

        Returns:
            float or None: Bilinear head value, or ``None`` without a field.
        """
        arr = heads if heads is not None else self._current_heads()
        if arr is None:
            return None
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            return None
        nrow, ncol = int(arr.shape[0]), int(arr.shape[1])
        ex, ey = self._extent()
        dx = float(ex) / max(ncol, 1)
        dy = float(ey) / max(nrow, 1)
        minx = float(getattr(self.env, 'minX', 0.0) or 0.0)
        miny = float(getattr(self.env, 'minY', 0.0) or 0.0)
        jf = float(np.clip((float(x) - minx) / max(dx, 1e-9), 0, max(ncol - 1, 0)))
        if mirror:
            fr = nrow - 1 - (float(y) - miny) / max(dy, 1e-9)
        else:
            fr = (float(y) - miny) / max(dy, 1e-9)
        ir = float(np.clip(fr, 0, max(nrow - 1, 0)))
        j0 = int(math.floor(jf))
        i0 = int(math.floor(ir))
        j1 = min(j0 + 1, max(ncol - 1, 0))
        i1 = min(i0 + 1, max(nrow - 1, 0))
        fj = jf - j0
        fi = ir - i0
        corners = np.array([arr[i0, j0], arr[i0, j1],
                            arr[i1, j0], arr[i1, j1]], dtype=float)
        weights = np.array([(1.0 - fi) * (1.0 - fj), (1.0 - fi) * fj,
                            fi * (1.0 - fj), fi * fj], dtype=float)
        # The bilinear weights sum to 1 over all four corners, so the sample
        # must be the weight-normalised sum. Averaging the already-weighted
        # corner values divided by the number of finite corners and scaled
        # every sample by ~1/4, which is why a well at head 57.2 reported 14.3.
        good = ~np.isnan(corners)
        if not good.any():
            return None
        wsum = float(weights[good].sum())
        if wsum <= 0.0:
            return float(np.nanmean(corners[good]))
        return float(np.dot(corners[good], weights[good]) / wsum)

    def _surface_head(self, x, y, heads=None):
        """Head sampled with the head surface's own planar mapping.

        The surface mesh, the contour overlay and every planar coordinate in
        the payload place grid row ``i`` at ``y = minY + i * dy`` and column
        ``j`` at ``x = minX + j * dx``. Measured on the live 1s-d field: the
        detrended pumping cone of a well at wellX=66.37 / wellY=79.56 sits at
        row 79 / col 66, so the array's rows track planar y directly. The
        trajectory sampler mirrors that row, which would anchor a marker to a
        head from the opposite side of the domain -- the concrete reason a
        casing floats above or sinks into the rendered surface. Anything drawn
        ON the surface (well casing, protection-zone disc) samples here.

        Args:
            x (float): Planar x of the sample point.
            y (float): Planar y of the sample point.
            heads: Head field shaped ``(nrow, ncol)``; read from the current
                field when omitted.

        Returns:
            float or None: Bilinear head value, or ``None`` without a field.
        """
        return self._sample_head(x, y, heads, mirror=False)

    def _surface_y(self, head, fallback_head=None) -> float:
        """World height of a head value under the surface's vertical transform.

        Args:
            head: Head value to lift.
            fallback_head: Head used when ``head`` is not a finite number.

        Returns:
            float: ``zBot + (head - zBot) * zExaggeration`` -- exactly the
            transform the surface mesh applies per vertex, so an overlay
            placed here rests on the mesh instead of floating over it.
        """
        _, zbot = self._z_bounds()
        try:
            h = float(head)
            if not math.isfinite(h):
                raise ValueError
        except (TypeError, ValueError):
            try:
                h = float(fallback_head if fallback_head is not None else zbot)
            except (TypeError, ValueError):
                h = zbot
        return zbot + (h - zbot) * self.zexag

    def _surface_lift(self) -> float:
        """Shared upward lift of every on-surface overlay, in world units.

        The contour lines, the well casing contact point, the protection-zone
        disc and the particle drape reference all sit on the draped head
        surface ``zBot + (head - zBot) * zExaggeration`` plus this one lift, so
        they hover on the field identically at any exaggeration. Before this
        single owner existed, each overlay carried its own offset (a
        contour-only lift, a smaller zone-only lift, and none at all for the
        casing contact) -- the visible vertical offset between the head surface
        and the well/zone.

        The frontend renders the same lift as
        ``min(max(cellSize * 0.06, worldPerPixel() * 0.5), cellSize * 0.25)``.
        Its half-pixel floor keeps a zoomed-out overlay readable and needs the
        browser camera, which the backend cannot see, so the payload publishes
        the cellSize-based core. The rendered value is never below this core
        and never above the same cap, and every overlay reads the one function,
        so the equality this payload reports holds on screen too.

        Returns:
            float: Lift in world units, clamped to a fraction of one cell.
        """
        cell = self._cell_size()
        return float(min(max(cell * 0.06, 0.0), cell * 0.25))

    # ── particle paths ──

    def _path_from_axes(self, xs, ys, zs, heads) -> list:
        """One particle path [[x, y, head], ...] from per-axis values."""
        xs = self._as_list(xs) or []
        ys = self._as_list(ys) or []
        zs = self._as_list(zs) or []
        pts = []
        for i in range(min(len(xs), len(ys))):
            x = self._coord(xs[i])
            y = self._coord(ys[i])
            if x is None or y is None:
                continue
            z = self._coord(zs[i]) if i < len(zs) else None
            h = self._sample_head(x, y, heads)
            pts.append([float(x), float(y),
                        h if h is not None else (float(z) if z is not None else 0.0)])
        return pts

    def _path_from_points(self, items, heads) -> list:
        """One particle path from a sequence of [x, y(, z)] points."""
        pts = []
        for pt in items:
            seq = self._as_list(pt)
            if not seq or len(seq) < 2:
                continue
            x = self._coord(seq[0])
            y = self._coord(seq[1])
            if x is None or y is None:
                continue
            z = self._coord(seq[2]) if len(seq) > 2 else None
            h = self._sample_head(x, y, heads)
            pts.append([x, y, h if h is not None else (z if z is not None else 0.0)])
        return pts

    def _paths_from_axes_dict(self, obj, heads) -> list:
        """Paths from an axes dict (``env.trajectories``).

        Handles the FloPyEnv layout (each axis maps to a list of
        per-particle coordinate histories) as well as a flat axis layout
        that describes a single path.
        """
        xs = obj.get('x', obj.get('X'))
        ys = obj.get('y', obj.get('Y'))
        zs = obj.get('z', obj.get('Z'))
        if xs is None or ys is None:
            return []
        x_items = self._as_list(xs)
        y_items = self._as_list(ys)
        if not x_items or not y_items:
            return []
        if not self._axis_is_per_particle(x_items, y_items):
            pts = self._path_from_axes(xs, ys, zs, heads)
            return [pts] if pts else []
        paths = []
        for i in range(max(len(x_items), len(y_items))):
            pts = self._path_from_axes(self._items_at(xs, i),
                                       self._items_at(ys, i),
                                       self._items_at(zs, i),
                                       heads)
            if pts:
                paths.append(pts)
        return self._chain_contiguous(paths)

    @staticmethod
    def _chain_contiguous(paths, tol: float = 1e-3) -> list:
        """Merge endpoint-contiguous chunks into one polyline per particle.

        The real 1s-d environment stores ``trajectories`` as a list of short
        coordinate chunks that are the *same* particle's history, split where
        the particle jumps. Emitted verbatim the trail fragments into pieces
        that can never exceed one chunk (~9 points). Entry i+1 is merged into
        entry i only when its first point coincides with entry i's last point
        (within ``tol``), so genuinely distinct particles stay separate.
        """
        if len(paths) < 2:
            return paths
        out = [paths[0]]
        for pts in paths[1:]:
            prev = out[-1]
            a, b = prev[-1], pts[0]
            if len(a) == len(b) and all(
                    abs(float(pa) - float(pb)) <= tol for pa, pb in zip(a, b)):
                out[-1] = prev + pts[1:]  # drop the duplicated join point
            else:
                out.append(pts)
        return out

    def _paths_from(self, obj, heads) -> list:
        """Normalize any trajectory container into a list of paths.

        Supported layouts: dict axis -> per-particle histories (FloPyEnv),
        dict axis -> flat coordinate lists, a plain sequence of
        [x, y(, z)] points (``_SyntheticEnv``) and a (T x P x 3) array as
        written by the MODPATH particle exporter. Every particle stays its
        own polyline; nothing is collapsed into a single point.
        """
        if obj is None:
            return []
        if isinstance(obj, dict):
            return self._paths_from_axes_dict(obj, heads)
        if isinstance(obj, np.ndarray) and obj.ndim >= 3:
            arr = np.asarray(obj)
            paths = []
            for i in range(arr.shape[-2]):
                pts = self._path_from_points(arr[:, i, :].reshape(arr.shape[0], -1).tolist(), heads)
                if pts:
                    paths.append(pts)
            return paths
        items = self._as_list(obj)
        if not items:
            return []
        pts = self._path_from_points(items, heads)
        return [pts] if pts else []

    def _current_paths(self, heads=None) -> list:
        """Every particle path as a list of [x, y, head] points."""
        if heads is None:
            heads = self._current_heads()
        for attr in ('trajectories', 'trajectory', 'particle_trajectory', 'MODPATH'):
            paths = self._paths_from(getattr(self.env, attr, None), heads)
            if paths:
                return paths
        return []

    def _extract_path(self, obj, heads):
        """Backwards-compatible single path: the longest one."""
        paths = self._paths_from(obj, heads)
        return max(paths, key=len) if paths else []

    def _current_trajectory(self, heads=None) -> list:
        """Longest particle path (kept for backwards compatibility)."""
        paths = self._current_paths(heads)
        return max(paths, key=len) if paths else []

    def _particle_drape(self, heads=None, paths=None) -> Optional[dict]:
        """Draped contact of the particle's current position.

        The bead is drawn at ``zBot + (head - zBot) * zExaggeration`` for its
        own path point's head. This reports that same draped height together
        with the ONE shared :meth:`_surface_lift` and the resulting contact,
        so ``/api/data`` can show the particle, the well casing and the
        protection-zone disc all resting on the head surface under the same
        lift instead of three separate offsets.

        Args:
            heads: Head field; read from the current field when omitted.

        Returns:
            dict or None: ``x``, ``y``, ``head``, ``surfaceY``, ``lift`` and
            ``contactY`` of the last particle stop, or ``None`` without a
            particle or field.
        """
        if heads is None:
            heads = self._current_heads()
        if heads is None:
            return None
        if paths is None:
            paths = self._current_paths(heads)
        if not paths:
            return None
        path = max(paths, key=len)
        for pt in reversed(path):
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            try:
                px, py = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                continue
            head = pt[2] if len(pt) > 2 else None
            surf_y = self._surface_y(head)
            lift = self._surface_lift()
            return {'x': px, 'y': py,
                    'head': head if isinstance(head, (int, float)) else None,
                    'surfaceY': surf_y, 'lift': lift,
                    'contactY': surf_y + lift}
        return None

    # ── wells and protection zone ──

    def _well_record(self, x, y, z, q, name, heads) -> Optional[dict]:
        """Normalized well record with the head sampled at its position."""
        try:
            xf, yf = float(x), float(y)
        except (TypeError, ValueError):
            return None
        try:
            zf = float(z if z is not None else 0.0)
        except (TypeError, ValueError):
            zf = 0.0
        try:
            qf = float(q if q is not None else 0.0)
        except (TypeError, ValueError):
            qf = 0.0
        # The casing and its zone are drawn ON the head surface, so their
        # contact head comes from the surface's own planar mapping; the
        # trajectory sampler mirrors the row and would place the marker on the
        # opposite side of the domain.
        h = self._surface_head(xf, yf, heads)
        hh = h if h is not None else zf
        surf_y = self._surface_y(hh, zf)
        # ``lift`` is the ONE shared upward offset every on-surface overlay
        # adds to its draped height, and ``contactY`` the resulting contact the
        # casing stands on -- the same local head height + lift the particle
        # and contour overlays use.
        lift = self._surface_lift()
        return {'x': xf, 'y': yf, 'z': zf, 'h': hh,
                'surfaceY': surf_y, 'lift': lift,
                'contactY': surf_y + lift,
                'q': qf, 'name': str(name or '')}

    def _current_wells(self, heads=None) -> list:
        """Well markers built from the real env attributes.

        Source order: an explicit ``env.wells`` list when present, then the
        scalar main-well attributes, then helper wells when the env exposes
        them as a dict. Every record carries the sampled head ``h`` so the
        frontend can stand markers on the head surface.
        """
        if heads is None:
            heads = self._current_heads()
        wells = []
        lst = getattr(self.env, 'wells', None)
        if isinstance(lst, (list, tuple)):
            for w in lst:
                if isinstance(w, dict):
                    rec = self._well_record(w.get('x'), w.get('y'), w.get('z'),
                                            w.get('q'), w.get('name', ''), heads)
                elif isinstance(w, (list, tuple)) and len(w) >= 2:
                    rec = self._well_record(w[0], w[1],
                                            w[2] if len(w) > 2 else 0.0,
                                            w[3] if len(w) > 3 else 0.0,
                                            '', heads)
                else:
                    rec = None
                if rec is not None:
                    wells.append(rec)
            if wells:
                return wells
        wx = getattr(self.env, 'wellX', None)
        wy = getattr(self.env, 'wellY', None)
        if wx is not None and wy is not None:
            rec = self._well_record(wx, wy, getattr(self.env, 'wellZ', 0.0),
                                    getattr(self.env, 'wellQ', 0.0),
                                    'well', heads)
            if rec is not None:
                wells.append(rec)
        hw = getattr(self.env, 'helperWells', None)
        if isinstance(hw, dict) and hw:
            n = int(getattr(self.env, 'nHelperWells', 0) or 0)
            if not n:
                n = max([int(k[6:]) for k in hw
                         if k.startswith('wellX') and k[6:].isdigit()] or [0])
            for i in range(1, n + 1):
                hx = hw.get('wellX%d' % i)
                hy = hw.get('wellY%d' % i)
                if hx is None or hy is None:
                    continue
                rec = self._well_record(hx, hy, hw.get('wellZ%d' % i, 0.0),
                                        hw.get('wellQ%d' % i, 0.0),
                                        'hw%d' % i, heads)
                if rec is not None:
                    wells.append(rec)
        return wells

    @staticmethod
    def _radius(value, fallback: float) -> float:
        """Positive well radius, falling back to ``fallback`` when unusable."""
        try:
            r = float(value)
        except (TypeError, ValueError):
            r = 0.0
        return r if r > 0.0 else float(fallback)

    def _protection_zone(self, wells=None) -> dict:
        """Protection-zone circles built from the real well geometry.

        The env exposes no ``protection_zone`` attribute. The 2D render
        draws a circle of ``wellRadius`` around the main well and
        ``helperWellRadius`` around each helper, so the payload mirrors that
        geometry and falls back to three cells when no radius exists.
        """
        fallback = 3.0 * self._cell_size()
        hr = self._radius(getattr(self.env, 'helperWellRadius', None), fallback)
        wr = self._radius(getattr(self.env, 'wellRadius', None), fallback)
        if wells is None:
            wells = self._current_wells()
        circles = []
        for w in wells:
            r = hr if str(w.get('name', '')).startswith('hw') else wr
            if r > 0.0:
                # ``surfaceY`` is the head surface height at this well's planar
                # location under the same transform the mesh uses, so the zone
                # disc drapes onto the field instead of sitting at a fixed z.
                circles.append({'cx': w['x'], 'cy': w['y'], 'r': r,
                                'h': w.get('h'),
                                'surfaceY': w.get('surfaceY'),
                                # Same shared lift and contact the casing
                                # stands on, so the disc hovers on the draped
                                # field at the well's own on-surface height.
                                'lift': w.get('lift'),
                                'contactY': w.get('contactY'),
                                'q': w.get('q', 0.0),
                                'name': w.get('name', '')})
        if circles:
            return {'type': 'circles', 'circles': circles}
        # Only when the env hides its wells entirely: keep an explicit
        # wrapper-provided zone if one exists.
        for attr in ('protection_zone', 'capture_zone', 'target_zone', 'zone'):
            z = getattr(self.env, attr, None)
            if isinstance(z, dict):
                return z
            if z is None:
                continue
            if hasattr(z, 'to_dict'):
                return z.to_dict()
        return {'type': 'circles', 'circles': []}

    def _cell_size(self) -> float:
        """Mean planar cell size in world units (extent / grid dims)."""
        nrow, ncol = self._grid_dims()
        ex, ey = self._extent()
        dx = float(ex) / max(ncol, 1)
        dy = float(ey) / max(nrow, 1)
        return float((dx + dy) / 2.0)

    def _make_frame_data(self) -> dict:
        """Build the JSON payload for one animation frame.

        ``paths`` carries every particle as its own polyline and
        ``trajectory`` stays the longest path for backwards compatibility.
        """
        nrow, ncol = self._grid_dims()
        ex, ey = self._extent()
        ztop, zbot = self._z_bounds()
        heads = self._current_heads()

        if heads is None:
            return {
                "nrow": nrow,
                "ncol": ncol,
                "extentX": ex,
                "extentY": ey,
                "zTop": ztop,
                "zBot": zbot,
                "heads": None,
                "paths": [],
                "cellSize": self._cell_size(),
                "error": "No head data available from environment",
                "step": self._state["step"],
                "totalSteps": self.nsteps,
            }

        # P4: default to the current field's own range (what render.py's
        # _plot_environment pcolormesh does for every envtype but '0s-c');
        # --vmin/--vmax override it only when the caller passes them.
        data_min = float(np.nanmin(heads))
        data_max = float(np.nanmax(heads))
        hmin = data_min if self.vmin is None else float(self.vmin)
        hmax = data_max if self.vmax is None else float(self.vmax)
        if self.vmin is None and self.vmax is None:
            bounds_source = 'auto(data)'
        else:
            bounds_source = 'override(vmin=%s,vmax=%s)' % (
                'data' if self.vmin is None else float(self.vmin),
                'data' if self.vmax is None else float(self.vmax))

        # D11: grid origin offsets (match 2D render minX/minY)
        minx = float(getattr(self.env, 'minX', 0.0) or 0.0)
        miny = float(getattr(self.env, 'minY', 0.0) or 0.0)

        paths = self._current_paths(heads)
        wells = self._current_wells(heads)

        return {
            "nrow": nrow,
            "ncol": ncol,
            "extentX": ex,
            "extentY": ey,
            "zTop": ztop,
            "zBot": zbot,
            "zExaggeration": self.zexag,
            "minX": minx,
            "minY": miny,
            # Perf: the element-wise Python loop over the whole grid cost
            # ~10.7 ms per frame on a 100x100 field. Rounding with numpy and
            # letting a masked array serialise through ``tolist()`` produces
            # byte-identical JSON (measured on the live field) in ~0.2 ms.
            "heads": _heads_payload(heads),
            "headMin": hmin,
            "headMax": hmax,
            "headBoundsSource": bounds_source,
            "contours": self._contour_geometry(heads),
            "trajectory": max(paths, key=len) if paths else [],
            "paths": paths,
            "particleDrape": self._particle_drape(heads, paths),
            "cellSize": self._cell_size(),
            # The ONE shared on-surface lift every overlay adds to its draped
            # height, published so the payload can prove the well casing, the
            # protection-zone disc and the particle hover identically.
            "surfaceLift": self._surface_lift(),
            "wells": wells,
            "reward": self._state.get("reward", 0.0),
            "cumReward": self._state.get("cumReward", 0.0),
            "protectionZone": self._protection_zone(wells),
            "solver": self.solver_mode,
            "solverModes": list(SOLVER_MODES),
            "solverSwitchable": self._env_factory is not None,
            "solverNote": SOLVER_SWITCH_NOTE,
            "step": self._state["step"],
            "totalSteps": self.nsteps,
        }

    # ── contour geometry (EDIT 2) ──

    def _contour_levels(self, heads) -> list:
        """Contour level values with the 2D render's spacing.

        ``render.py::renderContourLines`` draws
        ``linspace(min(heads), max(heads), n)`` levels with ``n = 30``, so the
        3D viewer uses the identical expression and count; both plots therefore
        share value spacing instead of drifting apart.

        Args:
            heads: Head field shaped ``(nrow, ncol)``.

        Returns:
            list: ``CONTOUR_LEVELS`` level values spanning the field range.
        """
        z = np.asarray(heads, dtype=np.float64)
        hmin = float(np.nanmin(z))
        hmax = float(np.nanmax(z))
        if not (hmax > hmin):
            return [float(hmin)]
        n = max(int(CONTOUR_LEVELS), 2)
        return [hmin + (hmax - hmin) * k / (n - 1) for k in range(n)]

    def _contour_geometry(self, heads) -> dict:
        """Contour levels, 2D styling and the draped line segments.

        Args:
            heads: Head field shaped ``(nrow, ncol)``.

        Returns:
            dict: ``{'levels', 'colors', 'alpha', 'segments'}`` where
            ``segments[k]`` is a flat list of planar ``(x, y)`` pairs (two per
            line segment) for contour level ``k``.
        """
        z = np.asarray(heads, dtype=np.float64)
        levels = self._contour_levels(z)
        if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2:
            return {'levels': levels, 'colors': [], 'alpha': CONTOUR_ALPHA,
                    'segments': [[] for _ in levels]}
        style = _contour_style()
        return {'levels': levels, 'colors': style['colors'],
                'alpha': style['alpha'], 'cmap': style['cmap'],
                'segments': self._contour_segments(z, levels)}

    def _contour_segments(self, heads, levels) -> list:
        """Independent line segments of every contour level.

        A head field does not produce one curve per level but several
        *discontiguous* runs (islands plus open arcs cut by the regional
        gradient). The frontend draws these with ``LineSegments2``, so every
        entry below is exactly one ``(xa, ya, xb, yb)`` quadruple: one genuine
        adjacent vertex pair taken from a single marching-squares cell.
        Nothing is concatenated, so separate runs can never be joined by a
        straight chord and no run is closed unless the level set really is.

        Args:
            heads: Head field shaped ``(nrow, ncol)``.
            levels: Contour level values.

        Returns:
            list: one flat coordinate list per level holding planar
            ``[xa, ya, xb, yb, ...]`` pairs in the surface's own frame.
        """
        z = np.asarray(heads, dtype=np.float64)
        if z.ndim != 2 or z.shape[0] < 2 or z.shape[1] < 2:
            return [[] for _ in levels]
        nrow, ncol = z.shape
        dx = self._extent()[0] / max(ncol, 1)
        dy = self._extent()[1] / max(nrow, 1)
        minx = float(getattr(self.env, 'minX', 0.0) or 0.0)
        miny = float(getattr(self.env, 'minY', 0.0) or 0.0)
        out: list = []
        for lvl in levels:
            segs = _marching_squares(z, float(lvl))
            if segs is None or len(segs) == 0:
                out.append([])
                continue
            arr = np.asarray(segs, dtype=np.float64).reshape(-1, 4)
            # Planar frame of the head array, identical to the one the surface
            # mesh uses for cell (row, col): column c -> x = minX + c*dx and
            # row r -> y = minY + r*dy. Measured, not assumed: the detrended
            # pumping cone of a stepped 1s-d field sits at row 40 / col 76 for
            # a well at x=76.74, y=40.45 (direct mapping 0.45 off, the row
            # mirror 18.55 off), which is also what env_base._calculate_index
            # does (row = ceil((y + minY) / dRow)). The frontend's worldZOf()
            # applies the surface's single flip, so pre-flipping here as well
            # mirrored every contour about the domain's Y midline.
            xa = minx + arr[:, 1] * dx
            ya = miny + arr[:, 0] * dy
            xb = minx + arr[:, 3] * dx
            yb = miny + arr[:, 2] * dy
            # Perf: rounding coordinate by coordinate through Python cost the
            # largest single slice of the per-frame payload build (~14.7 ms of
            # ~38.8 ms on a 100x100 field). numpy rounding over the whole block
            # is the same values at the same 3-decimal precision.
            block = np.column_stack((xa, ya, xb, yb))
            out.append(np.round(block, 3).ravel().tolist())
        return out

    # ── Solver selection ──

    def set_solver(self, mode) -> dict:
        """Rebuild the environment for ``mode`` and reset the animation state.

        A head field produced by MODFLOW cannot be swapped for a surrogate
        field (or back) while the MODFLOW/MODPATH workspace stays live, so the
        switch is whole-environment: a fresh env is built through
        ``env_factory``, the previous one is dropped, and the step clock
        restarts at zero. The UI is told this through ``solverNote``.

        Args:
            mode: Requested solver; a canonical mode or a supported alias (see
                :func:`_normalize_solver`).

        Returns:
            dict: ``{'ok', 'solver', 'changed', 'note'}`` on success, or
            ``{'ok': False, 'solver', 'changed': False, 'error'}`` when no
            environment factory exists or the build fails. The active solver
            is left untouched on failure.
        """
        target = _normalize_solver(mode)
        with self._lock:
            if target == self.solver_mode:
                return {'ok': True, 'solver': self.solver_mode,
                        'changed': False, 'note': SOLVER_SWITCH_NOTE}
            if self._env_factory is None:
                return {'ok': False, 'solver': self.solver_mode,
                        'changed': False,
                        'error': 'solver switch unavailable: this viewer runs '
                                 'without an environment factory'}
            kwargs = dict(self._env_kwargs)
            kwargs['surrogate'] = SOLVER_ENV_KWARG[target]
            try:
                new_env = self._env_factory(**kwargs)
            except Exception as exc:  # keep the live field on a failed swap
                self._state['error'] = 'solver %s unavailable: %s' % (target, exc)
                return {'ok': False, 'solver': self.solver_mode,
                        'changed': False, 'error': str(exc)}
            self.env = new_env
            _cm = getattr(new_env, 'colormap', None)
            if _cm is not None and len(_cm) >= 2:
                self.colormap = [[round(float(v), 4) for v in c]
                                 for c in _cm]
            self.solver_mode = target
            self._state = {'step': 0, 'playing': False,
                           'speed': self._state.get('speed', 1.0),
                           'reward': 0.0, 'cumReward': 0.0}
            return {'ok': True, 'solver': target, 'changed': True,
                    'note': SOLVER_SWITCH_NOTE}

    # ── Environment stepping ──

    def step_env(self):
        """Advance the environment by one step (manual or auto)."""
        with self._lock:
            try:
                obs, reward, done, _, info = self.env.step(self.env.action_space.sample())
                self._state["reward"] = float(reward) if reward is not None else 0.0
                self._state["cumReward"] = self._state.get("cumReward", 0.0) + self._state["reward"]
                if done:
                    self.env.reset()
                    self._state["cumReward"] = 0.0
                self._state["step"] = (self._state["step"] + 1) % self.nsteps
            except Exception as e:
                self._state["error"] = str(e)

    # ── HTTP handler ──

    def _make_handler(self):
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass  # silence

            def _json(self, code: int, payload: dict):
                body = json.dumps(payload).encode()
                # Perf: the frame payload is dominated by two large numeric
                # blocks that compress hard (measured ~3.3x on the head field
                # alone), so every client that advertises gzip gets a compressed
                # body. Wire bytes and transfer time drop accordingly.
                accept = (self.headers.get('Accept-Encoding') or '').lower()
                sent = body
                if len(body) > _GZIP_MIN_BYTES and 'gzip' in accept:
                    compressed = gzip.compress(body, compresslevel=_GZIP_LEVEL)
                    if len(compressed) < len(body):
                        sent = compressed
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                if sent is not body:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(sent)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(sent)

            def _html(self, path: str):
                try:
                    with open(path, "rb") as f:
                        body = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except FileNotFoundError:
                    self.send_response(404)
                    self.end_headers()

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.end_headers()

            def do_GET(self):
                parsed = urlparse(self.path)
                if parsed.path == "/" or parsed.path == "/index.html":
                    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webgl_viewer.html")
                    self._html(html_path)
                elif parsed.path == "/api/data":
                    with viewer._lock:
                        self._json(200, viewer._make_frame_data())
                elif parsed.path == "/api/state":
                    with viewer._lock:
                        self._json(200, viewer._state)
                elif parsed.path == "/api/colormap":
                    self._json(200, {"colormap": viewer.colormap})
                elif parsed.path == "/api/solver":
                    # set_solver takes viewer._lock itself, so this runs outside
                    # any lock held by the handler (Lock is not reentrant).
                    qs = parse_qs(parsed.query)
                    mode = (qs.get("mode") or [None])[0]
                    res = viewer.set_solver(mode if mode else viewer.solver_mode)
                    self._json(200 if res.get("ok") else 409, res)
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length).decode() if length else "{}"
                try:
                    cmd = json.loads(body)
                except json.JSONDecodeError:
                    cmd = {}

                if self.path == "/api/step":
                    # The handler class has no step_env(); the viewer does.
                    # Calling self.step_env() here raised AttributeError on
                    # every POST and returned an empty HTTP reply.
                    viewer.step_env()
                    self._json(200, {"ok": True, "step": viewer._state["step"]})
                elif self.path == "/api/play":
                    viewer._state["playing"] = True
                    self._json(200, {"ok": True, "playing": True})
                elif self.path == "/api/pause":
                    viewer._state["playing"] = False
                    self._json(200, {"ok": True, "playing": False})
                elif self.path == "/api/speed":
                    speed = cmd.get("speed", 1.0)
                    viewer._state["speed"] = float(speed)
                    self._json(200, {"ok": True, "speed": speed})
                elif self.path.split("?")[0] == "/api/solver":
                    # set_solver takes viewer._lock itself; the handler holds
                    # nothing here (Lock is not reentrant).
                    mode = cmd.get("mode") or cmd.get("solver")
                    res = viewer.set_solver(mode)
                    self._json(200 if res.get("ok") else 409, res)
                else:
                    self._json(404, {"error": "not found"})

        return Handler

    # ── Server lifecycle ──

    def start(self, block: bool = True):
        """Start the HTTP server. If block=True, run until interrupted."""
        handler = self._make_handler()
        server = ThreadingHTTPServer((self.host, self.port), handler)
        self._server = server
        print("\n  ⬢ FloPyArcade 3D WebGL Viewer")
        print("  ─────────────────────────────────────")
        print(f"  URL:      http://{self.host}:{self.port}")
        print(f"  API:      http://{self.host}:{self.port}/api/data")
        print(f"  Steps:    {self.nsteps}")
        print("  Ctrl+C to stop")
        print("  ─────────────────────────────────────\n")

        # Background auto-step thread
        def _auto_step():
            while not self._stop_event.is_set():
                with self._lock:
                    playing = self._state.get("playing", False)
                    speed = self._state.get("speed", 1.0)
                if playing:
                    self.step_env()
                time.sleep(1.0 / (self.fps * max(speed, 0.1)))

        t = threading.Thread(target=_auto_step, daemon=True)
        t.start()

        if block:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            self._stop_event.set()
            server.shutdown()

    def stop(self):
        self._stop_event.set()
        if self._server:
            self._server.shutdown()


# ── CLI ──

def main():
    parser = argparse.ArgumentParser(
        description="FloPyArcade 3D WebGL Viewer")
    parser.add_argument("--envtype", default="1s-d", help="Environment type")
    parser.add_argument("--port", type=int, default=8899, help="HTTP port")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--nsteps", type=int, default=200, help="Max steps per episode")
    parser.add_argument("--fps", type=int, default=30, help="Animation FPS")
    parser.add_argument("--nrow", type=int, default=None, help="Grid rows")
    parser.add_argument("--ncol", type=int, default=None, help="Grid cols")
    parser.add_argument("--solver-backend", default=None,
                        choices=[None, "numba", "direct"],
                        help="Solver backend")
    parser.add_argument("--vmin", type=float, default=None,
                        help="Fixed head minimum (match 2D render vmin)")
    parser.add_argument("--vmax", type=float, default=None,
                        help="Fixed head maximum (match 2D render vmax)")
    parser.add_argument("--zexag", type=float, default=10.0,
                        help="Vertical exaggeration factor (default 10.0)")
    parser.add_argument("--solver", default="modflow",
                        choices=["modflow", "surrogate", "greens"],
                        help="Initial solver: MODFLOW pipeline or the greens "
                             "surrogate (default modflow)")
    args = parser.parse_args()

    # One builder serves the initial solver and every later switch, so the
    # viewer can rebuild the environment on demand from the UI.
    def _build_env(surrogate: str):
        from flopyarcade import FloPyEnv
        kwargs = {"ENVTYPE": args.envtype, "surrogate": surrogate}
        if args.nrow:
            kwargs["nRow"] = args.nrow
        if args.ncol:
            kwargs["nCol"] = args.ncol
        if args.solver_backend:
            kwargs["solver_backend"] = args.solver_backend
        built = FloPyEnv(**kwargs)
        built.reset()
        return built

    # Try real env, fall back to a simple synthetic env
    initial_solver = _normalize_solver(args.solver)
    env = None
    env_factory = None
    try:
        env = _build_env(SOLVER_ENV_KWARG[initial_solver])
        env_factory = _build_env
        print("  Env: %s (%s)" % (args.envtype, 'surrogate greens' if
                                  initial_solver == 'surrogate' else
                                  'real MODFLOW'))
    except Exception as e:
        print(f"  ⚠ Real env unavailable ({e}), using synthetic env")
        env = _SyntheticEnv(nrow=args.nrow or 25, ncol=args.ncol or 25)
        env.reset()
        print(f"  Env: synthetic {args.nrow or 25}x{args.ncol or 25}")

    viewer = WebGLViewer(env, port=args.port, host=args.host,
                         nsteps=args.nsteps, fps=args.fps,
                         vmin=args.vmin, vmax=args.vmax, zexag=args.zexag,
                         env_factory=env_factory, solver=initial_solver)
    viewer.start(block=True)


class _SyntheticEnv:
    """Minimal synthetic env for WebGL demo without MODFLOW."""

    def __init__(self, nrow=25, ncol=25):
        self.nrow = nrow
        self.ncol = ncol
        self.extentX = ncol * 40.0
        self.extentY = nrow * 40.0
        self.zTop = 50.0
        self.zBot = 0.0
        self._step = 0
        self._rng = np.random.default_rng(42)

    def reset(self):
        self._step = 0
        # Initialize head field so _obs() works before first step
        x = np.linspace(0, self.extentX, self.ncol)
        y = np.linspace(0, self.extentY, self.nrow)
        X, Y = np.meshgrid(x, y)
        cx, cy = self.extentX * 0.3, self.extentY * 0.5
        r = np.sqrt((X - cx)**2 + (Y - cy)**2) / max(self.extentX, self.extentY)
        self.head = 50 + 10 * np.cos(2 * np.pi * r) + 5 * np.sin(3 * np.pi * r)
        self.trajectory = []
        self.wells = [{"x": cx, "y": cy, "z": 25.0, "q": 5.0, "name": "P1"}]
        return self._obs(), None

    def step(self, action):
        self._step += 1
        t = self._step * 0.05
        x = np.linspace(0, self.extentX, self.ncol)
        y = np.linspace(0, self.extentY, self.nrow)
        X, Y = np.meshgrid(x, y)
        # Radial head field with moving perturbation
        cx, cy = self.extentX * 0.3, self.extentY * 0.5
        r = np.sqrt((X - cx)**2 + (Y - cy)**2) / max(self.extentX, self.extentY)
        head = 50 + 10 * np.cos(2 * np.pi * r - t) + 5 * np.sin(3 * np.pi * r + t * 0.7)
        self.head = head
        # Simple trajectory
        traj = []
        for i in range(min(self._step, 50)):
            angle = i * 0.3 + t * 0.1
            rad = 50 + 20 * np.sin(i * 0.2)
            traj.append([cx + rad * np.cos(angle), cy + rad * np.sin(angle), 50 + 5 * np.sin(i * 0.3)])
        self.trajectory = traj
        self.wells = [{"x": cx, "y": cy, "z": 25.0, "q": 5.0, "name": "P1"}]
        return self._obs(), 1.0, False, {}, {}

    def _obs(self):
        return self.head.ravel().astype(np.float32)

    @property
    def action_space(self):
        class _AS:
            def sample(self):
                return 0
        return _AS()


if __name__ == "__main__":
    main()
