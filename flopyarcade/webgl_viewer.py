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
import json
import math
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from typing import Optional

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


class WebGLViewer:
    """Serves the 3D WebGL viewer with a JSON data API."""

    def __init__(self, env, port: int = 8899, host: str = "127.0.0.1",
                 nsteps: int = 200, fps: int = 30,
                 vmin: float = None, vmax: float = None,
                 zexag: float = 10.0):
        self.env = env
        self.port = port
        self.host = host
        self.nsteps = nsteps
        self.fps = fps
        # P4: Fixed head range (try env attrs, then CLI, then auto)
        self.vmin = vmin
        self.vmax = vmax
        if self.vmin is None:
            self.vmin = getattr(env, 'chd_east', None)
        if self.vmax is None:
            self.vmax = getattr(env, 'chd_west', None)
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
        self._state = {"step": 0, "playing": False, "speed": 1.0}
        self._lock = threading.Lock()
        self._server = None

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

    def _current_heads(self) -> np.ndarray:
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

    def _sample_head(self, x, y, heads=None):
        """Bilinear sample of the head field at plan coordinates (x, y)."""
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
        ir = float(np.clip(nrow - 1 - (float(y) - miny) / max(dy, 1e-9),
                            0, max(nrow - 1, 0)))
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
        h = self._sample_head(xf, yf, heads)
        return {'x': xf, 'y': yf, 'z': zf,
                'h': h if h is not None else zf,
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

    def _protection_zone(self) -> dict:
        """Protection-zone circles built from the real well geometry.

        The env exposes no ``protection_zone`` attribute. The 2D render
        draws a circle of ``wellRadius`` around the main well and
        ``helperWellRadius`` around each helper, so the payload mirrors that
        geometry and falls back to three cells when no radius exists.
        """
        fallback = 3.0 * self._cell_size()
        hr = self._radius(getattr(self.env, 'helperWellRadius', None), fallback)
        wr = self._radius(getattr(self.env, 'wellRadius', None), fallback)
        circles = []
        for w in self._current_wells():
            r = hr if str(w.get('name', '')).startswith('hw') else wr
            if r > 0.0:
                circles.append({'cx': w['x'], 'cy': w['y'], 'r': r,
                                'h': w.get('h'), 'q': w.get('q', 0.0),
                                'name': w.get('name', '')})
        if circles:
            return {'type': 'circles', 'circles': circles}
        # Only when the env hides its wells entirely: keep an explicit
        # wrapper-provided zone if one exists.
        for attr in ('protection_zone', 'capture_zone', 'target_zone', 'zone'):
            z = getattr(self.env, attr, None)
            if isinstance(z, dict):
                return z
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

        # P4: fixed head range when the caller pins one, else derive from data
        hmin = float(np.nanmin(heads))
        hmax = float(np.nanmax(heads))
        if self.vmin is not None:
            hmin = float(self.vmin)
        if self.vmax is not None:
            hmax = float(self.vmax)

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
            "heads": [[(None if np.isnan(v) else round(float(v), 4))
                       for v in row] for row in heads],
            "headMin": hmin,
            "headMax": hmax,
            "trajectory": max(paths, key=len) if paths else [],
            "paths": paths,
            "cellSize": self._cell_size(),
            "wells": wells,
            "reward": self._state.get("reward", 0.0),
            "cumReward": self._state.get("cumReward", 0.0),
            "protectionZone": self._protection_zone(),
            "step": self._state["step"],
            "totalSteps": self.nsteps,
        }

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
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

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
                if self.path == "/" or self.path == "/index.html":
                    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webgl_viewer.html")
                    self._html(html_path)
                elif self.path == "/api/data":
                    with viewer._lock:
                        self._json(200, viewer._make_frame_data())
                elif self.path == "/api/state":
                    with viewer._lock:
                        self._json(200, viewer._state)
                elif self.path == "/api/colormap":
                    self._json(200, {"colormap": viewer.colormap})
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
                else:
                    self._json(404, {"error": "not found"})

        return Handler

    # ── Server lifecycle ──

    def start(self, block: bool = True):
        """Start the HTTP server. If block=True, run until interrupted."""
        handler = self._make_handler()
        self._server = ThreadingHTTPServer((self.host, self.port), handler)
        print(f"\n  ⬢ FloPyArcade 3D WebGL Viewer")
        print(f"  ─────────────────────────────────────")
        print(f"  URL:      http://{self.host}:{self.port}")
        print(f"  API:      http://{self.host}:{self.port}/api/data")
        print(f"  Steps:    {self.nsteps}")
        print(f"  Ctrl+C to stop")
        print(f"  ─────────────────────────────────────\n")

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
                self._server.serve_forever()
            except KeyboardInterrupt:
                pass
            self._stop_event.set()
            self._server.shutdown()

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
    args = parser.parse_args()

    # Try real env, fall back to a simple synthetic env
    env = None
    try:
        from flopyarcade import FloPyEnv
        kwargs = {"ENVTYPE": args.envtype}
        if args.nrow:
            kwargs["nRow"] = args.nrow
        if args.ncol:
            kwargs["nCol"] = args.ncol
        if args.solver_backend:
            kwargs["solver_backend"] = args.solver_backend
        env = FloPyEnv(**kwargs)
        env.reset()
        print(f"  Env: {args.envtype} (real MODFLOW)")
    except Exception as e:
        print(f"  ⚠ Real env unavailable ({e}), using synthetic env")
        env = _SyntheticEnv(nrow=args.nrow or 25, ncol=args.ncol or 25)
        env.reset()
        print(f"  Env: synthetic {args.nrow or 25}x{args.ncol or 25}")

    viewer = WebGLViewer(env, port=args.port, host=args.host,
                         nsteps=args.nsteps, fps=args.fps,
                         vmin=args.vmin, vmax=args.vmax, zexag=args.zexag)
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
