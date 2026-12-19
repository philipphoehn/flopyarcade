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
                 zexag: float = 1.0):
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

    def _current_trajectory(self) -> list:
        """Get particle trajectory as list of [x, y, z]."""
        traj = None
        for attr in ('trajectory', 'trajectories', 'particle_trajectory', 'MODPATH'):
            traj = getattr(self.env, attr, None)
            if traj is not None:
                break
        if traj is None:
            return []
        if isinstance(traj, list):
            return traj
        if isinstance(traj, np.ndarray):
            return traj.tolist()
        return []

    def _current_wells(self) -> list:
        """Get well positions as list of dicts."""
        wells = getattr(self.env, 'wells', None) or getattr(self.env, 'Wells', None)
        if wells is None:
            return []
        if isinstance(wells, list):
            return wells
        return []

    def _make_frame_data(self) -> dict:
        """Build the JSON payload for one frame."""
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
                "error": "No head data available from environment",
                "step": self._state["step"],
                "totalSteps": self.nsteps,
            }

        # P4: Use fixed range if set, else auto from data
        hmin = float(np.nanmin(heads))
        hmax = float(np.nanmax(heads))
        if self.vmin is not None:
            hmin = float(self.vmin)
        if self.vmax is not None:
            hmax = float(self.vmax)

        # D11: Grid origin offsets (match 2D render minX/minY)
        minx = getattr(self.env, 'minX', 0.0) or 0.0
        miny = getattr(self.env, 'minY', 0.0) or 0.0

        data = {
            "nrow": nrow,
            "ncol": ncol,
            "extentX": ex,
            "extentY": ey,
            "zTop": ztop,
            "zBot": zbot,
            "zExaggeration": self.zexag,
            "minX": float(minx),
            "minY": float(miny),
            "heads": [[(None if np.isnan(v) else round(float(v), 4)) for v in row] for row in heads],
            "headMin": hmin,
            "headMax": hmax,
            "trajectory": self._current_trajectory(),
            "wells": self._current_wells(),
            "reward": self._state.get("reward", 0.0),
            "cumReward": self._state.get("cumReward", 0.0),
            "protectionZone": self._protection_zone(),
            "step": self._state["step"],
            "totalSteps": self.nsteps,
        }
        return data

    def _protection_zone(self) -> dict:
        """Get protection zone boundary from env attributes."""
        for attr in ('protection_zone', 'capture_zone', 'target_zone', 'zone'):
            z = getattr(self.env, attr, None)
            if z is not None:
                if isinstance(z, dict):
                    return z
                if hasattr(z, 'to_dict'):
                    return z.to_dict()
        # Fallback: circular zone at domain center
        ex, ey = self._extent()
        return {'type': 'circle', 'cx': ex * 0.5, 'cy': ey * 0.5, 'r': min(ex, ey) * 0.25}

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
                    self.step_env()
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
    parser.add_argument("--zexag", type=float, default=1.0,
                        help="Vertical exaggeration factor (default 1.0)")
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
