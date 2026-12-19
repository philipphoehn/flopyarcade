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

# Default colormap (128 stops, R-G-B 0-1)
def _build_colormap(n: int = 128) -> list:
    """Build the FloPyArcade terrain colormap."""
    colors = []
    for i in range(n):
        t = i / (n - 1)
        if t < 0.4:
            # deep blue to teal
            r = 0.02 * (1 - t / 0.4)
            g = 0.05 + 0.45 * (t / 0.4)
            b = 0.25 + 0.25 * (t / 0.4)
        elif t < 0.7:
            # teal to yellow
            tt = (t - 0.4) / 0.3
            r = 0.0 + 0.9 * tt
            g = 0.5 + 0.3 * tt
            b = 0.5 - 0.3 * tt
        else:
            # yellow to white
            tt = (t - 0.7) / 0.3
            r = 0.9 + 0.1 * tt
            g = 0.8 + 0.2 * tt
            b = 0.2 + 0.8 * tt
        colors.append([round(r, 4), round(g, 4), round(b, 4)])
    return colors


class WebGLViewer:
    """Serves the 3D WebGL viewer with a JSON data API."""

    def __init__(self, env, port: int = 8899, host: str = "127.0.0.1",
                 nsteps: int = 200, fps: int = 30):
        self.env = env
        self.port = port
        self.host = host
        self.nsteps = nsteps
        self.fps = fps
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
        """Get current head field as 2D array (nrow x ncol)."""
        h = None
        for attr in ('head', 'Head', 'h', 'heads'):
            h = getattr(self.env, attr, None)
            if h is not None:
                break
        if h is None:
            return None
        return np.asarray(h, dtype=np.float64).reshape(self._grid_dims())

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

        hmin = float(heads.min())
        hmax = float(heads.max())

        data = {
            "nrow": nrow,
            "ncol": ncol,
            "extentX": ex,
            "extentY": ey,
            "zTop": ztop,
            "zBot": zbot,
            "zExaggeration": 1.0,
            "heads": heads.tolist(),
            "headMin": hmin,
            "headMax": hmax,
            "trajectory": self._current_trajectory(),
            "wells": self._current_wells(),
            "step": self._state["step"],
            "totalSteps": self.nsteps,
        }
        return data

    # ── Environment stepping ──

    def step_env(self):
        """Advance the environment by one step."""
        with self._lock:
            try:
                obs, reward, done, _, info = self.env.step(self.env.action_space.sample())
                if done:
                    self.env.reset()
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
                         nsteps=args.nsteps, fps=args.fps)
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
