#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
FloPyArcade — Surrogate Boost (C1)
==================================
Hybrid surrogate-accelerated step for reinforcement learning.

Replaces the expensive MODFLOW+MODPATH solve with an analytical
Darcy-law particle advection for *fast* steps, and re-grounds the
head field with a real MODFLOW solve every *N* steps (self-correcting).
Particle advection is always analytical (Darcy), ensuring consistency
and avoiding MODPATH binary dependencies.

Usage
-----
    from flopyarcade import FloPyEnv, SurrogateBoost

    env = FloPyEnv(ENVTYPE='1s-d', nRow=100, nCol=100, flagRender=False,
                   flagSavePlot=False, initWithSolution=True)
    boost = SurrogateBoost(env, fast_steps=9)

    obs, reward, done, trunc, info = boost.reset(seed=42)
    obs, reward, done, trunc, info = boost.step('up')

Pip distribution
----------------
This module ships as part of the `flopyarcade` package (pure Python).
No model file is required for the analytical (steady-state) surrogate.
For learned surrogates (CNN, U-Net) pass `surrogate_model='path.onnx'`
and the ONNX Runtime will be used if installed.
"""

from __future__ import annotations

import time
import warnings
from typing import Optional, Tuple, Any

import numpy as np


# ---------------------------------------------------------------------------
# Attribute extraction helpers (handle both naming conventions)
# ---------------------------------------------------------------------------

def _get_hydraulic_conductivity(env) -> float:
    """Extract K from the environment. Tries multiple paths, defaults to 10.0."""
    # Direct env attribute
    if hasattr(env, 'K'):
        try:
            return float(env.K)
        except (TypeError, ValueError):
            pass
    # MF2005 LPF: lpf.hk (Util3d) or lpf.hc or lpf.K
    if hasattr(env, 'mf') and env.mf is not None:
        mf = env.mf
        if hasattr(mf, 'lpf') and mf.lpf is not None:
            lpf = mf.lpf
            for attr in ('hk', 'hc', 'K'):
                if not hasattr(lpf, attr):
                    continue
                val = getattr(lpf, attr)
                # Skip MagicMock / non-numeric values
                if type(val).__name__ == 'Mock' or type(val).__name__.startswith('Magic'):
                    continue
                try:
                    arr = np.asarray(val.array if hasattr(val, 'array') else val, dtype=np.float64)
                    if arr.size > 0 and np.isfinite(arr).any():
                        return float(np.mean(arr))
                except (AttributeError, TypeError, ValueError):
                    pass
                try:
                    return float(val)
                except (TypeError, ValueError):
                    pass
    # Last resort
    return 10.0


def _get_porosity(env) -> float:
    """Extract effective porosity. MODPATH setup uses 0.2."""
    for attr in ('nPor', 'porosity', 'effective_porosity'):
        if hasattr(env, attr):
            try:
                return float(getattr(env, attr))
            except (TypeError, ValueError):
                pass
    return 0.2


def _get_head_field(env) -> np.ndarray:
    """Return the current head field as a 2D array (single layer)."""
    h = np.asarray(env.heads, dtype=np.float64)
    if h.ndim == 3:
        h = h[0]
    return h


def _get_grid(env):
    """Return (cell_r, cell_c, nrow, ncol) with fallbacks."""
    cell_r = getattr(env, 'dRow', None)
    if cell_r is None:
        cell_r = getattr(env, 'delr', 1.0)
    cell_c = getattr(env, 'dCol', None)
    if cell_c is None:
        cell_c = getattr(env, 'delc', 1.0)
    head = _get_head_field(env)
    nrow, ncol = head.shape
    return float(cell_r), float(cell_c), nrow, ncol


# ---------------------------------------------------------------------------
# Core analytical step
# ---------------------------------------------------------------------------

def _darcy_velocity(head: np.ndarray, x: float, y: float,
                    K: float, n: float,
                    cell_r: float, cell_c: float,
                    nrow: int, ncol: int) -> Tuple[float, float]:
    """Compute Darcy velocity at (x, y) via central differences.

    Coordinate mapping (matching flopyarcade's convention):
        - x: 0 .. extentX  (columns, left to right)
        - y: 0 .. extentY  (rows, bottom to top)
        - MODFLOW row 0 is top, so:  iRow = nrow - 1 - int(y / cell_r)
    """
    c = int(np.clip(x / cell_c, 0, ncol - 1))
    r = nrow - 1 - int(np.clip(y / cell_r, 0, nrow - 1))

    c0 = max(c - 1, 0)
    c1 = min(c + 1, ncol - 1)
    r0 = max(r - 1, 0)
    r1 = min(r + 1, nrow - 1)

    dc = (c1 - c0) * cell_c if c1 != c0 else cell_c
    dr = (r1 - r0) * cell_r if r1 != r0 else cell_r

    dhdx = (head[r, c1] - head[r, c0]) / dc
    dhdy = -(head[r1, c] - head[r0, c]) / dr

    vx = -(K / n) * dhdx
    vy = -(K / n) * dhdy
    return vx, vy


def analytical_darcy_step(env, dt: float = 1.0, n_substeps: int = 8) -> None:
    """Advance the particle by one RK4-integrated Darcy step.

    Uses 4th-order Runge-Kutta with N substeps for high accuracy while
    remaining pure-numpy (no solver binary needed).

    Mutates env.particleCoords and appends to trajectories.
    Does NOT call MODFLOW or MODPATH.

    Args:
        env: FloPyEnv instance (must have heads, particleCoords set).
        dt: Time step in days (default 1.0).
        n_substeps: Number of RK4 substeps (default 8 → 32 velocity evals).
    """
    K = _get_hydraulic_conductivity(env)
    n = _get_porosity(env)
    head = _get_head_field(env)
    cell_r, cell_c, nrow, ncol = _get_grid(env)
    extent_x = getattr(env, 'extentX', ncol * cell_c)
    extent_y = getattr(env, 'extentY', nrow * cell_r)

    px, py, pz = env.particleCoords
    x0, y0 = px, py  # save original for trajectory
    h = head  # shorthand
    dx_sub = dt / n_substeps

    for _ in range(n_substeps):
        # k1
        vx1, vy1 = _darcy_velocity(h, px, py, K, n, cell_r, cell_c, nrow, ncol)
        # k2
        x2 = px + 0.5 * dx_sub * vx1
        y2 = py + 0.5 * dx_sub * vy1
        vx2, vy2 = _darcy_velocity(h, x2, y2, K, n, cell_r, cell_c, nrow, ncol)
        # k3
        x3 = px + 0.5 * dx_sub * vx2
        y3 = py + 0.5 * dx_sub * vy2
        vx3, vy3 = _darcy_velocity(h, x3, y3, K, n, cell_r, cell_c, nrow, ncol)
        # k4
        x4 = px + dx_sub * vx3
        y4 = py + dx_sub * vy3
        vx4, vy4 = _darcy_velocity(h, x4, y4, K, n, cell_r, cell_c, nrow, ncol)

        px = float(np.clip(px + (dx_sub / 6.0) * (vx1 + 2*vx2 + 2*vx3 + vx4), 0.0, extent_x))
        py = float(np.clip(py + (dx_sub / 6.0) * (vy1 + 2*vy2 + 2*vy3 + vy4), 0.0, extent_y))

    env.particleCoords = [px, py, pz]

    # Append to trajectories
    if not hasattr(env, 'trajectories') or env.trajectories is None:
        env.trajectories = {'x': [], 'y': [], 'z': []}
    env.trajectories['x'].append(np.array([x0, px]))
    env.trajectories['y'].append(np.array([y0, py]))
    env.trajectories['z'].append(np.array([pz, pz]))


# ---------------------------------------------------------------------------
# SurrogateBoost wrapper
# ---------------------------------------------------------------------------

class SurrogateBoost:
    """Hybrid surrogate-accelerated environment wrapper.

    Alternates between fast analytical Darcy steps and real MODFLOW
    head-solves to maintain physics fidelity while dramatically reducing
    per-step wall-clock time. Particle advection is always analytical
    (Darcy), avoiding MODPATH binary dependencies.

    Parameters
    ----------
    env : FloPyEnv
        The underlying FloPyArcade environment.
    fast_steps : int
        Number of consecutive analytical (fast) steps between real solves.
        Default 9 (i.e. 9 fast + 1 real = 10-step cycle).
    surrogate_model : str, optional
        Path to an ONNX model for learned head-field prediction.
    dt : float
        Time step in days for the analytical advection. Default 1.0.

    Example
    -------
    >>> from flopyarcade import FloPyEnv, SurrogateBoost
    >>> env = FloPyEnv(ENVTYPE='1s-d', nRow=50, nCol=50,
    ...                flagRender=False, flagSavePlot=False, initWithSolution=True)
    >>> boost = SurrogateBoost(env, fast_steps=9)
    >>> obs, rew, done, trunc, info = boost.reset(seed=42)
    >>> obs, rew, done, trunc, info = boost.step('up')
    """

    def __init__(self, env, fast_steps: int = 9,
                 real_every: Optional[int] = None,
                 surrogate_model: Optional[str] = None,
                 dt: float = 1.0):
        self.env = env
        self.fast_steps = fast_steps
        self.real_every = real_every or (fast_steps + 1)
        self.surrogate_model = surrogate_model
        self.dt = dt
        self._step_count = 0
        self._onnx_session = None
        self._timing = {'fast': 0.0, 'real': 0.0, 'n_fast': 0, 'n_real': 0}

        if surrogate_model is not None:
            self._load_onnx(surrogate_model)

    def _load_onnx(self, path: str) -> None:
        """Load an ONNX surrogate model (optional)."""
        try:
            import onnxruntime as ort
            self._onnx_session = ort.InferenceSession(path)
        except Exception as e:
            warnings.warn(
                f"surrogate_model='{path}' could not be loaded ({e}). "
                f"Falling back to steady-state carry."
            )

    def reset(self, **kwargs) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Reset the underlying environment and the boost step counter.

        Returns a standard 5-tuple: (obs, reward, done, truncated, info).
        """
        self._step_count = 0
        self._timing = {'fast': 0.0, 'real': 0.0, 'n_fast': 0, 'n_real': 0}
        result = self.env.reset(**kwargs)
        # FloPyEnv.reset() returns (obs_array, info_dict)
        if isinstance(result, tuple) and len(result) == 2:
            obs, info = result
            return obs, 0.0, False, False, info
        # Fallback: already a 5-tuple
        return result

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Perform one environment step, using surrogate or real physics.

        Returns the standard gym tuple: (obs, reward, done, truncated, info).
        """
        self._step_count += 1
        use_real = (self._step_count % self.real_every == 0)

        if use_real:
            return self._real_step(action)
        else:
            return self._fast_step(action)

    def _fast_step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Fast analytical step: carry head + Darcy particle."""
        t0 = time.perf_counter()
        env = self.env

        # 1. Apply action (move well, update model state)
        env._step_apply_action(action)

        # 2. Head: carry forward (steady-state) or predict via ONNX
        if self._onnx_session is not None:
            env.heads = self._predict_head_onnx()

        # 3. Analytical Darcy particle step
        analytical_darcy_step(env, dt=self.dt)

        # 4-6. Reward, state, bookkeeping
        self._finish_step(env, action)

        elapsed = time.perf_counter() - t0
        self._timing['fast'] += elapsed
        self._timing['n_fast'] += 1

        info = dict(env.info)
        info['boost_mode'] = 'fast'
        info['boost_step'] = self._step_count
        return env.observations, env.reward, env.done, env.truncated, info

    def _real_step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Real step: full MODFLOW solve + analytical Darcy particle (MODPATH bypassed).

        Patches runMODPATH/evaluateParticleTracking to use analytical Darcy,
        then calls env.step() for proper pipeline execution.
        """
        t0 = time.perf_counter()
        env = self.env

        # Bypass MODPATH: replace with analytical Darcy advection
        _orig_runmp = env.runMODPATH
        _orig_ept = env.evaluateParticleTracking

        env.runMODPATH = lambda: None  # no-op
        env.evaluateParticleTracking = lambda: analytical_darcy_step(env, dt=self.dt)

        try:
            obs, rew, done, trunc, info = env.step(action, teardownOnFinish=False)
        finally:
            env.runMODPATH = _orig_runmp
            env.evaluateParticleTracking = _orig_ept

        elapsed = time.perf_counter() - t0
        self._timing['real'] += elapsed
        self._timing['n_real'] += 1

        if isinstance(info, dict):
            info['boost_mode'] = 'real'
            info['boost_step'] = self._step_count
        else:
            info = {'boost_mode': 'real', 'boost_step': self._step_count}
        return obs, rew, done, trunc, info

    def _finish_step(self, env, action) -> None:
        """Common post-step: reward, observations, bookkeeping."""
        env.calculate_reward()
        env.update_state()
        env.get_normalized_observations()
        env.get_normalized_stresses()
        env.check_particle_state()

        env.rewardCurrent += env.reward
        env.observations = np.array(env.observationsVectorNormalized)
        env._feed_obs_hash(env.observations)
        env.timeStep += 1
        env.info = {
            'timestep': env.timeStep,
            'max_steps': env.maxSteps,
            'action': action,
        }
        env.update_envhash()

    def _predict_head_onnx(self) -> np.ndarray:
        """Predict next head field using the ONNX surrogate (if loaded)."""
        if self._onnx_session is None:
            return self.env.heads
        head = np.asarray(self.env.heads)
        if head.ndim == 3:
            head = head[0]
        h_min, h_max = head.min(), head.max()
        h_range = h_max - h_min + 1e-8
        h_norm = (head - h_min) / h_range
        input_name = self._onnx_session.get_inputs()[0].name
        h_pred = self._onnx_session.run(None, {input_name: h_norm.astype(np.float32)})[0]
        h_pred = h_pred.astype(np.float64)
        h_pred = h_pred * h_range + h_min
        return h_pred

    @property
    def timing(self) -> dict:
        """Return accumulated timing statistics."""
        total_fast = self._timing['fast']
        total_real = self._timing['real']
        n_f = self._timing['n_fast']
        n_r = self._timing['n_real']
        avg_fast = total_fast / n_f if n_f else 0.0
        avg_real = total_real / n_r if n_r else 0.0
        return {
            'n_fast': n_f,
            'n_real': n_r,
            'total_fast_s': total_fast,
            'total_real_s': total_real,
            'avg_fast_ms': avg_fast * 1000,
            'avg_real_ms': avg_real * 1000,
            'speedup': avg_real / avg_fast if avg_fast > 0 else float('inf'),
        }

    def __repr__(self) -> str:
        return (f"SurrogateBoost(fast_steps={self.fast_steps}, "
                f"real_every={self.real_every}, "
                f"env={getattr(self.env, 'ENVTYPE', '?')})")
