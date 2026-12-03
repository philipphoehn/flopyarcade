"""flopyarcade.surrogates — Pre-computed Green's-function head-field surrogates.

Install with: pip install flopyarcade[surrogates]

Provides:
  - GreensSurrogate: bilinear-interpolated linear superposition (multi-well envs)
  - GreensLookupTable: exact dict-lookup (single-well / boundary-shift envs)
  - SurrogateBoost: hybrid surrogate-accelerated env wrapper (fast + real steps)
  - rk4_darcy_step: pure-numpy RK4 particle advection
  - build_greens_table: offline build script (produces .npz files)

Usage
-----
    from flopyarcade.surrogates import GreensSurrogate, SurrogateBoost

    surr = GreensSurrogate.from_env('4s-c', nrow=100, ncol=100)
    head = surr.predict_from_env(env)  # fast, no MODFLOW call

    # Or use the full accelerated env wrapper:
    boost = SurrogateBoost(env, fast_steps=9)
    obs, rew, done, trunc, info = boost.reset(seed=42)
    obs, rew, done, trunc, info = boost.step('up')
"""

from .greens_predict import GreensSurrogate, rk4_darcy_step
from .greens_lookup import GreensLookupTable
from .greens_build import build_greens_table
from .surrogate_boost import SurrogateBoost, analytical_darcy_step

__all__ = [
    'GreensSurrogate',
    'GreensLookupTable',
    'SurrogateBoost',
    'rk4_darcy_step',
    'analytical_darcy_step',
    'build_greens_table',
]
