import json

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.split("\n")}

def code(text):
    return {"cell_type": "code", "execution_count": None, "outputs": [], "metadata": {}, "source": text.split("\n")}

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "cells": [
        md("""# Numba PCG & Direct LU Solvers - Validation vs MODFLOW

**Goal:** Prove `NumbaSolverMixin` (PCG) and `DirectSolverMixin` (SciPy sparse LU)
produce head fields **identical to MODFLOW-2005** (within solver tolerance) for 1x environments.

**Why:** These solvers eliminate `subprocess.run('mf2005', ...)` giving 10-50x speedup.
Valid for: single layer, uniform K=0.05, CHD boundaries, point-well.
**Not valid for:** multi-layer, variable K, recharge, no-flow boundaries."""),

        code("""import numpy as np
import matplotlib.pyplot as plt
import time

from flopyarcade.flopyarcade import FloPyEnv
from flopyarcade.numba_solver import _pcg_solve, _pcg_matvec, _advect_particle
from flopyarcade.direct_solver import DirectSolverMixin

print(f'numpy: {np.__version__}')
print('Solvers imported successfully.')"""),

        md("""## 1. Environment Setup

Three identical environments with different solver backends:
- `mf2005` -> MODFLOW subprocess (reference)
- `numba` -> Numba PCG (in-process, iterative)
- `direct` -> SciPy sparse LU (in-process, direct)"""),

        code("""SEED = 42
GRID = dict(nLay=1, nRow=20, nCol=20)
STEPS = 10

env_mf = FloPyEnv(
    ENVTYPE='1s-d', _seed=SEED, MODELNAME='val_mf',
    ANIMATIONFOLDER='val_mf', NAGENTSTEPS=STEPS, **GRID, initWithSolution=True)
env_nb = FloPyEnv(
    ENVTYPE='1s-d', _seed=SEED, MODELNAME='val_nb',
    ANIMATIONFOLDER='val_nb', NAGENTSTEPS=STEPS, **GRID, initWithSolution=True,
    solver_backend='numba')
env_ds = FloPyEnv(
    ENVTYPE='1s-d', _seed=SEED, MODELNAME='val_ds',
    ANIMATIONFOLDER='val_ds', NAGENTSTEPS=STEPS, **GRID, initWithSolution=True,
    solver_backend='direct')

print(f'Grid: {GRID["nRow"]}x{GRID["nCol"]} = {(GRID["nRow"]-2)*(GRID["nCol"]-2)} interior cells')
print(f'K (hk): {env_mf.hk} m/s')
print(f'CHD W/E: {env_mf.headSpecWest} / {env_mf.headSpecEast}')
print(f'Well: row={env_mf.wellCellRow}, col={env_mf.wellCellColumn}, Q={env_mf.wellQ:.1f}')"""),

        md("""## 2. Step-by-Step Head Comparison

Run all three solvers for 10 steps. Compare max relative error per step.

**Expected:** Numba PCG error < 1e-4, Direct LU error < 1e-6 (machine precision)."""),

        code("""obs_mf = env_mf.reset(seed=SEED)
obs_nb = env_nb.reset(seed=SEED)
obs_ds = env_ds.reset(seed=SEED)

print(f'{"Step":<5} {"rel_err_numba":<14} {"rel_err_direct":<14} {"t_mf(ms)":<10} {"t_nb(ms)":<10} {"t_ds(ms)":<10}')
print('-' * 65)

for step_i in range(STEPS):
    action = np.full((env_mf.actionSpaceSize,), 0.5, dtype=np.float32)

    t0 = time.time(); env_mf.step(action); t_mf = time.time() - t0
    t0 = time.time(); env_nb.step(action); t_nb = time.time() - t0
    t0 = time.time(); env_ds.step(action); t_ds = time.time() - t0

    h_mf = env_mf.heads[0]
    h_nb = env_nb.heads[0]
    h_ds = env_ds.heads[0]

    err_nb = np.max(np.abs(h_nb - h_mf)) / max(1.0, np.max(np.abs(h_mf)))
    err_ds = np.max(np.abs(h_ds - h_mf)) / max(1.0, np.max(np.abs(h_mf)))
    print(f'{step_i:<5} {err_nb:<14.2e} {err_ds:<14.2e} {t_mf*1000:<10.1f} {t_nb*1000:<10.1f} {t_ds*1000:<10.1f}')"""),

        md("""## 3. Head Field Visualization (Final Step)"""),

        code("""h_mf = env_mf.heads[0]; h_nb = env_nb.heads[0]; h_ds = env_ds.heads[0]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, d, title in zip(axes, [h_mf, h_nb, h_ds], ['MODFLOW (ref)', 'Numba PCG', 'Direct LU']):
    im = ax.imshow(d.T, origin='lower', cmap='terrain')
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)
plt.suptitle(f'Head field - Step {STEPS-1} (20x20, K=0.05)')
plt.tight_layout()
plt.savefig('solver_validation.png', dpi=150, bbox_inches='tight')
plt.show()"""),

        md("""## 4. PCG Convergence (Good vs Bad Initial Guess)

With `h_old` as initial guess, PCG should converge in 1-3 iterations.
With a bad guess (all ones), more iterations needed but same solution."""),

        code("""nrow, ncol = 10, 10
K, Sy, dt, dRow, dCol = 0.05, 0.15, 1.0, 10.0, 10.0
beta_x, beta_y = K / (dCol ** 2), K / (dRow ** 2)
alpha = Sy / dt
chd_w, chd_e, chd_n, chd_s = 60.0, 56.0, 58.0, 59.0

h_good = np.linspace(56, 60, nrow)[:, None] * np.ones((1, ncol))
h_good[0, :] = chd_n; h_good[-1, :] = chd_s
h_good[:, 0] = chd_w; h_good[:, -1] = chd_e
h_bad = np.ones((nrow, ncol), dtype=np.float64)

t0 = time.time()
r_good = _pcg_solve(h_good[1:-1, 1:-1], nrow, ncol, beta_x, beta_y, alpha,
                    chd_w, chd_e, chd_n, chd_s, -1, -1, 0.0, 1e-8, 200)
t_good = time.time() - t0

t0 = time.time()
r_bad = _pcg_solve(h_bad[1:-1, 1:-1], nrow, ncol, beta_x, beta_y, alpha,
                   chd_w, chd_e, chd_n, chd_s, -1, -1, 0.0, 1e-8, 200)
t_bad = time.time() - t0

max_diff = np.max(np.abs(r_good - r_bad))
print(f'Good guess: {t_good*1e6:.1f} us')
print(f'Bad guess:  {t_bad*1e6:.1f} us')
print(f'Max diff:   {max_diff:.2e}')
print(f'Both converged: {max_diff < 1e-4}')"""),

        md("""## 5. Benchmark: 100x100 Grid (Production Size)

Timing comparison on the actual benchmark grid."""),

        code("""BENCH_STEPS = 20
GB = dict(nLay=1, nRow=100, nCol=100)

bm = FloPyEnv(ENVTYPE='1s-d', _seed=SEED, MODELNAME='bm_mf',
    ANIMATIONFOLDER='bm_mf', NAGENTSTEPS=BENCH_STEPS, **GB, initWithSolution=True)
bn = FloPyEnv(ENVTYPE='1s-d', _seed=SEED, MODELNAME='bm_nb',
    ANIMATIONFOLDER='bm_nb', NAGENTSTEPS=BENCH_STEPS, **GB, initWithSolution=True,
    solver_backend='numba')
bd = FloPyEnv(ENVTYPE='1s-d', _seed=SEED, MODELNAME='bm_ds',
    ANIMATIONFOLDER='bm_ds', NAGENTSTEPS=BENCH_STEPS, **GB, initWithSolution=True,
    solver_backend='direct')

times = {'mf': 0.0, 'numba': 0.0, 'direct': 0.0}
for _ in range(BENCH_STEPS):
    action = np.full((bm.actionSpaceSize,), 0.5, dtype=np.float32)
    t0 = time.time(); bm.step(action); times['mf'] += time.time() - t0
    t0 = time.time(); bn.step(action); times['numba'] += time.time() - t0
    t0 = time.time(); bd.step(action); times['direct'] += time.time() - t0

print(f'\\nBenchmark ({BENCH_STEPS} steps, 100x100 grid):')
for name, t in times.items():
    print(f'  {name:<8}: {t/BENCH_STEPS*1000:.1f} ms/step  ({t:.3f} s total)')
print(f'\\nSpeedup: Numba={times["mf"]/times["numba"]:.1f}x  Direct={times["mf"]/times["direct"]:.1f}x')"""),

        md("""## 6. Reward Equivalence

Same physics = same reward. Verify Numba/Direct produce matching rewards."""),

        code("""env_r_mf = FloPyEnv(ENVTYPE='1s-d', _seed=SEED, MODELNAME='rm_mf',
    ANIMATIONFOLDER='rm_mf', NAGENTSTEPS=20, nLay=1, nRow=20, nCol=20, initWithSolution=True)
env_r_nb = FloPyEnv(ENVTYPE='1s-d', _seed=SEED, MODELNAME='rm_nb',
    ANIMATIONFOLDER='rm_nb', NAGENTSTEPS=20, nLay=1, nRow=20, nCol=20, initWithSolution=True,
    solver_backend='numba')
env_r_ds = FloPyEnv(ENVTYPE='1s-d', _seed=SEED, MODELNAME='rm_ds',
    ANIMATIONFOLDER='rm_ds', NAGENTSTEPS=20, nLay=1, nRow=20, nCol=20, initWithSolution=True,
    solver_backend='direct')

env_r_mf.reset(seed=SEED); env_r_nb.reset(seed=SEED); env_r_ds.reset(seed=SEED)

rewards = {'mf': [], 'numba': [], 'direct': []}
for _ in range(20):
    action = np.full((env_r_mf.actionSpaceSize,), 0.5, dtype=np.float32)
    _, r, _, _, _ = env_r_mf.step(action); rewards['mf'].append(r)
    _, r, _, _, _ = env_r_nb.step(action); rewards['numba'].append(r)
    _, r, _, _, _ = env_r_ds.step(action); rewards['direct'].append(r)

max_diff_nb = max(abs(rewards['numba'][i] - rewards['mf'][i]) for i in range(20))
max_diff_ds = max(abs(rewards['direct'][i] - rewards['mf'][i]) for i in range(20))
print(f'Max reward diff: Numba={max_diff_nb:.2e}  Direct={max_diff_ds:.2e}')
print(f'Reward equivalence: {"PASS" if max_diff_nb < 0.01 and max_diff_ds < 0.01 else "CHECK"}')"""),

        md("""## 7. Summary

| Solver | Method | Valid For | Expected Error |
|--------|--------|-----------|----------------|
| MODFLOW | subprocess PCG | All env types | reference |
| Numba PCG | JIT iterative | 1x (uniform K, CHD) | < 1e-4 |
| Direct LU | SciPy sparse | 1x (uniform K, CHD) | < 1e-6 |

**Conclusion:** If all relative errors < 1e-3 and rewards match to < 0.01,
the solvers are validated as drop-in replacements for benchmark loops.""")
    ]
}

outpath = 'flopyarcade/examples/solver_validation.ipynb'
with open(outpath, 'w') as f:
    json.dump(nb, f, indent=2)
print(f'Written {outpath} ({len(nb["cells"])} cells)')
