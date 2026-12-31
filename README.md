# FloPyArcade

> **Simulated groundwater-flow environments for reinforcement learning.**
> Train and benchmark RL agents on MODFLOW-powered physics — no GPU, no cluster, 16 cores ≈ 1–2 days to beat human operators.

![banner](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/banner.png)

[![PyPI](https://img.shields.io/pypi/v/flopyarcade.svg)](https://pypi.org/project/flopyarcade/)
[![Tests](https://github.com/philipphoehn/flopyarcade/actions/workflows/test.yml/badge.svg)](https://github.com/philipphoehn/flopyarcade/actions)
[![Coverage](https://codecov.io/gh/philipphoehn/flopyarcade/graph/badge.svg)](https://codecov.io/gh/philipphoehn/flopyarcade)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-GPLv3-green.svg)](https://github.com/philipphoehn/flopyarcade/blob/HEAD/LICENSE)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/philipphoehn/flopyarcade/HEAD)

---

## Table of Contents

- [About](#about)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Benchmarked Environments](#benchmarked-environments)
- [Benchmarks](#benchmarks)
- [Surrogates](#surrogates)
- [3D Visualization](#3d-visualization)
- [Standalone Executables](#standalone-executables)
- [Testing](#testing)
- [Contributing](#contributing)
- [What's Next](#whats-next)
- [Citing](#citing)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Author](#author)

---

## About

**FloPyArcade** provides MODFLOW-powered groundwater simulation environments in the [Gymnasium](https://gymnasium.farama.org/) style. It builds on [FloPy](https://github.com/modflowpy/flopy/) to enable pre- and postprocessing of MODFLOW and its related software.

The idea: provide benchmarking environments and examples to the groundwater community for experimenting with reinforcement learning algorithms in search of optimal control strategies.

> 💡 **Why it matters:** What is encapsulated in a game here can be envisioned as real-world operation of an arbitrary groundwater system. You can similarly optimize and test policy models for real-time site operation.

See the [preprint](https://github.com/philipphoehn/flopyarcade/blob/HEAD/preprint_FloPyArcade.pdf) for the full technical description.

---

## Features

- **20+ environment types** — discrete and continuous action spaces, multiple well configurations, cost-constrained and multi-objective variants
- **Ray/RLlib integration** — ready-made trainers for APExDQN, PPO, APPO, and IMPALA
- **Classic DQN** — Double Q-learning policy training
- **Neuroevolution** — genetic algorithm with optional novelty search
- **3D visualization** — `pyrender`-based cinematic rendering with camera orbit, glow particles, flow arrows
- **Manual arcade play** — arrow-key control in the simplest environments
- **Standalone executables** — self-contained Linux/Windows/macOS binaries, no Python required
- **Docker support** — containerized deployment with bundled MODFLOW binaries
- **BMI / MODFLOW 6 compliance** — memory-based data exchange (replacing disk I/O)
- **In-memory filesystem** (`InMemoryFS`) — optional RAM-disk that redirects Python-side MODFLOW I/O to a dict, eliminating disk syscalls in benchmark loops (see [Performance note](#performance-note))
- **Benchmark suite** — human vs. random vs. trained-network score comparisons
- **Green's-function surrogates** — exact head-field prediction in <4 ms via pre-computed linear superposition tables (11–127× speedup over MODFLOW+MODPATH), available as `flopyarcade[surrogates]`

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.9 – 3.12 |
| Simulation | MODFLOW 2005, MODFLOW 6, MODPATH 6 |
| Python sim interface | [FloPy](https://github.com/modflowpy/flopy/) ≥ 3.9.2 |
| RL framework | [Gymnasium](https://gymnasium.farama.org/) ≥ 0.29.1 |
| RL training | [Ray / RLlib](https://docs.ray.io/en/stable/ray-rl/index.html) ≥ 2.43.0 |
| Deep learning | [TensorFlow](https://www.tensorflow.org/) ≥ 2.16.0 |
| Rendering | [Pygame](https://www.pygame.org/) 2.1.2, [pyrender](https://github.com/mmatl/pyrender), [Matplotlib](https://matplotlib.org/) |
| Scientific | [NumPy](https://numpy.org/) ≥ 2.1.3, [pandas](https://pandas.pydata.org/) ≥ 2.2.0, [scikit-image](https://scikit-image.org/) ≥ 0.23.0 |
| Packaging | `pyproject.toml` (setuptools), cx_Freeze / PyInstaller for standalone |

---

## Architecture

```mermaid
flowchart LR
    A["User / RL Agent"] -->|action| B["FloPyEnv<br/>(Gymnasium API)"]
    B -->|write input files| C["FloPy"]
    C -->|subprocess| D["MODFLOW binary"]
    D -->|head / flux output| C
    C -->|observations + reward| B
    B -->|obs, reward, done| A
```

**Core loop:**
1. Agent selects an action (well rate, well position, or discrete choice).
2. `FloPyEnv` writes the control values into a MODFLOW input file via FloPy.
3. The MODFLOW binary runs (subprocess, ~1–5 s per step).
4. `FloPyEnv` reads heads/fluxes, computes the reward (particle transport score, well capture penalty, head-boundary violation penalty).
5. Returns `(observation, reward, terminated, truncated, info)` to the agent.

---

## Performance Note

Each environment step involves three I/O layers:

| Layer | What happens | `InMemoryFS` effect | BMI/xmipy effect |
|-------|-------------|---------------------|-----------------|
| Python-side file I/O | FloPy writes input files, reads head/flux files | ✅ Redirected to in-memory dict | ✅ Eliminated (no files) |
| Process spawn | `subprocess.run("mf6.exe", …)` per step | ❌ Still spawns | ✅ In-process call |
| Binary file I/O | `mf6.exe` reads/writes its own files via OS syscalls | ❌ Still hits OS (page cache mitigates) | ✅ Eliminated (shared memory) |

On modern Linux/macOS the OS **page cache** keeps recently written files in RAM, so the binary's file I/O is already near-memory-speed in practice. The practical per-step savings from `InMemoryFS` are therefore **~10–20 ms** (Python-side formatting, file-object creation, `fseek`/`read` syscalls).

For the full elimination of all three layers (including process spawn), use **BMI via `xmipy`** (in-process MODFLOW 6). `InMemoryFS` is a lightweight fallback for environments where BMI is unavailable (e.g., MODFLOW 2005, Windows standalone builds).

---

## Project Structure

```
flopyarcade/                        # CORE — Gymnasium environments
├── _core.py                        # Shared import bundle (deduplicated)
├── flopyarcade.py                  # FloPyEnv (Gymnasium API)
├── env_base.py                     # Environment base class & abstractions
├── env_config.py                   # Env-type parsing, grid setup, well placement
├── agent.py                        # Experimental solvers (DQN, neuroevolution)
├── arcade.py                       # Game loop & scoring
├── play.py                         # Manual / AI-controlled play entry point
├── play3d.py                       # 3D play entry point
├── play_split.py                   # Split-screen 2-player play
├── play_againstai.py               # Human vs AI play
├── render.py                       # 2D matplotlib rendering
├── render3d.py                     # 3D pyrender rendering (cinematic theme)
├── reward.py                       # Reward computation
├── reward_decomp.py                # Reward decomposition utilities
├── observations.py                 # Observation vector assembly
├── actions.py                      # Action space dispatch
├── constrained_mdp.py              # Constrained MDP / safe-RL layer
├── modflow_runner.py               # MODFLOW 2005 / MP6 subprocess management
├── modpath_runner.py               # MODPATH 6 particle tracking
├── mf6_mp7_runner.py               # MODFLOW 6 + MF7 runner
├── mf6_prt_runner.py               # MODFLOW 6 + PRT runner
├── direct_solver.py                # Direct NPSolver backend
├── numba_solver.py                 # Numba-accelerated solver
├── gnn_mesh.py                     # Graph neural network on MODFLOW mesh
├── multi_particle.py               # Multi-particle / particle swarm
├── reactive_transport.py           # Reactive transport coupling
├── heterogeneous_aquifer.py        # Heterogeneous aquifer generation
├── island_model.py                 # Neuroevolution island model
├── maml_reward.py                  # Meta-learning (MAML) reward adaptation
├── mc_dropout.py                   # MC-dropout uncertainty quantification
├── novelty_fix.py                  # Novelty search length-invariance fix
├── overlap_prevention.py           # Protection-zone overlap prevention
├── surrogates/                     # Green's-function surrogate tables
│   ├── data/                       #   Pre-computed .npz lookup tables
│   ├── greens_build.py             #   Table builder
│   ├── greens_lookup.py            #   Table lookup engine
│   ├── greens_predict.py           #   Prediction wrapper
│   └── surrogate_boost.py          #   Surrogate boost utilities
├── simulators/                     # Bundled MODFLOW / MP6 binaries (per-OS)
├── examples/                       # Training scripts & benchmark assets
│   ├── train_rllib_apexdqn.py      # Ray RLlib APExDQN trainer
│   ├── train_rllib_ppo.py          # Ray RLlib PPO trainer
│   ├── train_rllib_appo.py         # Ray RLlib APPO trainer
│   ├── train_rllib_impala.py       # Ray RLlib IMPALA trainer
│   ├── train_rllib_es.py           # RLlib PPO trainer (ES removed upstream)
│   ├── train_dqn.py                # Classic Double DQN trainer
│   ├── train_neuroevolution.py     # Genetic / novelty-search trainer
│   ├── train_cmaes.py              # CMA-ES trainer
│   ├── train_evotorch.py           # EvoTorch trainer
│   └── images/                     # GIFs, notebooks, benchmark images
└── tests/                          # pytest suite (fast + slow tiers)
```

---

## Getting Started

### Install

```bash
# Python >= 3.10 (numpy 2.x requirement)
# Environments only (lightweight, ~200 MB):
python -m pip install flopyarcade

# + experimental solvers (Double DQN, neuroevolution):
python -m pip install flopyarcade[solvers]

# + Ray/RLlib benchmarks:
python -m pip install flopyarcade[ray]

# Everything:
python -m pip install flopyarcade[all]

# Linux: also need a Fortran compiler (for MODFLOW binaries)
sudo apt install gfortran
```

### Quick Start

```python
from flopyarcade import FloPyEnv
from numpy.random import choice

env = FloPyEnv(ENVTYPE='3s-d')
reward_total = 0.0

while not env.done:
    action = choice(env.actionSpace)
    obs, reward, *rest = env.step(action)
    reward_total += reward
    env.render()

print(f"Episode reward: {reward_total:.1f}")
env.close()
```

### Play Manually (Arcade Mode)

```bash
python -m flopyarcade.play --manualcontrol True --envtype 3r-d
```

Arrow keys to control. Alt+F4 to quit.

### Train an Agent (Ray/RLlib) — requires `pip install flopyarcade[ray]`

```bash
# APExDQN on 16 cores (~1-2 days to beat human operators)
python flopyarcade/examples/train_rllib_apexdqn.py --envtype 3s-d --cpus 16

# Or PPO, APPO, IMPALA
python flopyarcade/examples/train_rllib_ppo.py --envtype 3s-d --cpus 16
```

### Train with Classic DQN — requires `pip install flopyarcade[solvers]`

```bash
python flopyarcade/examples/train_dqn.py --envtype 3s-d --ngames 20000
```

### Simulate with a Trained Policy

```bash
python flopyarcade/examples/train_rllib_apexdqn.py --playbenchmark True --envtype 3s-d
```

### Render in 3D

```bash
python -m flopyarcade.play3d --envtype 3s-d
```

Dark cinematic theme, camera orbit, glow particles, flow arrows, game HUD.

---

## Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ENVTYPE` | `str` | `'3s-d'` | Environment variant (see table below) |
| `flagRender` | `bool` | `True` | Render 2D matplotlib frames |
| `_seed` | `int` | `None` | Random seed for reproducibility |
| `NAGENTSPARALLEL` | `int` | `1` | Parallel processes for neuroevolution |
| `num_cpus` (Ray) | `int` | auto | CPU cores for distributed training |
| `train_batch_size` (Ray) | `int` | `2000` | RLlib batch size |
| `minibatch_size` (PPO) | `int` | `2000` | Must be ≤ `train_batch_size` |
| `rollout_fragment_length` (PPO) | `int` | `1000` | GAE rollout length |

Environment variables: `PYTHONWARNINGS=ignore::ResourceWarning` recommended for MODFLOW subprocess cleanup.

---

## Benchmarked Environments

| ENVTYPE | Action | Wells | Objective | Human-playable | Benchmark |
|---------|--------|-------|-----------|:---:|:---:|
| `1s-d` | Discrete | 1 fixed | Particle transport | ✅ | ✅ |
| `1r-d` | Discrete | 1 random | Particle transport | ✅ | – |
| `2s-d` | Discrete | 2 fixed | Particle transport | ✅ | ✅ |
| `2r-d` | Discrete | 2 random | Particle transport | ✅ | – |
| `3s-d` | Discrete | 3 fixed | Particle transport | ✅ | ✅ |
| `3r-d` | Discrete | 3 random | Particle transport | ✅ | – |
| `1s-c` / `1r-c` | Continuous | 1 | Multi-well control | – | – |
| `2s-c` / `2r-c` | Continuous | 2 | Multi-well control | – | – |
| `3s-c` / `3r-c` | Continuous | 3 | Multi-well control | – | – |
| `4s-c` / `4r-c` | Continuous | 4 | Multi-well control | – | – |
| `5s-c` / `5s-c-cost` / `5r-c` | Continuous | 5 | Cost-constrained | – | – |
| `6s-c` / `6r-c` | Continuous | 6 | Multi-objective | – | – |
| `0s-c` | Continuous | 0 | Experimental (no pumping wells) | – | – |

**The objective in all transport environments:** Safely transport a virtual particle from the western to the eastern boundary following advection. Protect wells from capture. Keep the particle out of head-boundary cells (north/south). Highest score = shortest route or closest to it.

<details>
<summary>Environment GIFs (16 variants)</summary>

| 1s-d | 2s-d | 3s-d |
|------|------|------|
| ![1s-d](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/1s-d.gif) | ![2s-d](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/2s-d.gif) | ![3s-d](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/3s-d.gif) |

| 1r-d | 2r-d | 3r-d |
|------|------|------|
| ![1r-d](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/1r-d.gif) | ![2r-d](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/2r-d.gif) | ![3r-d](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/3r-d.gif) |

| 1s-c | 2s-c | 3s-c |
|------|------|------|
| ![1s-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/1s-c.gif) | ![2s-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/2s-c.gif) | ![3s-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/3s-c.gif) |

| 1r-c | 2r-c | 3r-c |
|------|------|------|
| ![1r-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/1r-c.gif) | ![2r-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/2r-c.gif) | ![3r-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/3r-c.gif) |

| 4s-c | 4r-c | 5s-c |
|------|------|------|
| ![4s-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/4s-c.gif) | ![4r-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/4r-c.gif) | ![5s-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/5s-c.gif) |

| 5s-c-cost | 5r-c | 6s-c |
|------|------|------|
| ![5s-c-cost](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/5s-c-cost.gif) | ![5r-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/5r-c.gif) | ![6s-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/6s-c.gif) |

| 6r-c | 0s-c |
|------|------|
| ![6r-c](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/environments/6r-c.gif) | (experimental) |

</details>

---

## Benchmarks

Score comparison across four operator types on 1s-d, 2s-d, 3s-d:

1. Random actions
2. Inexperienced human
3. Experienced human
4. Trained deep neural network (policy model)

> The optimized policy model significantly outperforms human control.

![Benchmarks](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/benchmarkcontrolexample.gif)

| Metric | Image |
|--------|-------|
| Average score evolution | ![Evolutions](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/benchmarks_averageEvolutions.png) |
| Operator scores | ![Scores](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/benchmarks_operatorScores.png) |

**Reproduce:**

```bash
python -m flopyarcade.train_rllib_apexdqn --envtype 3s-d --cpus 16
```

**Monitor progress:**

```bash
tensorboard --logdir /path/to/ray/logs
```

**YouTube walkthroughs:**

| 3s-d | 2s-d | 1s-d |
|------|------|------|
| [▶ Watch](https://www.youtube.com/watch?v=LpQ8vY6zn78) | [▶ Watch](https://www.youtube.com/watch?v=VOg-d8rdQH0) | [▶ Watch](https://www.youtube.com/watch?v=eJ0YwvzvvXc) |

---

## Surrogates

> **Skip the solver.** Predict head fields and particle trajectories in <4 ms using pre-computed Green's-function tables — no MODFLOW binary required at inference time.

The `flopyarcade[surrogates]` extra provides an **exact linear-superposition surrogate** for all 20 FloPyArcade environment types (1s-d through 6r-c). For steady-state, homogeneous aquifers the governing PDE is linear, so the head field is:

<latex>h(\mathbf{p}) = h_{\text{base}}(\mathbf{p}) + \sum_{k=1}^{N} Q_k \, G(\mathbf{p} \mid \mathbf{p}_k)</latex>

The Green's table <latex>G</latex> is pre-computed offline (2500 MODFLOW solves, ~80 s per env) and stored as a compressed `.npz`. At runtime, prediction is a simple bilinear interpolation + linear combination: **<4 ms, zero training, no ML framework**.

### Install

```bash
pip install flopyarcade[surrogates]
```

### Quick start

```python
from flopyarcade import FloPyEnv
from flopyarcade.surrogates import GreensSurrogate, SurrogateBoost

# Standard env (MODFLOW + MODPATH, ~44 ms/step)
env = FloPyEnv(ENVTYPE='4s-c', nRow=100, nCol=100)

# Surrogate env (Green's table + RK4 Darcy, ~3 ms/step, 11–15× faster)
surr = GreensSurrogate.from_env('4s-c', nrow=100, ncol=100)
head = surr.predict_from_env(env)  # (100, 100) head field, <3 ms

# Hybrid boost: 9 fast surrogate steps + 1 real MODFLOW step
boost = SurrogateBoost(env, fast_steps=9)
obs, rew, done, trunc, info = boost.reset(seed=42)
obs, rew, done, trunc, info = boost.step('up')
```

### Build custom tables

```bash
# Single environment
python -m flopyarcade.surrogates.greens_build --envtype 6r-c --ngrid 50

# All 20 environments (~11 min, 113 MB output)
python -m flopyarcade.surrogates.greens_build --all --ngrid 50
```

### Accuracy & speed

| Env type | Surrogate head RMSE | Speedup | Table size |
|----------|---------------------|---------|------------|
| 1s-d – 3r-c (no helper wells) | 0.0 m (exact) | 127× | 32 KB |
| 4s-c / 4r-c / 5s-c / 5r-c | 0.01–0.12 m | 11–15× | 14 MB |
| 6s-c / 6r-c | 0.12 m | 11–15× | 14 MB |

**Total package data:** 113 MB (all 20 envs, float32 compressed)

### Module layout

| Module | Purpose |
|--------|---------|
| `flopyarcade.surrogates.greens_predict` | `GreensSurrogate` (load + predict) and `rk4_darcy_step` (particle advection) |
| `flopyarcade.surrogates.greens_lookup` | `GreensLookupTable` for discrete-state envs (exact dict lookup) |
| `flopyarcade.surrogates.greens_build` | CLI to build `.npz` tables from MODFLOW |
| `flopyarcade.surrogates.surrogate_boost` | `SurrogateBoost` (hybrid fast/real step wrapper) |
| `flopyarcade.surrogates/data/` | Pre-built `.npz` tables (20 files, 113 MB) |

---

## 3D Visualization

`render3d.py` and `play3d.py` provide a cinematic 3D rendering pipeline via `pyrender`:

- Dark theme with dramatic lighting
- Glow particles along flow paths
- Comet-style trajectory trail
- 3D well visualization
- Camera orbit (mouse drag)
- Game HUD overlay (score, step, reward)
- Flow arrows on the surface

```bash
python -m flopyarcade.play3d --envtype 3s-d
```

![3D environment](https://raw.githubusercontent.com/philipphoehn/flopyarcade/HEAD/flopyarcade/examples/envtypes_3d.gif)

---

## Standalone Executables

Skip the Python install entirely — download a self-contained binary:

### Linux x86-64

```bash
# From GitHub Releases
wget https://github.com/philipphoehn/flopyarcade/releases/download/latest/FloPyArcadePlay
chmod +x FloPyArcadePlay
./FloPyArcadePlay
```

Runs headless or with display (auto-detects). No Python, pip, or system dependencies required.

### Windows

Download pre-built EXEs from [GitHub Releases](https://github.com/philipphoehn/flopyarcade/releases):

- `FloPyArcadePlay.exe` (ENV 1s-d / 2s-d / 3s-d variants)

### macOS

Built via PyInstaller from [`mac-build/`](https://github.com/philipphoehn/flopyarcade/blob/HEAD/mac-build); see [`.github/workflows/build-mac-prototype.yml`](https://github.com/philipphoehn/flopyarcade/blob/HEAD/.github/workflows/build-mac-prototype.yml) for the build workflow.

---

## Testing

```bash
# Fast suite (CI, ~30 s)
pytest flopyarcade/tests/ -m "not slow" -v --timeout=1800

# Full suite including Ray integration (~2 min)
pytest flopyarcade/tests/ -v --timeout=3000

# Single file
pytest flopyarcade/tests/test_rllib_cpu.py -v
```

| Tier | Markers | Time | Coverage |
|------|---------|------|----------|
| Fast | default | ~30 s | Unit, mock RLlib, render3d, regression |
| Slow | `@pytest.mark.slow` | ~2 min | Real Ray/RLlib 1-iteration training (DQN, PPO, APPO, IMPALA) |

---

## Contributing

Pull requests and constructive discussions are welcome.

**Flow:**
1. Fork → create a branch from `master`
2. Make your changes
3. Run the test suite: `pytest flopyarcade/tests/ -m "not slow"`
4. Open a Pull Request
5. For major changes, open an issue first to discuss

**Guidelines:**
- PEP-8 compliant (recommended, not strictly enforced)
- All new features require tests
- No breaking changes to the Gymnasium API surface without discussion
- Keep the `ENVTYPE` string contract stable (downstream scripts depend on it)

---

## What's Next

See [ROADMAP.md](https://github.com/philipphoehn/flopyarcade/blob/HEAD/ROADMAP.md) for the full prioritized backlog. Highlights:

- [ ] MODFLOW 6 BMI: in-memory data exchange (eliminate disk I/O)
- [ ] Distributed training on GPU clusters via Ray
- [ ] Continuous-action benchmarks (PPO / SAC)
- [ ] Multi-aquifer / 3D environment types
- [ ] Web-based playground (Browser WASM)
- [ ] Agent benchmark leaderboard API

---

## Citing

```bibtex
@misc{FloPyArcade,
  author       = {Hoehn, Philipp},
  title        = {FloPyArcade: Simulated groundwater environments for reinforcement learning},
  year         = {2020},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/philipphoehn/flopyarcade}},
}
```

Preprint: [preprint_FloPyArcade.pdf](https://github.com/philipphoehn/flopyarcade/blob/HEAD/preprint_FloPyArcade.pdf)

---

## License

[GNU GPLv3](https://github.com/philipphoehn/flopyarcade/blob/HEAD/LICENSE)

---

## Acknowledgements

- [FloPy](https://github.com/modflowpy/flopy/) — MODFLOW Python interface
- [MODFLOW](https://www.usgs.gov/mission-areas/water-resources/science/modflow-and-related-programs) — USGS groundwater flow models
- [Ray / RLlib](https://docs.ray.io/) — distributed RL framework
- [Gymnasium](https://gymnasium.farama.org/) — RL environment standard
- [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/) — deep learning
- [NumPy](https://numpy.org/) — scientific computing
- [Pygame](https://www.pygame.org/) — 2D rendering
- [pyrender](https://github.com/mmatl/pyrender) — 3D rendering
- [pythonprogramming.net](https://pythonprogramming.net/) & [sentdex](https://www.youtube.com/user/sentdex) — RL tutorials

---

## Author

**Philipp Hoehn**

- 📧 [philipp.hoehn@yahoo.com](mailto:philipp.hoehn@yahoo.com)
- 🎓 [philipp.hoehn@univie.ac.at](mailto:philipp.hoehn@univie.ac.at)
- 🔗 [GitHub](https://github.com/philipphoehn)

---

*FloPyArcade prioritises functional correctness and benchmark reproducibility. The core loop is intentionally minimal to stay transparent and easy to extend. Developed in spare time — contributions are what make it better.*
