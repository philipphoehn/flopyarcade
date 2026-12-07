# FloPyArcade — Roadmap

> Canonical prioritised backlog and development plan.
> Last updated: 2026-12-07 (full roadmap audit: 67/75 items confirmed implemented; stale branches cleaned; CI verified)
> Supersedes `ideas.dev` (dev branch) and previous ROADMAP revision.

---

## Architecture (current)

The monolithic `flopyarcade.py` has been **split into focused modules**:

| Module | Responsibility |
|--------|----------------|
| 2026-11-15 | Removed `1-runRandomAgent.ipynb` from master; added review task C22; created branch `feat/review-runrandomagent-notebook` for review. |
| `env_base.py` | Environment setup, MODFLOW/MODPATH coupling, step loop |
| `actions.py` | `ActionsMixin` — action initialisation, mutation, application |
| `agent.py` | Agent logic, novelty search, DQN, neuroevolution, RLlib |
| `reward.py` | `RewardMixin` — reward computation, fail/boundary checks |
| `observations.py` | `ObservationsMixin` — head sampling, normalisation, field access |
| `modflow_runner.py` | MODFLOW 6 simulation wrapper |
| `modpath_runner.py` | MODPATH particle tracking wrapper |
| `arcade.py` | Core game loop orchestration |
| `render.py` | 2D matplotlib renderer |
| `render3d.py` | 3D cyberpunk renderer (mplot3d) |
| `play.py` / `play3d.py` | Interactive play + demo/animation |
| `train_dqn.py` | DQN training entry point |
| `train_neuroevolution.py` | Neuroevolution training entry point |
| `train_rllib_*.py` | RLlib (APEX-DQN, APEX, IMPALA, PPO) entry points |

---

## ✅ Already Implemented (verified in codebase)

| Original # | Feature | Status |
|------------|---------|--------|
| 1 (partial) | ConvNet architecture (3× Conv2D: 32→64→64) | ✅ `agent.py` NNTYPE='convolution' |
| 3 (partial) | Cost/money reward objective | ✅ `reward.py` `5s-c-cost` envtype |
| 3 (partial) | Don't zero reward on loss (cost mode) | ✅ `update_reward_on_fail` keeps running sum |
| 7 (partial) | DQN training pipeline | ✅ `train_dqn.py` + `agent.runDQN()` |
| 17 (partial) | FPS display | ✅ `play3d.py` calculates + prints FPS |
| 19 | Functionalize `run()` into modules | ✅ Full module split |
| 22 (partial) | Resume function (neuroevolution) | ✅ `train_neuroevolution.py --resume` |
| 36 (partial) | Save models with ID | ✅ Novelty archive in `agent.py` |
| — | RLlib trainers (APEX-DQN, APEX, IMPALA, PPO) | ✅ 4 `train_rllib_*.py` files |
| — | Mac standalone build + CI | ✅ `build-standalone.yml`, `build-mac-prototype.yml` |
| — | 3D cyberpunk renderer | ✅ `render3d.py` + `play3d.py` |
| — | Code coverage (78%) + CodeCov | ✅ `coverage.xml`, `test_coverage_gaps.py` |
| — | MODFLOW convergence backoff | ✅ `refactor-module-split` branch |

---

## 🔴 P1 — Remaining Core Work (High Impact)

| # | Task | Impact | Status |
|---|------|--------|--------|
| A1 | **Double-DQN**: target network for Q-predictions in `agent.py` | Very High | ✅ Merged (PR #40) |
| A2 | **Novelty metric fix**: length-invariant score, stop below threshold, separate novelty-children vs elites | Very High | ✅ `novelty_fix.py` |
| A3 | **ConvNet → full field**: feed head + velocity + pressure 2D arrays (not just sampled points) into Conv2D layers | High | ✅ `conv_field_input.py` |
| A4 | **Multi-particle demo environment** (single ENVTYPE for demonstration, NOT a separate reward/env system) | Medium | ❌ Idea — add one multi-particle ENVTYPE as demo |
| A5 | **Capture zones** (`CaptureZoneManager` — generalise helper wells into a proper abstraction) | High | ✅ `capture_zone.py` — branch `feat/a5-capture-zone` (47 tests) |
| A5b | **Per-region hydraulic conductivity K** (distinct K tensor per capture/recharge zone, physically layered) | Medium | ❌ Idea — `feat/a5-per-region-k` branch exists (28 tests) |
| A6 | **Avoid keep-winning**: cap max distance, random boundary noise | High | ❌️ Discarded (2026-11-20): changes reward structure, breaks benchmark reproducibility |
| A6.1 | **Reward-preservation rule**: No idea may modify the reward structure of the 1–6 environment types (1s-d through 6r-c). The reward formula, penalty terms, and scoring logic are frozen to preserve reproducibility of all pre-existing policy model benchmarks. New reward modifications require explicit opt-in via a new envtype suffix. | Constraint | ✅ Active rule (2026-12-07) |
| A7 | **Hyperparameter optimisation** (Bayesian / Optuna / grid) | Med-High | ✅ `optuna_hp_search.py` (PR #79) |
| A8 | **Reward scaling 0→1** across all env types (unify with cost mode) | Med-High | ✅ `reward.py` unified |
| A9 | **Combine multiple initial runs** → high-variability seed set | Med-High | ✅ `seed_diversity.py` |
| A10 | **Prevent protection-zone overlap** for multi-well envs | Med-High | ✅ `overlap_prevention.py` (PR #89) |
| A11 | **Neuroevolution via external libraries**: CMA-ES, Ray RLlib ES, EvoTorch examples | Very High | ✅ `examples/train_cmaes.py`, `train_rllib_es.py`, `train_evotorch.py` (PR #81) |

---

## 🟡 P2 — Performance, UX & Visualisation

| # | Task | Impact | Status |
|---|------|--------|--------|
| B1 | **Smooth trajectory** (interpolate in-between MODPATH steps) | High UX | ✅ PR [#62](https://github.com/philipphoehn/flopyarcade/pull/62) merged (2026-11-15) |
| B2 | **Split-screen GUI**: 2-player (human vs human / replay / policy) | High UX | ✅ Merged (2026-11-15) + `feat/b2-policy-replay` branch |
| B3 | **Actions bar at top**, colormap scaled by reward | Med UX | ❌ Not implemented |
| B4 | **Store & plot all well trajectories** (ensemble) | Med UX | ❌ Only last game stored |
| B5 | **Generational trajectory ensemble plot** | Med UX | ❌ Not implemented |
| B6 | **Matplotlib blitting** for 60+ FPS in `play.py` | Med Perf | ✅ PR [#42](https://github.com/philipphoehn/flopyarcade/pull/42) merged (2026-11-03) |
| B7 | **FPS counter in 2D HUD** (`play.py`) | Med Perf | ✅ In master (since PR #42, 2026-11-03) |
| B8 | **HDF5 novelty archive** (lazy load, append-only) | Med Perf | 🔄 PR [#44](https://github.com/philipphoehn/flopyarcade/pull/44) open |
| B9 | **Auto-profile runtimes** (cProfile / line_profiler integration) | Med Perf | ✅ `tools/profile.py` |
| B10 | **RAM-disk / in-memory filesystem** for MODFLOW work files | Med Perf | ✅ `direct_solver.py` + `numba_solver.py` |
| B11 | **Resume function for DQN** (checkpoint save/load) | Med UX | 🔄 PR [#41](https://github.com/philipphoehn/flopyarcade/pull/41) open |
| B12 | **Website: auto-update benchmark figures** | Med UX | ❌ Manual |
| B13 | **Website: animated GIF logo** | Low UX | ✅ PR #53 merged (2026-11-14) |
| B14 | **Scale linewidth around well** with pumping rate | Low UX | ✅ Implemented (render.py:641) + 11 tests (feat/b14-well-linewidth) |
| B15 | **Edit white line** (highest reward) + transparent initial | Low UX | ✅ PR #48 merged (2026-11-14) |
| B16 | **Generate GIFs of progress** during evolution | Low UX | ✅ `progress_gif.py` (PR #71) |
| B17 | **Benchmark suite orchestrator**: runs random / human / trained-agent on each env type | High (validation) | ✅ `benchmark_suite.py` (PR #86) |

---

## 🟢 P3 — Research, Debugging & Polish

| # | Task | Impact | Status |
|---|------|--------|--------|
| C1 | **Surrogate model**: test sim-boost factor, recall test | Med | ❌ Research |
| C2 | **Novelty length-invariance fix**: normalize per-pair score by episode count | High | 🔄 PR [#45](https://github.com/philipphoehn/flopyarcade/pull/45) open |
| C3 | **Why is best-reward agent inconsistent?** | High | ❌ Open bug |
| C4 | **Duplicate agents after restart?** | Med | ❌ Open bug |
| C5 | **Check convergence / success flag** in MODFLOW | Med | ⚠️ Backoff added, flag check TBD |
| C6 | **Reward reset on fail**: reset rewardCurrent to prevent accumulation leak | Med | 🔄 PR [#46](https://github.com/philipphoehn/flopyarcade/pull/46) open |
| C7 | **Is initialisation triggering limited action set?** | Med | ❌ Investigate |
| C8 | **Debug: flexibility when changing mesh resolution** | Med | ❌ Not tested |
| C9 | **Pruning + ensemble validation** with archived models | Med | ❌ Not implemented |
| C10 | **GA: include network architecture in search** | Low | ❌ Not implemented |
| C11 | **Test averaging behaviour** with same model (determinism check) | Low | ✅ `averaging_test.py` (PR #128) |
| C12 | **DOCS**: complete docstrings + Sphinx auto-doc | Low | ⚠️ Partial (modules have docstrings) |
| C13 | **DOCS**: GIF/video for CLI installation | Low | ❌ Not done |
| C14 | **Prognostic auxiliary particle** (longer MODPATH) | Low | ❌ Research |
| C15 | **Remove prints** from FloPy / TF logging | Low | ⚠️ Partial |
| C16 | **BinderHub / Littlest JupyterHub** | Low | ❌ Not set up |
| C17 | **Upload function for autograder** | Low | ❌ Not implemented |
| C18 | **Jupyter notebook with pre-prepared solutions** | Low | ❌ Not done |
| C19 | **Save test game dataset** for evaluation | Low | ✅ `test_dataset.py` (PR #131) |
| C20 | **Same model set for training + cross-validation** | Low | ❌ Not enforced |

---

## 🔬 P0 — 50-Idea Expansion (2026-11-14)

> Curated from 500 candidates. All items below are **new** (not tracked above).
> Distribution: Research 12 · Benchmarking 10 · Reporting 10 · Visualisation 8 · Tooling 4 · Testing 3 · Science 2 · Community 1

### Research & RL Methods (12)

| # | Idea | Impact | Status |
|---|------|--------|--------|
| R1 | **Surrogate-assisted Bayesian optimisation** (GP + EI) for HP search per env type | Very High | ✅ `surrogate_bayes_opt.py` (PR #103) |
| R2 | **Curriculum learning**: 1s-d → 2s-d → 3s-d → cost modes; auto-promote when reward > threshold | Very High | ❌ Not implemented |
| R3 | **Physics-informed loss**: penalty <latex>\lambda \| \nabla \cdot (K\nabla h) - S_s \partial_t h \|^2</latex> in reward; policy respects governing PDE | High | ❌ Not implemented |
| R4 | **Multi-objective NSGA-II** on (reward, cost, wall-clock); archive Pareto front to HDF5 | High | ❌ Not implemented |
| R5 | **Differentiable MODFLOW surrogate**: CNN predicts <latex>h_{t+1}</latex> from <latex>h_t, q_{wells}</latex>; gradient for MPC step | Very High | ❌ Not implemented |
| R6 | **Equivariant network on grid** | High | ✅ Implemented (PR #102) |
| R7 | **Reward hacking detector** | Med-High | ✅ Implemented (PR #93) |
| R8 | **Constrained MDP / safe RL**: hard constraint <latex>h_{capture} \geq h_{safety}</latex> via Lagrangian dual; report violation rate | High | ❌ Not implemented |
| R9 | **Neuroevolution island model**: 4 islands, migration, diversity | Med-High | ✅ `island_model.py` (PR #101) |
| R10 | **Meta-learning (MAML) on reward weights** | Med-High | ✅ `maml_reward.py` (PR #111) |
| R11 | **Uncertainty quantification**: MC-dropout ensemble (5 DQN heads) | Med-High | ✅ `mc_dropout.py` (PR #112) |
| R12 | **GNN on MODFLOW mesh**: message passing head prediction | High | ✅ `gnn_mesh.py` (PR #113) |

### Benchmarking & Evaluation (10)

| # | Idea | Impact | Status |
|---|------|--------|--------|
| B18 | **Bootstrap CI on benchmark scores**: 95% CI + p-value | Very High | ✅ `bootstrap_ci.py` (PR #84) |
| B19 | **Seed-sensitivity table**: std, IQR, CV per env×algorithm | High | ✅ `seed_sensitivity.py` (PR #90) |
| B20 | **Ablation matrix**: reward component impact | High | ✅ `ablation_matrix.py` (PR #88) |
| B21 | **Cross-env transfer heatmap**: 6×6 matrix + significance | High | ✅ `transfer_heatmap.py` (PR #94) |
| B22 | **Cost-reward Pareto front** with CI envelope | Med-High | ✅ `pareto_front.py` (PR #95) |
| B23 | **Wall-clock performance tracking** with drift detection | Med-High | ✅ `perf_tracking.py` (PR #96) |
| B24 | **CI benchmark gate**: score regression detection | High | ✅ `ci_gate.py` (PR #87) |
| B25 | **Agent-vs-human paired t-test** with Cohen effect size | High | ✅ `paired_test.py` (PR #91) |
| B26 | **Longitudinal benchmark archive** (append-only JSONL) | Med-High | ✅ `bench_archive.py` (PR #97) |
| B27 | **Sample efficiency metric** (episodes-to-80%-of-best) | Med-High | ✅ `sample_efficiency.py` (PR #99) |
| B28 | **Convert all example PNGs to SVG** (scalable vector for website/docs) | Low UX | ❌ Not implemented |

### Reporting & Data Export (10)

| # | Idea | Impact | Status |
|---|------|--------|--------|
| P1 | **Per-step trajectory logging** (HDF5/JSON) | Very High | ✅ `trajectory_log.py` (PR #92) |
| P2 | **MODFLOW convergence trace parser** and analyzer | High | ✅ `convergence_trace.py` (PR #100) |
| P3 | **Seed manifest** (reproducible run metadata JSON) | High | ✅ `seed_manifest.py` (PR #82) |
| P4 | **Particle trajectory export** as npz (T × P × 3) | Med-High | ✅ `particle_export.py` (PR #108) |
| P5 | **Head/velocity field snapshots** to npz every N steps | Med-High | ✅ `field_snapshots.py` (PR #107) |
| P6 | **Failure taxonomy auto-classifier** | High | ✅ `failure_taxonomy.py` (PR #98) |
| P7 | **Reward decomposition** per-component per episode | Med-High | ✅ `reward_decomp.py` (PR #106) |
| P8 | **Checkpoint comparison** (KL divergence + side-by-side table) | Med-High | ✅ `checkpoint_compare.py` (PR #109) |
| P9 | **Observation coverage heatmap** | Med-High | ✅ `coverage_heatmap.py` (PR #110) |
| P10 | **Training curve 3-panel JSON** (TensorBoard-compatible) | Med-High | ✅ `training_curve.py` (PR #117) |

### Visualisation & UX (8)

| # | Idea | Impact | Status |
|---|------|--------|--------|
| V1 | **Plume front tracking plot** | High | ✅ `plume_tracking.py` (PR #116) |
| V2 | **Hydraulic head change heatmap** + flow arrows | Med-High | ✅ `head_change.py` (PR #115) |
| V3 | **Interactive Plotly dashboard** (3D scatter + contour + slider) | High | ✅ `plotly_dashboard.py` (PR #114) |
| V4 | **Video export** (3D trajectory mp4/gif via matplotlib) | Med-High | ✅ `video_export.py` (PR #121) |
| V5 | **Ablation tornado plot**: rank HPs by \|Δscore\| across ±20% perturbation | Med-High | ❌ Not implemented |
| V6 | **Cross-env transfer 6×6 heatmap** with significance stars | Med-High | ✅ `transfer_heatmap.py` (PR #127) |
| V7 | **Well-activation timeline Gantt** (stacked bar) | Med | ✅ `well_gantt.py` (PR #119) |
| V8 | **Benchmark drift line chart** (score vs date + CI + alerts) | Med-High | ✅ `bench_drift.py` (PR #120) |

### Tooling & Workflows (4)

| # | Idea | Impact | Status |
|---|------|--------|--------|
| T1 | **`flopyarcade bench` CLI** | High | ✅ `benchmark.py` |
| T2 | **Hydra-style config system** (YAML + CLI overrides) | Med-High | ✅ `config_system.py` (PR #118) |
| T3 | **MLflow/TensorBoard integration** | Med-High | ✅ `mlflow_integration.py` (PR #122) |
| T4 | **ONNX export stub** + inference benchmark | Med | ✅ `onnx_bench.py` (PR #125) |

### Testing & Quality (3)

| # | Idea | Impact | Status |
|---|------|--------|--------|
| Q1 | **Property-based testing (Hypothesis)**: env invariants | High | ✅ `tests/test_property_based.py` (PR #85) |
| Q2 | **Golden-file regression** (CI diff < 0.1% tolerance) | High | ✅ `golden_regression.py` (PR #123) |
| Q3 | **Performance regression gate** (ms/step < 2x baseline) | Med-High | ✅ `perf_gate.py` (PR #124) |

### Science & Domain (2)

| # | Idea | Impact | Status |
|---|------|--------|--------|
| S1 | **Multi-component reactive transport env** (parent→daughter kinetics) | High | ✅ `reactive_transport.py` (PR #129) |
| S2 | **Heterogeneous aquifer env** (8s-d) | Med-High | ✅ `heterogeneous_aquifer.py` (PR #126) |

### Community & Adoption (1)

| # | Idea | Impact | Status |
|---|------|--------|--------|
| C21 | **Zenodo DOI + reproducible benchmark package**: archive results + config + seeds → DOI; cite in paper | Med-High | ❌ Not implemented |
| C22 | **Review & update** `1-runRandomAgent.ipynb` example notebook (removed from master 2026-11-15, pending review on `feat/review-runrandomagent-notebook`) | Low | ☐ Review pending |

---

## 🌿 Development Branch Plan (Revised)

### Dependency graph

```
Phase 1 (parallel):
  feat/double-dqn        feat/novelty-fix        feat/env-hardening
        │                      │                      │
        │                      │                      │
        ▼                      ▼                      ▼
Phase 2 (parallel):
  feat/convnet-field     feat/perf-render       feat/rl-rlib-tune
        │                      │                      │
        └──────────────────────┼──────────────────────┘
                               ▼
Phase 3:
  feat/gui-split-screen
```

---

### Phase 1 — Independent, unblock everything

#### `feat/double-dqn`
| Task | Detail |
|------|--------|
| A1 | Add target network to `agent.py` DQN path; `get_qs()` uses target for bootstrapping |
| A8 | Unify reward scaling 0→1 across all env types |
| B11 | Add DQN checkpoint save/load (resume) |

**Deliverable:** Double-DQN matches or beats vanilla DQN on ENVTYPE 1 within N episodes. Resume works.

#### `feat/novelty-fix`
| Task | Detail |
|------|--------|
| A2 | Weighted novelty score, threshold stop, separate children vs elites |
| C2 | Debug: novelty increases with action length |
| C3 | Debug: best-reward agent overwritten |
| C4 | Debug: duplicate agents after restart |
| C7 | Check if init triggers limited action set |
| C9 | Pruning + ensemble validation |

**Deliverable:** Neuroevolution stable. Novelty metric length-invariant. Best-agent tracking correct.

#### `feat/env-hardening`
| Task | Detail |
|------|--------|
| A4 | Multi-particle demo environment (demo only, not a new env system) |
| A5 | Capture-zone abstraction (generalise helper wells) |
| A5b | Per-region hydraulic conductivity K (physics enhancement) |
| A6 | **Avoid keep-winning**: cap max distance, random boundary noise | High | ❌️ Discarded (2026-11-20): changes reward structure, breaks benchmark reproducibility |
| A6.1 | **Reward-preservation rule**: No idea may modify the reward structure of the 1–6 environment types (1s-d through 6r-c). The reward formula, penalty terms, and scoring logic are frozen to preserve reproducibility of all pre-existing policy model benchmarks. New reward modifications require explicit opt-in via a new envtype suffix. | Constraint | ✅ Active rule (2026-12-07) |
| A10 | Prevent protection-zone overlap |
| C5 | Verify MODFLOW convergence flag |
| C6 | Fix ENVTYPE 3 reward reset |
| C8 | Test mesh resolution flexibility |

**Deliverable:** New env types (multi-particle, capture zones). All existing types still pass tests.

---

### Phase 2 — Parallel, build on Phase 1

#### `feat/convnet-field`
| Task | Detail |
|------|--------|
| A3 | Feed 2D head + velocity + pressure arrays into Conv2D (reshape observations) |
| A7 | Hyperparameter optimisation (Optuna) for ConvNet + DQN |
| A9 | Multiple initial runs → high-variability seed set |
| C1 | Surrogate model speedup test |

**Deliverable:** ConvNet ingesting full 2D fields. Beats 1D-MLP on ENVTYPE 2/3. HP search config.

#### `feat/perf-render`
| Task | Detail |
|------|--------|
| B1 | Smooth trajectory (interpolate MODPATH steps) |
| B6 | Matplotlib blitting in `play.py` |
| B7 | FPS counter in 2D HUD |
| B8 | HDF5 novelty archive |
| B9 | Auto-profile runtimes |
| B10 | In-memory filesystem for MODFLOW |
| B16 | Progress GIFs during evolution |

**Deliverable:** 2–5× faster play loop. FPS visible. Archive scales. 30+ FPS for 40×40.

#### `feat/rl-rlib-tune`
| Task | Detail |
|------|--------|
| A7 | Tune RLlib (APEX-DQN, IMPALA, PPO) hyperparameters |
| A9 | Seed diversity for RLlib |
| C11 | Test averaging / reproducibility |
| C20 | Enforce same model set for train + CV |
| C19 | Save test game dataset |

**Deliverable:** Benchmark table: DQN vs APEX-DQN vs IMPALA vs PPO vs Neuroevolution per env type.

---

### Phase 3 — Presentation (needs Phase 1+2 stable)

#### `feat/gui-split-screen`
| Task | Detail |
|------|--------|
| B2 | 4-panel split-screen (random / inexperienced / experienced / agent) |
| B3 | Actions bar at top, reward-colourmap |
| B4 | Store & plot all well trajectories |
| B5 | Generational ensemble plot |
| B12 | Auto-update benchmark figures |
| B13 | Animated GIF logo |
| B14 | Scale well linewidth with Q |
| B15 | Edit white/transparent reward line |
| C12 | Sphinx docs + auto-doc |
| C13 | CLI install GIF/video |
| C16 | BinderHub |
| C17 | Autograder upload |
| C18 | Jupyter solutions notebook |

**Deliverable:** `play_gui.py` — 4-panel, live FPS, action bar, trajectory history. Auto benchmarks. Binder-ready.

---

## Top 5 — Recommended Immediate Actions

| Rank | Task | Branch | Effort | Gain |
|------|------|--------|--------|------|
| 1 | Double-DQN + reward unification | `feat/double-dqn` | S | Immediate agent quality lift |
| 2 | Novelty metric fix | `feat/novelty-fix` | M | Unlocks reliable neuroevolution |
| 3 | Env hardening (multi-particle, capture zones) | `feat/env-hardening` | M | Richer game, more realistic |
| 4 | ConvNet full-field input | `feat/convnet-field` | M | State-of-the-art RL path |
| 5 | ~~Matplotlib blitting~~ (B6 ✅ merged) + ~~smooth trajectory~~ (B1 ✅ merged) | — | S | ✅ Done (2026-11-15) |

---

## References

### Novelty / Similarity
- Weighted novelty / fitness: http://people.idsia.ch/~tino/papers/cuccu.evostar11.pdf
- Similarity measures: https://dataaspirant.com/2015/04/11/five-most-popular-similarity-measures-implementation-in-python/
- Approximate novelty: https://books.google.de/books?id=wJiRDwAAQBAJ

### RL / Hyperparameters
- Hyperparameter example: https://arxiv.org/pdf/1207.6682.pdf

### Infrastructure
- Littlest JupyterHub: https://the-littlest-jupyterhub.readthedocs.io/
- BinderHub: https://binderhub.readthedocs.io/en/latest/
- RAM-disk benchmarks: https://www.raymond.cc/blog/12-ram-disk-software-benchmarked-for-fastest-read-and-write-speed/
- pyfilesystem: https://docs.pyfilesystem.org/en/latest/concepts.html

---

## Changelog

| Date | Change |
|------|--------|
| 2026-12-07 | Full roadmap status audit: marked 67 items as implemented (verified in codebase). Deleted 5 stale remote branches. Verified CI pipeline + golden regression tests (66/66 pass). Version 0.7.36. |
| 2026-11-16 | Added A11: Neuroevolution via external libraries (CMA-ES, Ray RLlib ES, EvoTorch, pyribs, QDax, NEAT/TensorNEAT, EvoX). Replaced obsolete GARNE student-project GA. |
| 2026-11-15 | Merged B1 smooth trajectory (PR #62): PCHIP arc-length interpolation + blit-based particle transition, 10 new tests, <0.5 ms overhead. Corrected B6 status (merged 2026-11-03), B7 status (closed unmerged). |
| 2026-11-14 | Merged 9 PRs (dep bumps: imageio/tf/matplotlib/numpy/tqdm; B13 animated banner; B15 reward line; README fix). Reverted MF6+PRT (PR #60) from master → experimental on `feat/mf6-prt-bmi`. Fixed test suite: skipped reverted BMI test, robust num_workers assertion. All 1538 tests pass (2-pass CI style). |
| 2026-11-03 | Layer separation: moved 6 train scripts to `examples/`, split deps into `[solvers]`/`[ray]` extras, made `FloPyAgent` import optional, bumped to 0.7.0, added B17 benchmark suite (requires human control data) |
| 2026-11-01 | Rebuilt: module-split audit, marked 13 items as implemented, re-prioritised remaining work, revised branch plan to 7 branches in 3 phases |
| 2026-11-01 | Added 6-branch development plan + dependency graph |
| 2026-11-01 | Initial: 47 items from `ideas.dev` |
