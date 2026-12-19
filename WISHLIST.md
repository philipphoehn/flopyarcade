# FloPyArcade Wishlist

> These are ideas, not commitments. No timeline, no owner, no acceptance criteria.
> Pick one when you're bored.

## Research Ideas
- GNN-based surrogate for unstructured meshes
- Meta-learning (MAML) for fast env adaptation
- Uncertainty quantification (MC Dropout, ensembles)
- Constrained MDP formulations for regulatory compliance
- Multi-objective Pareto frontiers (drawdown vs. energy cost)

## Nice-to-Have Features
- 3D interactive WebGL viewer (Three.js) — ✅ implemented on `feat/webgl-viewer` (pending user testing)
- Leaderboard API + auto-submission
- Multi-agent environments (cooperative pumping)
- Real-time coupling with OpenMando / FEFLOW
- Web-based notebook playground (Binder / CoLab template)

## Ecosystem Integrations
- TorchRL backend
- Weka / MOEA evolution loop
- Custom RLlib algorithms (PPO-L, SAC)
- HuggingFace model hub for pretrained policies

## Long-term Infra
- Git history rewrite (BFG / filter-repo) to remove 275 MB binaries
- Microservices split (simulator API, training API, viz API)
- Cloud deployment templates (AWS, GCP, Azure)
- WASM build for in-browser MODFLOW
