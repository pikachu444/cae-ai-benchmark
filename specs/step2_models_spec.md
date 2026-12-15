# Step 2 spec: Crashtral-lite and PhysicsNeMo baselines

Workspace: the repository root (`.venv`, `PYTHONUTF8=1`). Code now lives under `src/crashbench/` (originally `models/` and `train/`).
GPU: RTX 3060 Laptop 6 GB. Every model must train with batch 1 graph/mesh, AMP, gradient checkpointing, peak VRAM <= 5 GB.

## References (read before coding)
- Crashtral paper: arXiv 2612.04257 (PDF https://arxiv.org/pdf/2612.04257v1), "Crashtral: A Foundation Model for Full-Vehicle Crash Simulation", built on the "Armadillo" multi-scale transformer with geodesic patches. Product page: https://mistral.ai/news/mistral-crash-dynamics/
- PhysicsNeMo crash recipe: arXiv 2510.15201 and https://nvidia.github.io/physicsnemo/blog/2026/03/17/structural-mechanics (examples/structural_mechanics/crash in the PhysicsNeMo repo).
Write `specs/crashtral_paper_notes.md` summarising the paper's architecture, losses and fine-tuning protocol, and list every deviation our scaled-down version makes and why.

## Shared problem definition (all models identical)
- Inputs: initial node coords, element connectivity, part id, thickness, material id, connectors (weld node/part pairs), global params (impact velocity, mass, angle/offset, friction, barrier distance), query time t.
- Outputs at t: node displacement (3), element von Mises stress, element effective plastic strain.
- Time handling, main mode = time-conditional (query t, like Crashtral). Also implement autoregressive rollout training for MeshGraphNet as in 2510.15201, as an extra variant.
- Normalisation stats from the train split only. Same splits from `data/index.csv`.
- Loss: weighted MSE on normalised displacement + stress + plastic strain (weights in config); report metrics in physical units.

## Crashtral-lite (`models/crashtral_lite/`)
- Tokens: geodesic patches within each part (~32–64 elements per patch, via geodesic/graph farthest-point clustering on the shell mesh), one token per part, one per connector, one global token (impact params). Total tokens per sample a few hundred.
- Patch embedding: small PointNet/attention pooling over member elements (relative coords, thickness, normals).
- Backbone: transformer over all tokens; connector tokens attend to the patches they join (masked attention or extra cross-attention), as in the paper. Time t enters via Fourier features + adaptive LayerNorm (or the paper's method if stated).
- Decoders: motion decoder (part/patch rigid motion), node decoder (per-node displacement from its patch token(s) + local coords, cross-attention to nearby patches), element decoder (stress, plastic strain).
- Sizes: S (~5M) and M (~25–30M, matching Crashtral's smallest 29M if it fits in 6 GB). Config-driven.

## PhysicsNeMo baselines (`models/baselines/`)
MeshGraphNet, Transolver, GeoTransolver, FIGConvUNet, using PhysicsNeMo model classes and the crash recipe's training logic where possible, adapted to our Zarr reader. Keep parameter counts near Crashtral-lite S (5–10M) so the comparison is fair; also report params.

## Training regimes (configs under `experiments/configs/`)
1. Specialist: one model per example.
2. Generalist: one model on all 10 examples together (Crashtral's multi-design pretraining idea).
3. Transfer: pretrain on a source set, fine-tune on a target with n = 5, 10, 20, 40, all training runs; compare with training from scratch on the same n. Pairs: E01->E05 (single->shape variant), single-part set->E06/E07 (single->multi), E06–E09->E10 (multi->unseen assembly).
Fixed compute budget per model per regime (wall-clock GPU minutes), logged.

## Milestone for this step (stop and report after it)
- Code for the data loader, all 5 models, the training loop and evaluation script, with CPU unit tests on 2 tiny samples (shape checks, one backward pass).
- GPU smoke training: 10 minutes per model on E01 train split, report peak VRAM, it/s, train/val loss. ONLY run GPU jobs if `nvidia-smi` shows >= 4.5 GB free; otherwise skip them and report (do not kill any user process).
- Must not slow the running FE batch: keep CPU-heavy tests short, at most 2 threads.
