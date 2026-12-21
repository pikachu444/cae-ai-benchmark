# CAE AI Benchmark

Comparison of learned surrogates for structural crash and static analysis on our own parametric examples. The compared families are Crashtral (Armadillo), PhysicsNeMo models (MeshGraphNet, MeshGraphNet-AR, Transolver, GeoTransolver, FIGConvUNet) and HiDeNN (C-HiDeNN, HiDeNN-TD), with POD+RBF as a baseline.

**Status: work in progress. Results are not final.** Training of the audited models started on 2026-12-21. The phase-1 results were withdrawn after a fidelity audit (`docs/FIDELITY_AUDIT.md`) found missing paper components and bugs in every compared neural model.

## Branches

| Branch | Contents |
|---|---|
| `main` | Study 1, version 2: audited implementations, training protocol, evaluation |
| `study2-geometry` | Study 2: shape-varying examples, geometry and FE generation |
| `laptop-study`, `laptop-refactor` | Earlier phase-1 working code, kept for the record (model checkpoints removed) |
| `v1-crashbench` (tag `v1-withdrawn`) | Phase-1 repository `crashbench`, moved here; its results were withdrawn |

## Rules followed

- Every algorithm is checked against its paper and official code; differences are listed in `docs/FIDELITY_AUDIT.md` with reasons.
- All neural models get the same number of optimizer updates (8,000), with a per-model learning-rate search.
- Test designs are not used for training or model selection.

Implementations live in [crashtral](https://github.com/pikachu444/crashtral) and [hidenn-ai](https://github.com/pikachu444/hidenn-ai); FE reference data are generated with OpenCourant.

Data, simulation outputs and checkpoints are not stored in this repository.
