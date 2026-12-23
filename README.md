# CAE AI Benchmark

Comparison of learned surrogates for structural crash and static analysis on our own parametric examples. The compared families are Crashtral (Armadillo), PhysicsNeMo models (MeshGraphNet, MeshGraphNet-AR, Transolver, GeoTransolver, FIGConvUNet) and HiDeNN (C-HiDeNN, HiDeNN-TD), with POD+RBF as a baseline.

**Status: work in progress. Results are not final.** Training of the audited models started on 2026-12-21. The phase-1 results were withdrawn after a fidelity audit (`docs/FIDELITY_AUDIT.md`) found missing paper components and bugs in every compared neural model.

## Layout

| Path | Contents |
|---|---|
| `src/`, `conf/`, `docs/` | Study 1, version 2: audited model setups, training protocol, evaluation, fidelity audit |
| `study2/` | Study 2: shape-varying examples, geometry and FE generation |
| `fe/` | Study 1 deck generators and maxima over all solver cycles |

`main` is the only branch and always holds the latest work.

## Tags

| Tag | Points to |
|---|---|
| `train-v2-main` | Code used by the running study 1 main training (102 runs) |
| `v1-withdrawn` | Phase-1 repository `crashbench`, results withdrawn |
| `archive/laptop-study`, `archive/laptop-refactor` | Phase-1 working code from the laptop (checkpoints removed) |

## Rules followed

- Every algorithm is checked against its paper and official code; differences are listed in `docs/FIDELITY_AUDIT.md` with reasons.
- All neural models get the same number of optimizer updates (8,000), with a per-model learning-rate search.
- Test designs are not used for training or model selection.

Implementations live in [crashtral](https://github.com/pikachu444/crashtral) and [hidenn-ai](https://github.com/pikachu444/hidenn-ai); FE reference data are generated with OpenCourant (explicit dynamics) and CalculiX (statics).

Data, simulation outputs and checkpoints are not stored in this repository.
