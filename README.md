# CAE AI Benchmark

Comparison of learned surrogates for structural crash and static analysis on our own parametric examples. The compared families are Crashtral (Armadillo), PhysicsNeMo models (MeshGraphNet, MeshGraphNet-AR, Transolver, GeoTransolver, FIGConvUNet) and HiDeNN (C-HiDeNN, HiDeNN-TD), with POD+RBF as a baseline.

**Status: work in progress. Results are not final.** Training of the audited models started on 2026-12-21. The phase-1 results were withdrawn after a fidelity audit (`docs/FIDELITY_AUDIT.md`) found missing paper components and bugs in every compared neural model.

## Layout

| Path | Contents |
|---|---|
| `src/`, `conf/`, `docs/` | Study 1, version 2: audited model setups, training protocol, evaluation, fidelity audit |
| `study2/` | Study 2: shape-varying examples, geometry and FE generation |
| `fe/` | Quality check of every analysis (`gate.py`), study 1 deck generators, output conversion, maxima over all solver cycles |
| `tools/reviewNN/` | Code of each numbered review round. `review38` ran the main training queue on the notebook; the higher number is the newer one |
| `tools/followup/` | Tests after the main training: number of updates, extra E05 and E02 designs |
| `tools/scale_audit/` | Check of input and target scales over all examples and models |
| `tools/final42/` | Final evaluation of the 102 runs with 24,000 updates: rules, scoring, packing (finished 2 January 2027) |
| `tools/export/` | Exports of the training ledger and of the verified 24,000-update runs to the published result files |

`main` holds the latest reviewed code. Work in progress is on short-lived branches that are merged through a pull request and then deleted.

File names with a number (`src/worker9.py`, `src/worker10.py`) are successive versions. The training queue checks paths and file hashes while it runs, so they stay in place until the main training ends. The planned layout is in `docs/RESTRUCTURE.md`.

## Tests

The tests that need no training output run on every push:

```sh
python -m pip install -r requirements-test.txt
python -m pytest -q fe/test_gate.py
python -m pytest -q fe/study1
python -m pytest -q fe/convert
python -m pytest -q tools/review38
python -m pytest -q tools/scale_audit
python -m pytest -q tools/final42
python -m pytest -q src/test_budget7.py src/test_control7.py
```

The other tests in `src/` and `tools/` read files under `out/`, which exists only on the training server.

## Tags

| Tag | Points to |
|---|---|
| `train-v2-main` | Code used by the running study 1 main training (102 runs) |
| `v1-withdrawn` | Phase-1 repository `crashbench`, results withdrawn |
| `archive/crashbench-final` | Last state of the phase-1 `crashbench` package |
| `archive/laptop-study`, `archive/laptop-refactor` | Phase-1 working code from the laptop (checkpoints removed) |

Three older pieces of work are kept in the history of `main` only. List or read them with `git ls-tree -r <commit>` and `git show <commit>:<file>`:

| Commit | Contents |
|---|---|
| `5560b45` | Unmerged trial that replaces the copied Crashtral code with the installed `crashtral` and `hidenn-ai` packages |
| `0466f9e` | Server scripts of the study 2 example selection and pilots, before `study2/` |
| `cab662f` | Last laptop version of the withdrawn phase-1 `crashbench` package, newer than tag `v1-withdrawn` |

## Rules followed

- Every algorithm is checked against its paper and official code; differences are listed in `docs/FIDELITY_AUDIT.md` with reasons.
- All neural models get the same number of optimizer updates (8,000), with a per-model learning-rate search.
- Test designs are not used for training or model selection.

Implementations live in [crashtral](https://github.com/pikachu444/crashtral) and [hidenn-ai](https://github.com/pikachu444/hidenn-ai); FE reference data are generated with OpenCourant (explicit dynamics) and CalculiX (statics).

Data, simulation outputs and checkpoints are not stored in this repository.

## License

Apache-2.0, see `LICENSE`.
