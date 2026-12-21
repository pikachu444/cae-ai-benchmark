# CAE AI Benchmark

Comparison of learned surrogates for structural crash and static analysis on our own parametric examples. The compared families are Crashtral (Armadillo), PhysicsNeMo models (MeshGraphNet, MeshGraphNet-AR, Transolver, GeoTransolver, FIGConvUNet) and HiDeNN (C-HiDeNN, HiDeNN-TD), with POD+RBF as a baseline.

**Status: work in progress. Results are not final.** Training of the audited models started on 2026-12-21. The phase-1 results were withdrawn after a fidelity audit (`docs/FIDELITY_AUDIT.md`) found missing paper components and bugs in every compared neural model.

## Branches

| Branch | Contents |
|---|---|
| `main` | Study 1, version 2: audited implementations, training protocol, evaluation |
| `study2-geometry` | Study 2: shape-varying examples, geometry and FE generation |
| `laptop-study`, `laptop-refactor` | Earlier phase-1 working code, kept for the record (model checkpoints removed) |

## Rules followed

- Every algorithm is checked against its paper and official code; differences are listed in `docs/FIDELITY_AUDIT.md` with reasons.
- All neural models get the same number of optimizer updates (8,000), with a per-model learning-rate search.
- Test designs are not used for training or model selection.

Data, simulation outputs and checkpoints are not stored in this repository.

## Dependency split

The `deps-split` branch consumes the two implementations through full Git
commit IDs in `requirements-models.txt`. Keep this branch separate from the
active study until all 102 runs have been retrieved and checked.

- The distribution `crashtral` provides the architecture, settings and synthetic tests.
  `src/crashtral_adapter.py` selects already normalized impact velocity and
  clearance by name, preserves static design vectors and keeps model state keys.
- The distribution `hidenn-ai` exports `hidennbench`. It owns the C-HiDeNN
  contact sources, PGD solver, adaptive TD axes and vector C3D10 operators.
- Private FE inputs, study definitions and evaluation remain external to the
  model packages. The original `crashbench` data interfaces and PhysicsNeMo
  runtime are still required by the comparison environment.

Use a dedicated Python 3.12 environment with the study's CPU dependencies,
including PhysicsNeMo 2.3.0, PyTorch with Muon, and a C++17 compiler. The
following commands assume the two pinned revisions are available on GitHub.
For an unpublished mirror, substitute only the two repository URLs with
`git+file:///...` locations in a temporary requirements file. Preserve both
full commit IDs. Use a recent pip for local VCS requirements.

```bash
python -m pip install -r requirements-models.txt
export BENCHMARK_PYTHON="$(command -v python)"
source env.sh
"$py" src/model_deps.py
"$py" tools/check_legacy_forward.py
"$py" tools/check_interfaces.py "$HOME/projects/CAE-AI-Benchmark/Phase01/v2"
"$py" tools/check_split.py "$HOME/projects/CAE-AI-Benchmark/Phase01/v2"
```

The first comparison reads only the selected model sources from the historical
Git commit and uses synthetic tensors. It requires the full benchmark history.
The next check verifies the original contact lock and compares five probe
responses with a temporary C++ build. The last command runs the 90 tests and
`evidence10.py --check-only` in a temporary tree with private evidence paths.
Pass `--phase2` to change the location of the phone interpolation receipt.
Use normal Python assertion mode. These checks submit no training or analysis
jobs. The stop-control test uses a local HTTPS listener.
