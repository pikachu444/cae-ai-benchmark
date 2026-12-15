# Codex task — refactor into the installable package `crashbench`

You are working in a separate git worktree: `C:\SourceCodes\crashtral-study-refactor`
(branch `refactor/crashbench`). The original folder `C:\SourceCodes\crashtral-study` is running a
12-hour FE batch and GPU jobs from its own copy of the code: NEVER read-modify-write anything there.
You may READ its `data/` (Zarr stores) and `sims/*/runs/` outputs for compatibility tests only.
No git write commands (the reviewer commits). No package installs: run tests with the existing venv
`C:\SourceCodes\crashtral-study\.venv\Scripts\python.exe` and `PYTHONPATH=src`; `PYTHONUTF8=1`;
at most 2 CPU threads (`OMP_NUM_THREADS=2`, `torch.set_num_threads(2)`); no GPU use; no solver runs
except at most ONE short OpenCourant smoke run for the solver-adapter test.

## Reviewer findings to fix (current code)
- Not a package: top-level `sims/`, `models/`, `train/` scripts; `sys.path.insert` hacks in
  `train/train.py`, `train/evaluate.py`; no pyproject.
- Hard-coded solver path `C:\SourceCodes\.tools\...` in `sims/run_opencourant.ps1`; Windows-only
  runner in PowerShell; LS-DYNA/Abaqus not abstracted.
- Examples are modules with a `PARAM_RANGES` dict + `generate()` and magic numbers
  (impactor mass, velocity, end time hard-coded per file); no Example base class/registry.
- `train/common.build_model` is an if/else on name strings; no model registry; config handling is
  hand-rolled YAML merging.
- Duplicated plotting/inspection (`sims/plot_initial_final.py` 406 lines, `sims/inspect_pilots.py`
  291 lines); `sims/batch.py` (361 lines) mixes scheduling, QC, conversion, cleanup, logging (print).
- Sparse docstrings (e.g. batch.py 20 functions / 3 docstrings, models/data.py 16 / 4), terse names
  and unexplained constants in `models/crashtral_lite/__init__.py`.
- No logging module, no CLI, no lint config, no CI, thin README, no LICENSE.

## Target layout
```
pyproject.toml            # name crashbench, src layout, deps, optional extras [physicsnemo], [dev]
src/crashbench/
  config.py               # OmegaConf (or dataclass+YAML if omegaconf missing) config loading
  logging.py
  cli.py                  # `crashbench sim generate|run|batch|qc|convert`, `crashbench train`, `crashbench eval`, `crashbench plot`
  sims/
    examples/base.py      # Example ABC: name, param_space (ParamSpace w/ ranges, OOD), build(params)->Model,
                          # impactor/termination settings as class attributes, metadata
    examples/e01_square_tube_axial.py ... e10_simple_front_end.py   # one subclass each, registered
    registry.py
    mesh/ (keyword writer, shell meshers: tube, hat, plate, sphere, ...), materials.py
    solvers/base.py       # SolverAdapter ABC: prepare(deck), run(deck, threads)->RunResult, outputs()
    solvers/opencourant.py (Python subprocess, path from config/env CRASHBENCH_OPENCOURANT_ROOT),
    solvers/lsdyna.py, solvers/abaqus.py  # adapters with the same interface (LS-DYNA/Abaqus may be
                          # thin/partial: command construction + output discovery; document gaps)
    qc.py                 # reusable gate functions + QCResult dataclass, rule versions (stop-v1)
    history.py, sampling.py (LHS, splits, OOD, contact study), batch.py (scheduler only)
  data/
    schema.py             # dataclasses for the per-run Zarr layout (must match existing stores)
    zarr_io.py (writer+reader+verify), physicsnemo_export.py, normalization.py, dataset.py
  models/
    registry.py           # @register_model("crashtral_s") etc.; common forward signature
    crashtral_lite/ (patching.py, tokenizer.py, backbone.py, decoders.py, model.py) — clear names,
                          # docstrings explaining each constant
    baselines/ (meshgraphnet.py, transolver.py, geotransolver.py, figconvunet.py) thin wrappers
    lora.py               # LoRA adapters for Linear layers (rank, alpha, target modules), merge/unmerge
  train/ (trainer.py, regimes.py: specialist / generalist / transfer with finetune: full|lora, losses.py)
  eval/ (metrics.py, evaluate.py)
  viz/ (plots.py: initial/final shape, histories, contact sequence — one implementation)
configs/ (sim/*.yaml, train/*.yaml incl. transfer_full.yaml and transfer_lora.yaml, paths.example.yaml)
scripts/ (thin wrappers only, if needed)
tests/ (pytest: unit tests per module + compatibility tests)
docs/ (architecture.md with diagrams in mermaid, data_format.md, adding_an_example.md, adding_a_model.md)
README.md (English + Korean summary), LICENSE (Apache-2.0), CONTRIBUTING.md,
.gitignore (data/, sims outputs, runs/, checkpoints, .venv, logs), ruff config in pyproject,
.pre-commit-config.yaml, .github/workflows/ci.yml (CPU tests, ruff; torch CPU wheel; skip tests that
need OpenCourant/GPU via markers).
```
Move the existing specs/, reports/ (small files only) and keep `specs/` as-is.

## Requirements
1. Behaviour preserving: for every example, the new Example subclass must generate a deck that is
   byte-identical (or numerically identical after parsing) to the current generator for the same
   params — add a golden test comparing against the old generator output (generate old decks into a
   temp dir by importing the old modules from `C:\SourceCodes\crashtral-study\sims\generators` read-only).
2. Compatibility: the new reader must read the existing Zarr stores in
   `C:\SourceCodes\crashtral-study\data\` (incl. truncated `stop-v1` runs) and `data/index.csv`;
   add a test (skipped if that folder is absent, e.g. in CI).
3. Models: same parameter counts and identical outputs for the same weights/inputs as the old
   modules (load old state_dict into new modules in a test). Common forward signature.
4. LoRA: `finetune: {mode: full|lora, rank: 16, alpha: 32, targets: [qkv, out, ff]}` for
   Crashtral-lite (and generically for Linear layers); transfer regime runs both modes; trainable
   parameter count logged. Unit test: LoRA forward == base forward at init; only adapters trainable.
5. No absolute paths or machine-specific info in code or committed config; solver roots via
   `configs/paths.yaml` (git-ignored) or env vars; provide `paths.example.yaml`. Grep the tree for
   `C:\`, `pikac`, `LEETAEHO`, license paths before finishing.
6. Type hints and docstrings on public functions/classes; `logging` instead of print (CLI prints ok).
7. All tests pass on CPU (`pytest -q` with PYTHONPATH=src) within a few minutes, 2 threads.

## Final stdout report
New tree, what moved where, test results (count, golden/compat/LoRA tests), any behaviour that
could not be preserved, remaining gaps (LS-DYNA/Abaqus adapters depth), and how to migrate the
running project to the new package after the batch finishes.
