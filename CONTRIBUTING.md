# Contributing

Use the [development setup](README.md#setup). Run checks from the checkout root with `PYTHONUTF8=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1` and `CUDA_VISIBLE_DEVICES=-1`.

```sh
ruff check src tests
python -m pytest -q -m "not gpu and not opencourant"
```

The same unittest cases can run without pytest via `python -m unittest discover -s tests -t .`. CPU CI does not require a solver. Mark new hardware or real solver tests `gpu` or `opencourant`. PhysicsNeMo-specific cases require the optional dependencies.

`tests/test_compatibility.py` looks for a sibling `crashtral-study` checkout or `CRASHBENCH_LEGACY`. Keep it read-only. The suite generates comparison decks in temporary directories here, loads legacy model weights and reads an index with both full and truncated trajectories. Missing external fixtures skip their checks. Do not regenerate expectations from the implementation under test.

Keep local paths in ignored `configs/paths.yaml`. Do not commit proprietary licenses, native runs, checkpoints or stores. Document changes to units, splits or QC rules and add a versioned regression case. See the [architecture](docs/architecture.md) for module boundaries.
