# Crashbench

Generate ten shell-impact examples, check OpenCourant results and train time-conditioned surrogates on verified Zarr stores. See the [study protocol](specs/) and [historical reports](reports/).

**한국어 요약** — 충돌 예제 10종의 입력 파일을 만들고 OpenCourant 해석 결과를 검증해 Zarr로 저장합니다. Crashtral-lite와 PhysicsNeMo 모델을 비교하고, 전이 학습 시 전체 가중치 또는 LoRA만 학습할 수 있습니다. 기존 작업이 끝난 뒤 데이터와 검증 표시를 백업하고 `--dry-run`으로 재개 대상을 먼저 확인하세요.

## Setup

Use Python 3.11+ in a separate environment with CPU PyTorch. Install the project in editable mode with the `.[dev]` extra. Run from the checkout root: configs, plans and outputs are relative to the working directory. With dependencies already available, set `PYTHONPATH=src` and use `python -m crashbench` instead of `crashbench`. Set `PYTHONUTF8=1` on Windows.

```sh
crashbench --help
crashbench sim generate --config configs/sim/e01.yaml --out work/E01_mid
crashbench sim batch --dry-run --limit 2
```

The optional `.[physicsnemo]` extra adds four baseline families and requires compatible torch-scatter. The study used the limited pure-Torch shim in `third_party/torch_scatter_shim`.

## Native runs

Copy `configs/paths.example.yaml` to ignored `configs/paths.yaml`. Set `opencourant_root` to the directory containing `exec`, `extlib` and `hm_cfg_files`, and set the actual `opencourant_version`. `CRASHBENCH_OPENCOURANT_ROOT` and `CRASHBENCH_OPENCOURANT_VERSION` take precedence. No solver is bundled. Use a clean directory per job.

```sh
crashbench sim run work/E01_mid/E01_mid.k --threads 1
crashbench sim qc work/E01_mid
crashbench sim convert work/E01_mid work/E01_mid.zarr --split train
crashbench sim convert work/E01_mid work/E01_mid.zarr --verify-only
```

A zero solver exit is not a QC pass. Standalone conversion verifies against native files but does not publish a batch marker. `--solver lsdyna` and `--solver abaqus` only launch native inputs and discover files. Configure executables via `CRASHBENCH_LSDYNA` or `CRASHBENCH_ABAQUS`. No INP translation, license setup, d3plot/ODB decoding or vendor QC is provided.

`crashbench sim batch --jobs 2` resumes the checked-in plan with one solver thread per worker. Read the [restart rules](sims/BATCH.md) first. With pilot outputs available, `crashbench plot E01 --corner mid` renders shape comparisons; `--kind histories`, `multipart` and `contact` render aggregate figures in `reports/figures`.

## Training

These commands expect populated splits in `data/index.csv`. CPU is the default. Existing run directories are not overwritten.

```sh
crashbench train configs/train/specialist.yaml --example E01 --model crashtral_s
crashbench eval experiments/runs/crashtral_s_specialist_E01 --split test
crashbench train configs/train/generalist.yaml
crashbench train configs/train/transfer_full.yaml --pair E01_E05 --stage pretrain
crashbench train configs/train/transfer_full.yaml --pair E01_E05 --stage finetune --n 5
crashbench train configs/train/transfer_lora.yaml --pair E01_E05 --stage finetune --n 5
crashbench train configs/train/transfer_full.yaml --pair E01_E05 --stage scratch --n 5
```

Both finetunes use the same source checkpoint. LoRA adds `_lora` to the target name. `run.json` records trainable counts and selected runs. Target sizes: 5, 10, 20, 40 or all. See [architecture](docs/architecture.md), [data](docs/data_format.md), [new examples](docs/adding_an_example.md), [new models](docs/adding_a_model.md) and [testing](CONTRIBUTING.md).

## Migration after active jobs finish

1. Wait for all writers to finish. Back up `data/` including `.verified` files and the index, `sims/` plans, pilots, native runs, progress and failure CSVs, and `experiments/runs/`.
2. Apply reviewed changes without replacing runtime artifacts. Switch scripts to the CLI and `experiments/configs/` to `configs/train/`. Configure paths in a separate environment.
3. Test a known checkpoint and inspect `crashbench sim batch --dry-run`. Investigate unexpected reruns: partial unmarked outputs may be removed. Never run two coordinators in one workspace.
4. `crashbench sim batch --reindex` **replaces** the index using marked stores only. A normal launch also rebuilds it. No store migration is required.
