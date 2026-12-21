> **이 저장소는 [cae-ai-benchmark](https://github.com/pikachu444/cae-ai-benchmark/tree/v1-crashbench)의 `v1-crashbench` 브랜치로 옮겼습니다.** 1차 결과는 2026-12-21 원문 충실도 감사 후 철회했습니다.
> 현재: Crashtral 구현 [crashtral](https://github.com/pikachu444/crashtral) · HiDeNN-AI [hidenn-ai](https://github.com/pikachu444/hidenn-ai) · 비교 [cae-ai-benchmark](https://github.com/pikachu444/cae-ai-benchmark)

# crashbench

A small, reproducible benchmark for **learned crash-dynamics surrogates** on thin-walled shell structures.
It generates ten parametric impact examples (five single-part, five multi-part with contact and spot welds),
runs them with the open-source explicit solver OpenCourant (OpenRadioss-based), quality-checks every run, stores
verified results as Zarr, and trains/compares:

- **Crashtral-lite** – an independent, scaled-down re-implementation of the time-conditioned multi-scale
  transformer described in the Crashtral paper ([arXiv:2612.04257](https://arxiv.org/abs/2612.04257)):
  geodesic patch / part / connector / global tokens, connector-masked attention, Fourier-time adaLN,
  motion / node / element decoders, full or LoRA fine-tuning.
- **NVIDIA PhysicsNeMo baselines** – MeshGraphNet (time-conditional and autoregressive rollout),
  Transolver, GeoTransolver and FIGConvUNet, wrapped to the same input/output contract.

Training regimes: specialist (one model per example), generalist (all examples) and transfer
(pretrain → fine-tune on 5/10/20/40/all runs, full vs LoRA, vs. training from scratch).

> **Disclaimer.** Crashtral-lite is an independent re-implementation written from the public paper only.
> This project is **not affiliated with or endorsed by Mistral AI** and contains **no official Crashtral code
> or weights**. It is also not affiliated with NVIDIA; PhysicsNeMo models are used through the public
> `nvidia-physicsnemo` package. No solver binaries, licenses or simulation datasets are distributed here.

| E01 square tube, axial crush | E07 bumper + crash boxes, 40% offset | E10 simple front end (7 parts, 64 welds) |
|---|---|---|
| ![E01](docs/images/E01_square_tube_axial_pilot.png) | ![E07](docs/images/E07_bumper_crashbox_pilot.png) | ![E10](docs/images/E10_simple_front_end_pilot.png) |

**한국어 요약** — 얇은 쉘 구조물 충돌 예제 10종(단일 파트 5, 접촉·점용접이 있는 다중 파트 5)을 파라미터로 생성해
OpenCourant로 해석하고, 품질검사를 통과한 결과를 Zarr 데이터셋으로 만든 뒤 Crashtral 논문 기반 독립 재구현
모델(Crashtral-lite)과 NVIDIA PhysicsNeMo 모델들을 같은 조건에서 학습·비교합니다. Mistral AI와 무관하며 공식
코드·가중치는 포함하지 않습니다.

Study protocol: [specs/](specs/) · Architecture: [docs/architecture.md](docs/architecture.md)

## Setup

Use Python 3.11+ in a separate environment with CPU PyTorch. Install the project in editable mode with the `.[dev]` extra. Run from the checkout root: configs, plans and outputs are relative to the working directory. With dependencies already available, set `PYTHONPATH=src` and use `python -m crashbench` instead of `crashbench`. Set `PYTHONUTF8=1` on Windows.

```sh
crashbench --help
crashbench sim generate --config configs/sim/e01.yaml --out work/E01_mid
crashbench sim batch --dry-run --limit 2
```

The optional `.[physicsnemo]` extra adds four baseline families. The graph models prefer native torch-scatter, then PyG scatter, then the bundled pure-Torch fallback.

## Native runs

**Solver policy.** OpenCourant is the default and the only solver used to produce ground-truth data (`crashbench sim run` defaults to `--solver opencourant`). LS-DYNA and Abaqus adapters exist only for small solver cross-checks; self-built OpenRadioss binaries are not used.

Copy `configs/paths.example.yaml` to ignored `configs/paths.yaml`. Set `opencourant_root` to the directory containing `exec`, `extlib` and `hm_cfg_files`, and set the actual `opencourant_version`. `CRASHBENCH_OPENCOURANT_ROOT` and `CRASHBENCH_OPENCOURANT_VERSION` take precedence. No solver is bundled. Use a clean directory per job.

```sh
crashbench sim run work/E01_mid/E01_mid.k --threads 1
crashbench sim qc work/E01_mid
crashbench sim convert work/E01_mid work/E01_mid.zarr --split train
crashbench sim convert work/E01_mid work/E01_mid.zarr --verify-only
```

A zero solver exit is not a QC pass. Standalone conversion verifies against native files but does not publish a batch marker. `--solver lsdyna` and `--solver abaqus` only launch native inputs and discover files. Configure executables via `CRASHBENCH_LSDYNA` or `CRASHBENCH_ABAQUS`. No INP translation, license setup, d3plot/ODB decoding or vendor QC is provided.

`crashbench sim batch --jobs 2` resumes the checked-in plan with one solver thread per worker. Read the [restart rules](sims/BATCH.md) first. With pilot outputs available, `crashbench plot E01 --corner mid` renders shape comparisons; `--kind histories`, `multipart` and `contact` render aggregate figures in `reports/figures` (created locally, git-ignored).

## Training

Use `crashbench sim batch --reindex` to assign stable splits from the full plan.
These commands expect populated splits in `data/index.csv`. CPU is the default.
Use `--resume auto` to continue an unfinished run from `last.pt`. Finished runs are protected.
The Kaggle profiles train until validation plateaus, with epoch and training-hour caps.
See [Kaggle training](docs/kaggle.md) for dataset staging, throughput calibration and restartable sweeps.

```sh
crashbench train configs/train/specialist.yaml --example E01 --model crashtral_s
crashbench estimate --examples E01 E05 --max-epochs 300
crashbench bench --models crashtral_s --example E01 --batch-size 2 --steps 5
crashbench sweep specialist --examples E01 E05 --models crashtral_s crashtral_m --max-epochs 300 --patience 8
crashbench eval experiments/runs/crashtral_s_specialist_E01 --split test
crashbench train configs/train/generalist.yaml
crashbench train configs/train/transfer_full.yaml --pair E01_E05 --stage pretrain
crashbench train configs/train/transfer_full.yaml --pair E01_E05 --stage finetune --n 5
crashbench train configs/train/transfer_lora.yaml --pair E01_E05 --stage finetune --n 5
crashbench train configs/train/transfer_full.yaml --pair E01_E05 --stage scratch --n 5
```

Both finetunes use the same source checkpoint. LoRA adds `_lora` to the target name. `run.json` records trainable counts and selected runs. Target sizes: 5, 10, 20, 40 or all. See [architecture](docs/architecture.md), [data](docs/data_format.md), [new examples](docs/adding_an_example.md), [new models](docs/adding_a_model.md) and [testing](CONTRIBUTING.md).

## License

Apache-2.0, see [LICENSE](LICENSE). `third_party/torch_scatter_shim` is original code under the same license.
