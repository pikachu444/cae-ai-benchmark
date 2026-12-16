# Training on Kaggle T4s

Start with **E01, then E05**. Finish all seven models on one example before spending
the weekly quota on the next. Keep the same private dataset snapshot, code revision,
training split, schedule and validation grid across models. A capped run has a usable
checkpoint, but only `stopped_by=early_stopping` indicates a validation plateau.

## Set up a notebook

From the checkout root, install the CUDA 13.0 build first and constrain the second install.

```sh
pip install torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -c constraints/kaggle.txt ".[physicsnemo]"
```

Restart the kernel if PyTorch was already imported. The tested Kaggle image's torch
2.11 is too old for PhysicsNeMo 2.3.0. Constraints prevent a later torch upgrade
and keep NumPy at 2.2.6 for the image's Numba. The
[PyTorch release table](https://pytorch.org/get-started/previous-versions/)
pairs torch 2.14.1 with torchvision 0.29.1. It lists no matching torchaudio version.
We leave torchaudio unpinned. If the resolver cannot find a compatible audio wheel,
omit `torchaudio` from the first command. Crashbench does not use audio.

There is no need for a separate torch-scatter install. When the native extension
is absent, MeshGraphNet uses PyG's vectorized scatter, with a pure Torch fallback.
To time forward and backward aggregation separately from a training run, use
`python -m scripts.bench_scatter --device cuda:0` from the checkout.

## Stage the private dataset

Attach a directory containing a published `index.csv` and one `.tar` or `.cbtar`
per example. Archive members start at `<example_dir>/<run_id>.zarr/`, including
hidden Zarr metadata and the batch's `.verified` markers. Adjust the input mount below.

```sh
crashbench data unpack /kaggle/input/crashbench-data /kaggle/temp/crashbench
```

Run this at each session start. Verified stores are skipped on restart. The helper
checks every indexed store before publishing the index. Use a fresh destination
for a different snapshot or an existing store without a marker. Read training
data from local storage with `--data-root /kaggle/temp/crashbench`. An explicit
`--index` can select a separate CSV. Only the training split contributes to field
statistics. OOD and contact-study rows stay out of training by default.

## Estimate the cost and measure throughput

```sh
crashbench estimate --data-root /kaggle/temp/crashbench --examples E01 E05 --max-epochs 300
crashbench bench --models crashtral_s meshgraphnet_ar --example E01 --batch-size auto \
  --steps 200 --device cuda:0 --data-root /kaggle/temp/crashbench
```

The estimate prints CSV by example and model. It sums each training run's sampled
frames or valid rollout windows divided by the E01 throughput, scaled by the ratio of
run nodes to mean E01 nodes (3,289 if E01 is absent). It multiplies by the epoch
count and adds `--overhead-min 1` per job. Frame counts come from the CSV or Zarr
time metadata. With just the index, `assumed_frame_counts` flags use of typical counts.
Measured batch-one T4 rates in samples/s are 10.4 for Crashtral S, 6.8 for M,
6.8 for MeshGraphNet, 1.6 for its AR variant, 8.6 for Transolver, 6.2 for
GeoTransolver and 5.8 for FIGConvUNet. Override E01 rates with
`--samples-per-second crashtral_s=RATE meshgraphnet_ar=RATE` or scale all
rates with `--gpu-factor`. Use the benchmark's measured values after one untimed
warmup step. The estimate excludes repeated validation, early stopping and safety caps.

After epoch one, use `epoch_seconds × remaining_epochs / 3600` from
`metrics.jsonl` for a first training-hours estimate. Add measured validation
and checkpoint overhead. For two simultaneous jobs on a GPU, count the GPU's
elapsed hours once when planning the quota. Shared wall times depend on contention.

## Run the specialist grid

```sh
crashbench sweep specialist --examples E01 E05 \
  --models crashtral_s crashtral_m meshgraphnet meshgraphnet_ar transolver geotransolver figconvunet \
  --max-epochs 300 --patience 8 --min-delta 0.01 --jobs-per-gpu 2 \
  --device cuda:0 --data-root /kaggle/temp/crashbench --output-dir /kaggle/working/runs
```

The default profile is `configs/train/kaggle_specialist.yaml`. The sweep follows the
profile's stop mode. Example ranges such as `E02..E04` expand in order. With two T4s,
split the models between two commands with separate devices and output directories.
Wait for both grids on one example before advancing. Use `--jobs-per-gpu 1` for
exclusive timing. CPU sweeps always run serially.

Before sharing a GPU, the sweep benchmarks each pending model alone for 50 measured
steps with the same per-job memory allowance. It caches the measurement under
`<output-dir>/calibration/` by model, example, GPU type and relevant settings.
Shared runs reuse the measured batch size and set `gpu_shared=true`. Compare
`standalone_samples_per_second` across models. The `samples_per_second` column
records actual training throughput under contention.

For individual experiments, the following profiles share the same defaults.
Use the same data root and output directory throughout a transfer pair.

```sh
crashbench train configs/train/kaggle_generalist.yaml --model crashtral_s --device cuda:0 --data-root /kaggle/temp/crashbench
crashbench train configs/train/kaggle_transfer.yaml --pair E01_E05 --stage pretrain --device cuda:0 --data-root /kaggle/temp/crashbench
crashbench train configs/train/kaggle_transfer.yaml --pair E01_E05 --stage finetune --n 5 --device cuda:0 --data-root /kaggle/temp/crashbench
```

The explicit full fine-tuning profile is `kaggle_transfer_full.yaml`.
Use `--stage scratch --n 5` for the matched target subset and
`kaggle_transfer_lora.yaml` for adapter fine-tuning. The full and LoRA profiles
share the source checkpoint. A single run accepts `--max-steps N` or `--minutes M`
for fixed-budget experiments. In YAML use `stop: time_budget` with `minutes`, or
set `max_steps` to select a cumulative step limit. Those modes keep a constant LR
and validate at checkpoint intervals and the end.

## What counts as an epoch

Each epoch visits every selected training run. For a time-conditional model, draw
`frames_per_run_per_epoch: 8` distinct stored frames per run, including frame zero
in the population. Shorter runs use all frames. Use `all` to take every frame.
The seeded sampler draws again each epoch and shuffles the combined list.
A partial final batch counts. Loss is the mean of the samples' weighted field means,
so a larger mesh does not receive more weight.

For `meshgraphnet_ar`, take frame zero, every fourth stored frame
(`ar_frame_stride: 4`) and the final frame once. A sample is a window forecasting
`rollout_steps: 4` successive states, shortened only if the whole trajectory is
shorter. Draw up to the same K distinct valid starts per run. With F coarse frames
there are `max(1, F - rollout_steps)` starts. A noninitial seed uses the preceding
observed displacement to initialize velocity. Average loss over forecasts within
each window, then over windows. Pass the same K, stride and rollout length to
`estimate` with `--frames-per-run-per-epoch`, `--ar-frame-stride` and `--rollout-steps`.

All seven models use a base LR times √B, with B the chosen batch size. Convergence
runs warm up linearly for `warmup_epochs: 5` (at most half the scheduled steps),
then decay by a cosine to zero at `max_epochs: 300`. Set warmup to zero to disable it.
Validation runs every `val_every_epochs: 1`. The first loss establishes the reference.
Only a drop **greater than** `min_delta_rel: 0.01` resets the counter and reference.
After `patience: 8` validations without such a drop, training stops. Every new minimum,
including a smaller drop, updates `best.pt`. A limit of `max_hours: 6` counts
cumulative training time including data loading across sessions. Setup, validation
and checkpoint I/O are outside this budget. Without validation data only caps apply.

### Batching and memory

- `batch_size: auto` probes forward/backward memory on CUDA, up to an epoch,
  reserving AdamW workspace within `vram_target_gb: 12` GiB. Shared workers split
  this allowance. CPU auto uses one sample. Choose an integer for fixed batches.
- Mixed-run batches use disjoint graphs, masked patch sequences or independent
  equal-point-count groups for native attention and neighbor searches.
  Set `same_run_batches: true` to keep sampled frames of each run together in
  shuffled run order, with a separate partial batch at each run boundary. Repeated frames share
  mesh transfers and routing, and a single-mesh Crashtral batch reuses its geometry encoding.
- CUDA uses pinned memory and two DataLoader workers by default. Set `num_workers: 0`
  for synchronous reads. `cache: ram` keeps decoded training trajectories in memory
  and is the default when `KAGGLE_KERNEL_RUN_TYPE` is set. Use `cache: none` when
  the dataset or simultaneous jobs would exceed host RAM. T4 AMP uses fp16.
  `compile: false` is the default. Test `--compile` with `bench` before enabling it.

## Validation and results

For convergence, the first stored frame reaching each `val_frame_stride_ms: 2`
grid point and the final frame are scored once. All models use the same noninitial
times and normalized absolute displacement, von Mises stress and plastic strain.
Test and OOD metrics use every noninitial stored frame. Physical RMSEs are in mm,
GPa and strain units. AR advances with the actual time gaps between scored frames.

AR predicts rates and integrates them into normalized absolute fields before computing
loss. Its validation `loss` and `rollout_loss` use predictions after a single initial
seed. This is the selection and early-stopping metric. The additional `one_step_loss`
starts each forecast from observed fields and a backward-difference velocity.
A widening difference indicates accumulated rollout error. A high value in both
metrics also warrants inspecting the local forecast. Only the diagnostic uses
observations after the initial state.

Inspect `run.json` and `sweep_status.csv` for `stopped_by`, completed epochs, steps,
samples, best epoch, `time_to_best_s`, training `seconds`, `wall_time_s`,
`gpu_hours` (elapsed GPU job hours including sharing), batch size, GPU name,
peak allocated MiB, throughput, final batch loss and validation/test losses.
`max_epochs` and `max_hours` mark capped runs. Fixed budgets report `max_steps`
or `time_budget`. With validation data, `model.pt` contains the best weights and
is published after scoring the test split. Use `crashbench eval RUN_DIR --split ood`
for a separate OOD evaluation.

## Restart after a timeout

Keep the entire output tree, including the calibration cache and run directories.
Save notebook outputs before a timeout. In a fresh session, repeat setup and
unpack the same snapshot. Copy the previous saved output into a writable directory
and repeat the sweep with the same settings. Each sweep skips completed `model.pt`
runs and rebuilds its CSV from the run artifacts.

For individual jobs, add `--resume auto` or `--resume /path/to/last.pt`. The trainer
saves at startup, after the first batch, every `checkpoint_every_min` training
minutes, around validation and at the end. Work after the last durable snapshot
may be repeated. The snapshot pins split membership, optimizer, scheduler, scaler,
random states, early-stopping counters and the next unconsumed sample. An interruption
during validation repeats that validation. Keep the configuration unchanged for
an exact restart. `--resume-force` bypasses the hash check for deliberate changes.
Choose a fresh `--name` to start a new run.
