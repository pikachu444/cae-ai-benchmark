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

The default rates use E01 (3,289 nodes) on a 6 GB laptop RTX 3060 with auto
batching and a 4.5 GiB target. Expect roughly similar throughput on a T4,
but measure it on the target device. Three models still use older T4 measurements
at batch size one. The last column shows training time for one million E01-sized
samples at the listed rate, excluding overhead. An AR sample is a rollout window.

| Model | Device | Batch | Samples/s | GPU-hours per million samples |
| --- | --- | ---: | ---: | ---: |
| Crashtral S | 3060 | 140 | 235 | 1.18 |
| Crashtral M | T4 | 1 | 6.8 | 40.85 |
| MeshGraphNet | 3060 | 12 | 10.6 | 26.21 |
| MeshGraphNet AR | 3060 | 9 | 2.3 | 120.77 |
| Transolver | 3060 | 40 | 31 | 8.96 |
| GeoTransolver | T4 | 1 | 6.2 | 44.80 |
| FIGConvUNet | T4 | 1 | 5.8 | 47.89 |

The original specialist round was projected to take about **225 GPU-hours**
to convergence, including **33** for MeshGraphNet and **150** for MeshGraphNet AR.
These projections predate the shorter training rollout and per-run caps. Changing
the rollout length changes the number of valid windows and the cost of each window.
The estimator adjusts the count automatically. The MeshGraphNet AR rate above was
timed with 4-step windows; the default rate is rescaled by `4 / --rollout-steps`
(4.6 windows/s at the default of 2), a linear approximation to remeasure.

With these defaults, 300 epochs and the planned training split sizes, the uncapped
specialist estimate is:

| Examples | Crashtral S | Crashtral M | MGN | MGN AR | Transolver | GeoTransolver | FIGConvUNet | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E01, E02, E05, E06, E07 | 1.5 | 47.8 | 30.7 | 68.3 | 10.5 | 52.4 | 56.0 | 267 |
| E01–E10 | 4.6 | 152.1 | 97.6 | 150.0 | 33.5 | 166.8 | 178.2 | 783 |

Crashtral M, GeoTransolver and FIGConvUNet still use batch-one T4 rates and are
likely overestimated. With the Kaggle caps (3 h per MeshGraphNet job, 6 h otherwise)
the E01–E10 round is bounded by about 278 GPU-hours; capped runs report
`converged=false`. Remeasure throughput with the
desired configuration and override E01 rates with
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
`rollout_steps: 2` successive states, shortened only if the whole trajectory is
shorter. Draw up to the same K distinct valid starts per run. With F coarse frames
there are `max(1, F - rollout_steps)` starts. A noninitial seed uses the preceding
observed displacement to initialize velocity. Average loss over forecasts within
each window, then over windows. Pass the same K, stride and rollout length to
`estimate` with `--frames-per-run-per-epoch`, `--ar-frame-stride` and `--rollout-steps`.

Two optional training settings change how the model learns from a window.
With `ar_pushforward: true`, earlier predictions advance the state without
propagating gradients. Only the final forecast of each window contributes to
loss, even when a short run ends after one step. The default is `false`.
Set `ar_noise_std` to a positive value such as `0.01` to add independent Gaussian
noise once to the normalized seed displacement, stress and plastic strain.
The seed velocity and targets stay unchanged. The default is `0.0`.
Evaluation always rolls out to the last frame with a clean initial state,
independent of the training window length and these options.

All seven models use a base LR times √B, with B the chosen batch size. Convergence
runs warm up linearly for `warmup_epochs: 5` (at most half the scheduled steps),
then decay by a cosine to zero at `max_epochs: 300`. Set warmup to zero to disable it.
Validation runs every `val_every_epochs: 1`. The first loss establishes the reference.
Only a drop **greater than** `min_delta_rel: 0.01` resets the counter and reference.
After `patience: 8` validations without such a drop, training stops. Every new minimum,
including a smaller drop, updates `best.pt`. A limit of `max_hours: 6` counts
cumulative training time including data loading across sessions. Setup, validation
and checkpoint I/O are outside this budget. Without validation data only caps apply.

Kaggle profiles set `max_hours_by_model: {meshgraphnet_ar: 3, meshgraphnet: 3}`.
Each MeshGraphNet job has a three-hour training limit. Unlisted models inherit
`max_hours`. Use `--max-hours` on `train` or `sweep specialist` to override the
profile for all selected jobs. A run hitting the limit reports
`stopped_by=max_hours` and `converged=false` in `run.json`. The sweep CSV records
the effective limit and convergence flag, including for completed runs on restart.

### Batching and memory

- `checkpointing: true` trades extra computation in backward for lower activation
  memory. Both MeshGraphNet variants checkpoint the same 16 processor blocks in
  eight segments. The same flag controls Crashtral blocks, Transolver and
  GeoTransolver activation checkpointing, and the FIGConvUNet backbone.
  Set it to `false` to compare throughput at a fixed batch size.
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

MeshGraphNet caches edge indices and attributes by geometry and device (up
to 32 MiB), plus the most recent packed graph and its offsets (up to 32 MiB).
On the two-thread synthetic CPU fixture with 286 nodes and 1,052 directed
edges, matrix multiplications accounted for about 49% of self CPU time in
a checkpointed forward/backward pass. PyG scatter-add accounted for about
3%. For two frames of one mesh, median graph packing took 0.70 ms cold and
0.005 ms cached over 50 calls. A two-step AR forward/backward pass took
898 ms with both losses and 530 ms with pushforward (three timed passes
after warmup, fp32). These small CPU timings do not predict GPU speedups.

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
Each validation writes `val_rollout_loss` and `val_one_step_loss` to
`metrics.jsonl`. The summary reports both values at the best rollout epoch.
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

## Static solids on HiDeNN E8 and E9

Attach the private `pikachu444/hidenn-e8e9-v1` dataset to the notebook.
Extract `hidenn_e8_e9.cbtar` as a tar archive into a fresh directory. The
`crashbench data unpack` command above expects the shell dataset's CSV and
verification markers. The static reader consumes the extracted JSON and
Zarr v3 stores directly, without writing an index or changing the data.

```sh
mkdir -p /kaggle/temp/hidenn
tar -xf /kaggle/input/hidenn-e8e9-v1/hidenn_e8_e9.cbtar -C /kaggle/temp/hidenn
crashbench train configs/train/kaggle_static.yaml --example E8 --model crashtral_s \
  --data-root /kaggle/temp/hidenn --device cuda:0 --output-dir /kaggle/working/runs
crashbench eval /kaggle/working/runs/crashtral_s_specialist_E8 --split test \
  --data-root /kaggle/temp/hidenn --device cuda:0
```

Point `--data-root` at the directory **containing** both example folders.
Use the unpadded codes `E8` (chip-package thermal warpage) and `E9` (housing
under pressure). The padded codes `E08` and `E09` select separate shell problems.

```text
/kaggle/temp/hidenn/
  E8_chip_package_warpage/
    index.json
    <run_id>.zarr/zarr.json
  E9_housing_press/
    index.json
    <run_id>.zarr/zarr.json
```

To run both examples with the static profile, use the following command.
The sweep skips any already completed jobs in the output directory.

```sh
crashbench sweep specialist --config configs/train/kaggle_static.yaml --examples E8 E9 \
  --models crashtral_s crashtral_m meshgraphnet transolver geotransolver figconvunet \
  --jobs-per-gpu 1 --data-root /kaggle/temp/hidenn --device cuda:0 \
  --output-dir /kaggle/working/runs
```

### Expected static schema

The reader assumes an index such as `{"runs":[{"run_id":"r001"},{"run_id":"r002"}]}`.
A bare list of IDs, filenames, or records also works. Other accepted list keys
are `samples`, `records`, `entries`, `items`, `run_ids` and `data`. An ID-keyed map or
separate `train` and `test` arrays are accepted. Records may use `id` for the
identifier or a local `path`, `zarr_path`, `zarr` or `store` for the filename.
Each store's root `split` attribute determines membership. The original 40
test runs remain fixed. Within each example, sort the 200 training IDs by
SHA-256 of the UTF-8 string `20261215:<run_id>`. The first 20 become validation
and the remaining 180 train the model. Smaller fixtures hold out a rounded 10%.

Each store has `mesh/coords` of shape (N, 3), zero-based `mesh/tets` of
shape (E, 10), `mesh/elem_part` of shape (E,), `fields/displacement` of shape
(1, N, 3), and `time` equal to `[0]`. Each run contributes one sample per epoch.
The six generator inputs are numeric attributes on the `params` group, or a
nested `params` object. The reader sorts the names and checks them against
the training set. Checkpoints retain the parameter and displacement means
and population standard deviations fitted on training runs only. Constant
inputs use a scale of one. Models receive no time features. The loss uses only
displacement and ignores weights for fields absent from the static stores.

The assumed root QoI attribute is `"qoi": {"node_id": 42, "component": 2}`.
It also accepts `node`, `node_index` or `node_idx`, `comp`, or a two-item array. Numeric
indices default to zero-based row and axis offsets. In the QoI object set
`node_index_base` and/or `component_index_base` to 1 for one-based data.
For example, `z`, `uz` and `u3` all select the third displacement component.
Check the producer's convention before comparing results, since an in-range
index alone cannot distinguish the two bases.

### Models and scores

MeshGraphNet splits each of the six corner edges at its midside node using
[CalculiX C3D10 ordering, §6.2.7, Figure 63](https://www.dhondt.de/ccx_2.23.pdf#page=101).
The graph uses the stored morphed coordinates and both directions of each
unique segment. Set `models.meshgraphnet.face_diagonals: true` in the profile
to connect the three midside nodes of each face to each other. This adds
the central triangle on each face. An isolated tet has 24 directed edges
by default and 48 with this option. Transolver, GeoTransolver and FIGConvUNet
operate on nodes. Crashtral-lite groups elements within each part across
shared six-node faces and uses no connector tokens. The single frame has
no next state, so `meshgraphnet_ar` is skipped before training or calibration.
Use `bench --config configs/train/kaggle_static.yaml --example E8` with
`--models` and `--data-root` to measure throughput. The E01 shell estimates
do not cover these solids.

In `test.json`, `overall.relative_l2_displacement` averages the run-level
ratios `||prediction - reference||₂ / ||reference||₂` over all nodes and axes.
Multiply by 100 for percent. A zero reference norm gives a null ratio and
`relative_l2_runs` counts the defined ratios. Every run contributes to
`overall.qoi_mae`, the mean absolute error at its specified node and component.
The defaults `data.displacement_unit: mm` and `data.qoi_unit: um` multiply
the absolute component error by 1,000 to report µm. Both settings accept
`m`, `mm`, `um` or `µm`. See `per_run` for individual errors and
`sweep_status.csv` for the two test means and reporting unit.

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
