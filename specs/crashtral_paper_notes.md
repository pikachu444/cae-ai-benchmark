# Crashtral-lite and PhysicsNeMo crash surrogates

## What the papers report

### Crashtral

The [Crashtral v1 paper](https://arxiv.org/html/2612.04257v1) describes Armadillo in §§3.1–3.3 and Appendices A–B. The [Mistral announcement](https://mistral.ai/news/mistral-crash-dynamics/) provides product context. The architecture and numerical settings below come from the paper's HTML text.

- **Query.** One evaluation at time τ predicts displacement at nodes and von Mises stress and maximum through-thickness effective plastic strain (EPS) on deformable shells. Fourier time features, speed and initial barrier gap modulate transformer blocks through adaptive LayerNorm.
- **Mesh.** Element inputs include relative corner locations, distances to the barrier, gauge and material. Within a part, shared facets define adjacency. The edge cost follows both centroids via the facet midpoint. Recursive far-pole splits and neighboring merges give patches capped at 128 elements. A fixed traversal orders element embeddings for concatenation and projection.
- **Interaction.** Patch self-attention uses 3D rotary embeddings of rest centroids. A separate part stream pools patches, mixes parts and feeds them back. Six connector families carry attachment and physical properties. Before and midway through the trunk, local two-way connector–patch exchanges precede vehicle-wide exchanges. Each element can also read two nearby connectors within 30 mm.
- **Motion and fields.** Compose part and smoothed patch rigid transforms, add a quadratic patch field and a node residual scaled by 0.1. A local decoder blends the parent patch and three same-part neighbors. Element features feed the shell heads and are averaged at incident nodes.
- **Objective.** The paper combines five standardized MSE terms. Displacement and the nonrigid residual each have weight 1, relative displacement across all co-element node pairs has weight 30, stress has 0.036 and EPS has 0.054. Removing a fitted rigid transform supplies the residual target. Displacement statistics vary with time. Stress uses pooled moments. EPS passes through asinh(EPS / 0.001) before standardization. Element supervision excludes inactive and rigid shells.

[Tables 5–6 and §5.2](https://arxiv.org/html/2612.04257v1#A4) give the three main sizes and pretraining settings.

| Published size | Parameters | Width | Patch blocks | Heads |
|---|---:|---:|---:|---:|
| S | 29M | 256 | 12 | 4 |
| M | 358M | 1,024 | 11 | 16 |
| L | 1.48B | 2,048 | 18 | 32 |

Pretraining used 39,824 simulations of eight vehicles, 5 ms output spacing, 12 epochs over run/time pairs, batch 64, bfloat16, Muon and AdamW, warmup followed by a stable rate and decay, and mirror/yaw augmentation.

[§5.3 and Appendix J, Table 16](https://arxiv.org/html/2612.04257v1#A10) describe the 100-run adaptation experiment. Its starting point was an **eight-epoch** M checkpoint. Rank-64 LoRA with α = 128 in every transformer block plus fully trained heads and conditioning left 25.9M parameters trainable. Source replay filled half of each batch of 32. Pretraining statistics were retained. Pickup 3 and Small 2 were unseen vehicles, and Large 2 was a refined mesh. Their update counts were 2,500, 4,000 and 750. The scratch controls used the same target data and update counts, no replay and twice the main learning rate (0.002 versus 0.001).

### PhysicsNeMo

[Nabian et al., arXiv 2510.15201](https://arxiv.org/abs/2510.15201) compare MeshGraphNet and Transolver on 150 body-in-white simulations. The [full-text mirror](https://www.alphaxiv.org/abs/2510.15201.md) supplied the temporal equations and experiment settings when the arXiv PDF was unavailable. A direct model answers independent time queries. One-step autoregression starts from observed states. Rollout training feeds predictions into later steps and differentiates through the sequence. The acceleration update reduces to a second difference at constant Δt. The comparison used 14 of 21 time steps, checkpointing, AMP and cosine learning-rate decay. MeshGraphNet used 15 processors of width 128. Transolver used six 256-wide layers, eight heads and 128 slices.

The [March 17 structural mechanics article](https://nvidia.github.io/physicsnemo/blog/2026/03/17/structural-mechanics/) and [crash example](https://github.com/NVIDIA/physicsnemo/tree/main/examples/structural_mechanics/crash) also cover GeoTransolver and FIGConvUNet. The [recipe reader](https://github.com/NVIDIA/physicsnemo/blob/main/examples/structural_mechanics/crash/readers/zarr_reader.py) uses positions over time and edges. The [rollout code](https://github.com/NVIDIA/physicsnemo/blob/main/examples/structural_mechanics/crash/models/rollout.py) illustrates the velocity and position updates. Local wrappers use the installed PhysicsNeMo 2.3.0 APIs. Upstream main can change independently of that installation.

## Local implementation choices and deviations

All choices in this section belong to this study. No published weights are used.

| Area | What Step 2 implements | Reason and consequence |
|---|---|---|
| Scale | S has 6 blocks, width 224 and 7 heads. M has 12 blocks, width 384 and 12 heads. | S matches the baseline budget. Local M is close to published S in parameter count. |
| Geometry | Quads, fixed-scale coordinates, normals, gauge, material ID, welds and 19 scaled global inputs. Explicit barrier distance takes precedence. Otherwise E01–E10 use the generators' 0.25 mm nominal free gap beyond both shell half-gauges. Tool geometry stays in the mesh. | The ten designs have different tools. Their stores lack a common per-corner barrier distance, full material curves and failure properties. |
| Patches | Unit-hop farthest-point seeds and nearest-seed flooding per connected part component. Target mean 48 shells, with variable sizes. A shared point MLP and mean pooling replace ordered projection. | Near-uniform shell spacing makes hop distance useful. A 128-mesh CPU cache covers repeated queries. There is no hard element cap. |
| Transformer | Joint attention over patches, parts, global and weld tokens, learned projections of rest centroids, Fourier time and adaptive LayerNorm. Only attached patches exchange directly with a weld. | One trunk avoids separate part and connector stacks. No rotary coordinates, vehicle-wide weld stage or nearest-weld element read. Weld descriptors use midpoint and unsigned span vector. |
| Decoders | Quaternion part and patch motions, quadratic correction, sparse node attention over up to four incident or neighboring patches, and a 0.1-scaled node residual. The shell head reads local features, its patch and corner contexts. | Shares the node neighborhood across heads and omits the separate element interpolation network. |
| Labels | Score all stored nodes and shells including the rigid tools. VM is the larger upper/lower surface equivalent stress. EPS is the middle integration point. | These are the outputs of `sims/to_zarr.py::_frame`. The latter differs from the paper's thickness maximum. Rigid zero fields can reduce pooled error, so inspect part results. |
| Statistics and loss | Pool training frames including the initial state. Fit three displacement scales and one each for stress and raw EPS. Constant channels use scale 1. Weighted MSE defaults to 1 per field, with no residual or pairwise loss. | All architectures share a loss under irregular sampling. Initial states are excluded from forecast scoring. No EPS transform is used. |
| Optimization | Sample a run and a noninitial time, batch one, AdamW at 0.0002, gradient clipping, checkpointing and CUDA AMP. No augmentation or schedule. | A fixed training clock includes data access and synchronized updates, ending after the step that crosses the budget. Statistics, saving and final validation are separate. |
| Adaptation | Full-weight initialization from the source, a fresh optimizer, target-subset statistics and no replay. Scratch uses the same seeded subset and time budget. | Compares equal target supervision with 5, 10, 20, 40 or all runs. It does not test source retention or reproduce the paper's LoRA study. |
| Baselines | Native backbones predict 64 features per node. Shared readouts predict displacement and shell fields using pooled corners plus shell descriptors. | Keeps shell targets at their stored locations. Graph edges are bidirectional shell sides and flagged welds. Point models receive incident shell and weld features. |
| Temporal variants | Fixed millisecond time features for all designs. MeshGraphNet AR predicts normalized acceleration and shell rates, integrates velocity before displacement using measured Δt, and backpropagates through up to four steps by default. | A short random window limits memory. Seed velocity uses two observed positions or, at frame zero, the part-2 tool speed in −Z. Evaluation rolls forward from the initial state once without future targets. |

### Measured model sizes

| Config key | Trainable architecture | Parameters |
|---|---|---:|
| `crashtral_s` | Shared token trunk S | 5,027,081 |
| `crashtral_m` | Shared token trunk M | 28,738,569 |
| `meshgraphnet` | 16 processors, width 192, eight checkpoint segments | 5,592,965 |
| `meshgraphnet_ar` | Same processor with previous state, velocity and Δt | 5,594,693 |
| `transolver` | Eight layers, width 256, eight heads, 32 slices | 6,003,141 |
| `geotransolver` | Same dimensions, native geometry and global context | 6,049,565 |
| `figconvunet` | Three levels, three orthogonal 2 × 32 × 32 grids, four nearest neighbors | 6,909,173 |

MeshGraphNet uses the native concatenating edge MLP. PhysicsNeMo's alternative summed projection calls a compiled helper that fails without the Windows C++ compiler. GeoTransolver passes time in global context because the installed dedicated time argument is unimplemented. Optional Warp local queries and Transformer Engine are disabled. FIGConvUNet uses the native PyTorch KNN path. The local scatter shim lacks `segment_csr`, so the adapter supplies a 1-D CSR reduction through `torch.segment_reduce` during import and restores the shim. No package edits are required.

## Running the study

Use PowerShell from the repository root. The tests generate two synthetic welded meshes beneath `tests/fixtures/`. They exercise both Zarr 3 and the converter's format-2 stores through the zarr 3 library. They never enter the real index.

```powershell
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$py = '.venv\Scripts\python.exe'
& $py -B -m unittest discover -s tests -t . -v
& $py -B -m train.train experiments/configs/specialist.yaml --example E01 --model crashtral_s
& $py -B -m train.train experiments/configs/generalist.yaml --model transolver
& $py -B -m train.train experiments/configs/transfer.yaml --pair E01_E05 --stage pretrain
& $py -B -m train.train experiments/configs/transfer.yaml --pair E01_E05 --stage finetune --n 5
& $py -B -m train.train experiments/configs/transfer.yaml --pair E01_E05 --stage scratch --n 5
& $py -B -m train.evaluate experiments/runs/crashtral_s_specialist_E01 --split test
```

`defaults.yaml` sets a 10-minute training budget. Select any model key above. Transfer also accepts `single_E06`, `single_E07` and `multi_E10`. The single-part source covers E01–E05, and the multi-part source covers E06–E09. Keep default run names for automatic checkpoint and paired subset lookup. A requested subset larger than the indexed training split raises an error. Whichever target run starts second reuses the first run's training and validation IDs, even if the FE batch has appended rows. For comparisons across sizes or model families, use the same fixed index snapshot via `--index`.

`experiments/runs/<name>/` contains the resolved settings and run IDs, JSON-lines metrics, a checkpoint with fitted statistics and validation results when available. A missing validation split yields a null loss. Evaluation accepts val, test or ood and reports componentwise displacement RMSE in mm, VM RMSE in GPa and dimensionless EPS RMSE. Overall and part errors pool squared components before taking the square root. Time records retain run IDs and the actual animation clock in ms. Training loss in the summary averages optimizer iterations, while validation loss averages scored frames.

The CUDA check requires at least 4,608 MiB free. The PyTorch allocator has a separate cap. Peak allocated memory excludes the CUDA context and external allocations. Actual GPU memory, throughput, stability and physical accuracy require real runs and cannot be inferred from the CPU fixtures.
