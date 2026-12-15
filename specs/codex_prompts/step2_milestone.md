# Codex task — Step 2 milestone: Crashtral-lite + PhysicsNeMo baselines (code + tests + GPU smoke)

Source of truth: `specs/step2_models_spec.md`. Dataset layout: `specs/step1_dataset_spec.md`
("Dataset format"). Another Codex job is concurrently writing `sims/to_zarr.py`, `sims/batch.py` and
the FE batch will then run for ~12 h on 8 CPU threads. Do not edit anything under `sims/`.

## Constraints
- Write code only under `models/`, `train/`, `experiments/configs/`, `specs/crashtral_paper_notes.md`,
  and tests under `tests/`. Work only inside `C:\SourceCodes\crashtral-study`. No package installs.
  No git write commands. Do not touch processes you did not start (a user `llama-server` holds GPU
  memory — never stop it).
- CPU: set `torch.set_num_threads(2)`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2` in every test /
  script you run. Keep each test run short (< 2 min).
- Python: `.venv\Scripts\python.exe` with `PYTHONUTF8=1`. Installed: torch 2.13.0+cu126,
  nvidia-physicsnemo 2.3.0, torch_geometric 2.8.1, `torch_scatter` = local pure-torch shim (only
  `scatter` with sum/mean/min/max), warp-lang 1.20.1+cu12, zarr 3, pyvista, h5py. If a PhysicsNeMo
  model needs something missing (e.g. a compiled op), find a pure-torch path or document the gap —
  do not install.

## Tasks
1. References: read the Crashtral paper (arXiv 2612.04257) and the PhysicsNeMo crash recipe
   (arXiv 2510.15201, PhysicsNeMo `examples/structural_mechanics/crash`, the 2026-03-17 structural
   mechanics blog). If you cannot access the web, use what you can find in the installed physicsnemo
   package and say clearly in `specs/crashtral_paper_notes.md` which parts are from the paper and
   which are assumptions. Write those notes (architecture, tokens/patches, losses, time conditioning,
   fine-tuning protocol, model sizes) + a deviations table for our scaled-down version.
2. `models/data.py`: Zarr reader for the per-run layout (works with zarr 3), normalisation stats from
   the train split of `data/index.csv`, sample = (static mesh/graph, params, query time(s), targets).
   For tests, create 2 tiny synthetic runs in the same Zarr layout under `tests/fixtures/` (a few
   hundred nodes, a few time steps, 2 parts + 2 connectors) — the real data will appear later.
3. `models/crashtral_lite/`: geodesic/graph FPS patching per part (cache patch assignments per mesh),
   patch / part / connector / global tokens, transformer backbone with connector→patch attention
   masking, Fourier-time + adaLN conditioning, motion / node / element decoders. Configs S (~5M) and
   M (~25–30M).
4. `models/baselines/`: MeshGraphNet (time-conditional + autoregressive rollout variant), Transolver,
   GeoTransolver, FIGConvUNet via PhysicsNeMo classes, wrapped to the shared input/output contract;
   param counts 5–10M. If a model class is unavailable in physicsnemo 2.3.0, document and implement
   the closest faithful version.
5. `train/train.py` + `train/evaluate.py`: config-driven (YAML under `experiments/configs/`), AMP,
   gradient checkpointing, batch 1, weighted MSE (normalised), metrics in physical units (disp mm,
   stress, EPS; per-part and per-time errors), fixed wall-clock budget, logging of peak VRAM, it/s,
   train/val loss to `experiments/runs/<name>/`. Configs for specialist / generalist / transfer
   regimes (transfer n = 5, 10, 20, 40 + from-scratch).
6. CPU unit tests (`tests/`): each of the 5 models does forward + one backward pass on the 2 tiny
   samples; shape checks; data loader + normalisation tests; patching test.
7. GPU smoke training: 10 min per model on E01 train split IF real E01 Zarrs exist under
   `data/E01_square_tube_axial/` (if fewer than ~10 exist, use what exists and say so) AND
   `nvidia-smi --query-gpu=memory.free` shows >= 4.5 GB free (4608 MiB). Otherwise skip and report.
   Report per model: params, peak VRAM, it/s, train/val loss.

## Final stdout report
Per model: params, test status, smoke-training result or skip reason; paper-notes highlights and
deviations; open issues.
