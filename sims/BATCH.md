# Step 1 batch

Run from the repository root in PowerShell. The first command previews the
first ten rows. The second launches or resumes the plan with two workers.

```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -B sims\batch.py --dry-run --limit 10
.venv\Scripts\python.exe -B sims\batch.py --jobs 2
```

Each worker calls `run_opencourant.ps1` with four threads. The runner
checks available RAM and C: free space before each launch. The wrapper
checks RAM again. A worker waits 60 seconds and logs to `sims/batch.log`
if available RAM is at or below `CRASH_MIN_FREE_GB` (default 1.0 GiB)
or the disk has less than 15 GiB free. The ETA starts with the current
pilots and uses observed run times as each example completes.

- `--examples E04 E09 --limit 2` selects one row from each example. The
  limit includes verified rows, so repeating it tests resume. Without
  filters, each round visits E10, then E01 through E09, while rows remain.
  Use `--order plan` for CSV order.
- `--reindex` alone rewrites `data/index.csv` from every marked store.
  A normal launch also rebuilds the index and appends new successes.
  The coordinator appends all outcomes to `sims/batch_progress.csv`.
- A row starts fresh if it has no `.verified` marker. Its unmarked store
  and partial `sims/<example>/runs/<run_id>` are removed before generation.
  Preserve any diagnostics you need before rerunning failed rows. Only
  run one copy of the scheduler for a given workspace.
- An abnormal solver exit gets one retry. The first attempt's logs and
  outputs go under `attempt_1/`. A numerical rejection goes straight to
  `sims/<example>/failed.csv`. Failures leave no verified store. A conversion
  or verification error retains the source frames for diagnosis.
- After verification the raw animations and VTKs are removed. Test cases
  retain all VTKs and discard only native frames with matching VTKs.
  Native decks, metadata, histories, solver listings and logs remain.
  Wall time in the store and index is Starter through native conversion.
  Progress also records solver time and elapsed time including Zarr checks.

## Sampling

`sims/make_batch_plan.py` reproduces [the plan](batch_plan.csv) with seed
20261215. It generates one Latin hypercube per example before splitting.
E02 has 75 main runs, so the two 10% splits receive eight and seven.
The E07 main splits and OOD set balance full width and 40% overlap.
Each OOD row moves one gauge or load beyond one bound by 10% of the
interval width. The `ood` switch in the plan enables that range in the
generator and is excluded from the stored physical parameters.

The ten contact rows per assembly have their own `contact_study` split
and tag. Nine cross three friction levels with three physical clearances.
The tenth changes pitch, offset, impact position or clearance relative
to the center case. E06, E07 and E10 use 0.05, 0.10 and 0.15 mm of air
between welded sheets. E08 uses 19, 21 and 23 mm between panels, and
E09 uses 0.15, 0.30 and 0.45 mm between modules.

The pilot mesh controls are unchanged. An in-memory check of all 1,355
sampled meshes found at most 7,884 input nodes and no degenerate quads.
Some edges fall just below the nominal 3 mm target on 21 E04 rigid
spheres (minimum 2.852 mm) and one E05 grooved tube (2.975 mm).

## Reading the outputs

See [to_zarr.py](to_zarr.py) for the field definitions and CLI.
The stores use Zarr format 2 with Blosc/Zstd and float32 physical data.
Shell connectivity and weld node pairs index rows from zero. Part IDs
retain deck numbering. The tool is included. Histories use the 0.05 ms
clock and fields use the 0.5 ms clock, including any extra terminal frame.
Stress is the larger of the upper and lower von Mises values in GPa.
Plastic strain comes from the middle shell integration point.

[export_physicsnemo.py](export_physicsnemo.py) writes a separate flat
Zarr for the [NVIDIA crash reader](https://github.com/NVIDIA/physicsnemo/blob/main/examples/structural_mechanics/crash/readers/zarr_reader.py).
The reader loads absolute positions, unique shell and weld edges, and
nodal thickness. The data loader in the v2.3.0 example expects a fourth
return value for global features. See the exporter's header for details.
Keep recipe exports separate from the verified study data.

## Checks and revised budget

The [pilot verification table](pilot_zarr_summary.csv) lists compressed
sizes in decimal MB. All 33 pilots passed across 1,266 frames. Comparing
displacement, von Mises stress and plastic strain on the first, middle
and last frames gave zero maximum absolute difference. The pilot stores
were temporary and do not enter the index. The published NVIDIA reader
also loaded the E04 and E09 midpoint exports with matching positions,
edges and gauges, including the four E09 welds.

[The two-row smoke test](batch_progress.csv) completed E04_0001 and
E09_0001 and skipped both on the second invocation. Both are training
rows. Reindexing found two stores. The other 1,353 plan rows remain
unstarted. The [E10 review](CHANGELOG_chunk2.md) explains the
`bumper_outside_wall_y` tag and the limits of this loading case.

Replacing the 42 kg E10 time in the [original estimate](budget_estimate.md)
with the new 421.0 s mean gives approximately 13.42 h at two workers,
or 16.78 h with the same 25% allowance. Pilot means suggest 27.6 GiB
for retained native files, 5.6 GiB for test VTKs and 2.3 GiB for Zarr
payloads. These estimates exclude filesystem allocation overhead and
resource waits. The runner checks actual free space at every launch.
