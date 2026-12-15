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
- A `.verified` marker always wins. For unmarked runs the scheduler reads
  the latest record per run ID in each example's `failed.csv` before
  launching workers. The current rule is `contact-ke-v2`. Failures under
  this rule stay skipped. Of the `stop-v1` failures, only E09, E02 wall
  travel rejections and the converter's quote errors qualify for retry.
  E03_0013 retains its previous rejection. Earlier unversioned failures
  remain eligible. The preview reports the original rule for skips and
  totals the rows to run and skip. A new failure upgrades a legacy CSV
  while preserving earlier measurements and versions.
- Interrupted rows without a terminal record and eligible retries start
  fresh. Their unmarked store and partial `sims/<example>/runs/<run_id>`
  are removed before generation. Preserve any diagnostics you need before
  rerunning. Only run one scheduler per workspace.
- An abnormal solver exit gets one retry. The first attempt's logs and
  outputs go under `attempt_1/`. A numerical rejection goes straight to
  `sims/<example>/failed.csv`. Failures leave no verified store. A conversion
  or verification error retains the source frames for diagnosis.
- After verification the raw animations and VTKs are removed. Test cases
  retain all VTKs and discard only native frames with matching VTKs.
  Native decks, metadata, histories, solver listings and logs remain.
  Wall time in the store and index is Starter through native conversion.
  Progress also records solver time and elapsed time including Zarr checks.

## Initial contact clearance

Before writing E06–E10, the generator checks every distinct part pair in
the single-surface contact set, including welded sheets. The smooth tool
has its own interface. [The gap check](generators/contact.py) splits each
quad along diagonal 1–3, measures the smallest separation of the two
triangulated midsurfaces and subtracts both nominal half-thicknesses. It
checks intersections, vertex-to-face distances and finite edge pairs.
The target is nonnegative clearance. A gap below −0.02 mm stops generation
with the part IDs and gap. This geometric tolerance does not alter the
contact cards. Penalty overlap can still develop during impact.

The [assembly sweep and pilot review](CHANGELOG_chunk2.md) cover all 690
multipart rows. E09 now has a 60 mm tray and 12 mm of free space under
the modules. Previous E09 stores and run directories are preserved in
`data/_superseded/E09_20261216/` and `sims/_superseded/E09_20261216/`.
The old markers are outside the index and all 168 E09 rows are pending.

## E02 wall stop and fixed base

The [translated termination card](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/control_termination_lsdyna_r.htm)
provides a time horizon. Its energy parameter limits energy imbalance.
The [E02 generator](generators/E02_round_tube_oblique.py) sizes the horizon
from initial energy divided by estimated mean crush force. The inclined
plan rows receive 65.05–81.05 ms. Native output runs to that horizon.

On the 0.05 ms history clock, the first sample with absolute guided-wall
momentum below 10% of its initial magnitude has less than 1% of the initial
wall KE. For the 85 kg wall at 8 m/s this requires |VZ| < 0.8 m/s.
QC records the event time in ms as `t_ke_1pct`, the measured ratio as
`wall_ke_fraction` and the smallest remaining vertical stroke as
`rim_clearance_mm`. After accounting for both shell offsets, the fixed
rim is reached at 200 + 0.25 / cos(angle) mm of vertical travel. A hit at
any point in the native history fails the row as physically ill-posed.
A missing KE event also fails, with a separate reason.

Verified new E02 stores carry `wall_ke_stop`. They include the first
qualifying history sample and animations through that time, subject to
the energy window below. Native files and the requested `params.end_time`
retain the full horizon. Previously verified E02 stores keep their clocks.

## Energy check at impactor stop

The guided tool approaches in −Z. Interpolate the first negative-to-nonnegative
Z velocity crossing on the native time history to obtain `t_stop` in ms.
Use part momentum when its initial mass and momentum match the deck,
otherwise use the tracked tool node, as for the exported force. Set
`qc_window_end` to the earlier of the deck end and `t_stop + 0.5` ms.
This covers one animation interval and ten history intervals after reversal
so the check includes the onset of rebound. Without a crossing, `t_stop`
is null and the window covers the full run.

Both errors are the largest absolute [native energy error](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/computation_checks_r.htm)
on either the Engine print clock or the time-history clock. Values are
fractions. Check the full run first.

| Energy result | Stored data |
|---|---|
| Full error < 0.05 | Keep every sample through the E02 KE event or, for other examples, through the terminal frame. |
| Full error ≥ 0.05 and window error < 0.05 | Add `truncated_at_stop`. Keep each frame and history row whose own timestamp is at or before the cutoff. |
| Both errors ≥ 0.05 | Reject and log the run. |

Normal termination, negative volume, timestep drop, global hourglass energy
and input and history checks still apply to the full solve. The source deck,
native diagnostics and `history.csv` retain the full time span. In Zarr,
`params.end_time` is the requested solver horizon. Use `time` and
`history/time` for the actual stored clocks. Neither is padded to the cutoff.
Verification checks both original clocks, recomputes QC and compares the
retained samples with the source.

The Zarr root's `qc` attribute, `data/index.csv` and progress JSON report
`rule_version`, `t_stop`, `qc_window_end`, `energy_error_full`,
`energy_error_window` and `truncated_at_stop`. The existing `energy_error`
field reports the value used for the decision. A clean run can have a
window end earlier than its last stored frame. Previously verified stores
remain readable and reindex with blank values for unavailable diagnostics.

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

The original in-memory check of all 1,355 sampled meshes found no degenerate quads.
E10 now has 15,026 input nodes, including a 450 × 450 mm moving barrier
meshed at 5 mm. The dash perimeter and two rings beneath the rear rail
rims are fixed. The welds are one mesh row inside each ring. E10 records
36.05 ms to allow for late stops. The plan, sample IDs, 120–190 kg masses
and 35–56 km/h speeds are unchanged.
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

On 2026-12-16, after the [five targeted reruns](CHANGELOG_chunk1.md)
and [E09 pilot replacements](CHANGELOG_chunk2.md), the unrestricted
`sims/batch.py --dry-run` preview selected **1,227 of 1,355 rows**.
The 128 skips comprise 125 verified stores, the two E02 base strikes
and the unchanged E03_0013 rejection. All 168 E09 rows are included in
the 1,227. The full batch remained stopped. The eight targeted solves
used four threads each, at most two at once, and a process-local
`CRASH_MIN_FREE_GB=0.55` with both memory checks enabled. The batch
default remains 1.0 GiB.

The [pilot verification table](pilot_zarr_summary.csv) lists compressed
sizes in decimal MB. All 30 active pilots and the three low-mass E10
controls passed across 1,289 frames after replacing the E09 pilots. Comparing
displacement, von Mises stress and plastic strain on the first, middle
and last frames gave zero maximum absolute difference. The pilot stores
were temporary and do not enter the index. The published NVIDIA reader
also loaded the E04 and E09 midpoint exports with matching positions,
edges and gauges, including the four E09 welds.

[The progress log](batch_progress.csv) includes the earlier E04 and E09
resume check and the original E01_0001 rejection. Under `stop-v1`, the
[limited rerun](CHANGELOG_chunk1.md#limited-batch-rerun) verified E01_0001
with 35 frames and 344 history rows. E01_0002 and E01_0003 kept all 50
frames each. Reindexing found seven verified stores. The [E10 review](CHANGELOG_chunk2.md)
reports the revised rail strains and bumper clearances. None of the three
new E10 pilots triggered `bumper_outside_wall_y`. The tag remains active
for complete loss of vertical overlap in future runs.

The simulation suite passed 57 tests and Step 2 passed 13. Run the two
suites and the bounded check from the repository root with the following
commands. With the markers in place, the last command skips all three rows.

```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -B -m unittest discover -s sims/tests
.venv\Scripts\python.exe -B -m unittest discover -s tests -t .
.venv\Scripts\python.exe -B sims\batch.py --examples E01 --limit 3
```

The following budget predates the E02 and E09 revisions. Replacing
the 42 kg E10 time in the [original estimate](budget_estimate.md)
with the revised 608.7 s mean gives approximately 15.72 h at two workers
for all 1,355 rows, or 19.64 h with the same 25% allowance. The low
pilot ran mostly alone, so actual throughput may differ. Pilot means suggest
29.4 GiB for retained native files, 6.9 GiB for test VTKs and 2.3 GiB for Zarr
payloads. These estimates exclude filesystem allocation overhead and
resource waits. The runner checks actual free space at every launch.
