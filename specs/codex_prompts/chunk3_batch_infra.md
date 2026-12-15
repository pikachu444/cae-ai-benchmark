# Codex task — Step 1, chunk 3: batch infrastructure + E10 range change (do NOT run the full batch)

Read `specs/step1_dataset_spec.md`, `sims/budget_estimate.md`, `sims/CHANGELOG_chunk1.md`,
`sims/CHANGELOG_chunk2.md`. The reviewer will launch the long batch with the script you write.

## 1. E10 range change (run these pilots)
Raise E10's impactor mass/velocity range so that in a good share of samples the front rails also
deform plastically (not only crash boxes + cross member). Choose the range from energy reasoning
(rail mean crush force × useful crush length), keep velocity within 35–56 km/h if possible and
raise mass instead. Run 3 new pilots (low/mid/high of the new range) and confirm:
QC passes, and rails show plastic strain (report max/mean EPS per part) in at least mid and high.
Keep the existing 42 kg pilots; tag them `e10_lowmass`. Update `sims/CHANGELOG_chunk2.md`.

## 2. Sampling plan -> `sims/batch_plan.csv`
Fixed seed. Per example: Latin hypercube main set with counts from `sims/budget_estimate.md`
(E10 with the new range; you may add ~15 `e10_lowmass` runs at the old range as a contrast set),
80/10/10 train/val/test split of the main set, `contact_study` runs for E06–E10
(friction 0.1/0.2/0.3 × gap variants), ~8 OOD runs per example (parameters ~10% outside the
training range, split `ood`). Columns: run_id, example, split, tags, all params as JSON.
Stratify E07 by full/40% offset. Pilots are not part of the plan.

## 3. Zarr converter + verifier -> `sims/to_zarr.py`
Exactly the layout in the spec (`mesh/*`, `connectors/*`, `params` attrs, `time`,
`fields/displacement|von_mises|plastic_strain`, `history/*`). Use float32, chunk per time step,
compression (zstd/blosc). Then `verify(run_dir, zarr_path)`: shapes consistent with metadata, no NaN/
Inf, time monotonic, and a round-trip comparison of first/middle/last frame vs the VTK files
(max abs diff tiny). Read the PhysicsNeMo crash recipe reader in the installed package / docs if
available and add `sims/export_physicsnemo.py` that writes what that recipe expects (VTP per time step
or its Zarr layout) — document which one in its header. Test on the pilots.

## 4. Resumable batch runner -> `sims/batch.py`
- Reads `sims/batch_plan.csv`; for each run: generate deck under `sims/<example>/runs/<run_id>/`,
  run via `run_opencourant.ps1` (4 threads), QC, convert to Zarr under `data/<example>/<run_id>.zarr`,
  verify, then delete that run's raw animation files (`*A###`) and `.vtk` files — EXCEPT for runs in
  split `test` (keep their VTK; delete only the raw `A###` files after VTK exists). Keep `.k`, `.json`,
  `.out`, logs, `T01` + CSV.
- Failed QC runs: log to `sims/<example>/failed.csv` with reason, keep the files small (delete anims),
  no Zarr. Solver crashes: retry once, then log as failed.
- Skip any run that already has a verified Zarr (marker file `<run_id>.zarr/.verified` or entry in
  progress log) -> resumable after sleep/restart. Partially finished run dirs are cleaned and rerun.
- 2 workers (`--jobs 2`), RAM check before each launch (`CRASH_MIN_FREE_GB`, default 1.0), disk check:
  if C: free < 15 GB, pause (sleep + recheck every 60 s, log it) instead of launching.
- Append one line per finished run to `sims/batch_progress.csv`: timestamp, run_id, example, split,
  status (ok/failed/skipped), solver_s, total_s, qc summary, zarr_MB, disk_free_GB.
- Regenerate `data/index.csv` from all verified Zarrs (`--reindex`), with the columns in the spec.
- `--dry-run`, `--examples E01 E02`, `--limit N`, `--order` (default: interleave examples so partial
  results cover all examples; E10 last is NOT ok — interleave).
- Print an ETA line periodically (mean runtime per example × remaining / 2).
- Test it end-to-end on 2 small plan rows (e.g. `--limit 2` on E04/E09) and on resume (kill-free: run,
  then run again and show it skips). Then STOP — do not run the full batch.

## Rules
Work only inside `C:\SourceCodes\crashtral-study`; no package installs (if zarr codecs are missing,
use what is installed); do not touch processes you did not start; at most 2 solver runs at once;
no git write commands. Final stdout report: E10 new range + pilot results (QC, EPS per part),
plan counts per example/split, Zarr size per run, verifier results, the exact command to launch the
full batch, and open issues.
