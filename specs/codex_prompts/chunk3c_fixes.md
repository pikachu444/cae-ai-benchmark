# Codex task — chunk 3c: E09 overlap, E02 termination, history-parse bug

The FE batch (`sims/batch.py`) is STOPPED by the reviewer. CPU is mostly free (a GPU smoke-training
job may still run for ~20 min; do not touch it). Max 2 solver runs at once. Read `sims/BATCH.md`,
`sims/batch_progress.csv`, the `failed.csv` files and the changelogs first.

## 1. E09 (and all multi-part generators): no initial contact overlap
8 of 13 E09 batch runs failed with energy error 5.0–6.0 % (gate < 5 %). CHANGELOG_chunk2 notes up to
0.33 mm nominal overlap between E09 contact surfaces (shell thickness offsets). Fix:
- Add a generic pre-solve check in the generator layer: for every pair of parts in the single-surface
  contact, the minimum initial gap between shell surfaces (mid-surface distance minus half-thickness
  sum) must be >= 0 (use a small tolerance, e.g. 0.02 mm, and document it). Apply it to E06–E10 and
  make generation fail loudly if violated. Add tests.
- Fix E09 geometry so the check passes for the whole parameter range (incl. OOD rows in
  `sims/batch_plan.csv`); check the other multi-part examples over their plan rows too (generate only,
  no solve) and fix any violation.
- Run the 3 E09 pilots; confirm energy error < 5 % and plausible physics. If still >= 5 %, find the
  cause (contact stiffness/gap settings, time step, solid-module contact) and fix it; do NOT relax the
  5 % gate.
- Because E09 decks change, all E09 rows must be regenerated: move existing E09 Zarrs and run dirs into
  `data/_superseded/E09_<date>/` and `sims/_superseded/E09_<date>/` (do not delete), and make sure the
  batch reruns every E09 row. Keep E06–E10 runs that passed unless their decks change.

## 2. E02: wall still moving at the end
3 E02 runs failed because the inclined wall was still moving at the end time (wall travel ~190–200 mm,
final VZ up to 3.7 m/s). Instead of dropping them: terminate on impactor kinetic energy < 1 % of the
initial value, with a maximum end time large enough for the slowest plan rows, but also respect the
geometric limit (fixed rim / remaining tube length) — if the wall would hit the fixed base, that row is
physically ill-posed: then record it as failed with a clear reason. Prefer an adaptive end time (OpenCourant
/ LS-DYNA keyword for KE-based termination if supported, else estimate the end time per row from energy /
mean crush force with margin). Rerun the 3 failed E02 rows.

## 3. History-parse bug
`E04_0005` and `E06_0002` failed with `time history: ',' expected after '"'` (JSON-ish parse of the
TH CSV or titles). Find and fix the parser, add a regression test from those files, then reprocess
those two runs (rerun the solver if their raw files are gone).

## 4. Batch integration
Bump the QC/generator rule version so `sims/batch.py` retries exactly the rows affected by 1–3 (and no
others) on the next start. Do not start the full batch. Run `sims/batch.py --dry-run` and report how
many rows will run. Update `sims/BATCH.md` and the changelogs.

## Rules
Work only inside `C:\SourceCodes\crashtral-study`; no package installs; no git writes; do not touch
processes you did not start (GPU training job, llama-server, etc.). Final stdout report: what changed,
E09 pilot results (energy error, physics), E02 rerun results, parse-bug fix + reprocessed runs, dry-run
row count.
