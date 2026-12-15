# Codex task — chunk 3b: fix energy-error failures after impactor stop + E10 barrier height

The reviewer started `sims/batch.py` and stopped it after 8 rows (the batch is NOT running now; the
CPU is free, you may run solver jobs, max 2 at once). Read `sims/BATCH.md`, `sims/qc.py`,
`sims/to_zarr.py`, `sims/batch.py`, CHANGELOG_chunk1/2.

## Problem 1: E01_0001 failed QC with energy_error = 18.4 %
Params: thickness 1.224 mm, velocity 14.6 m/s, mass 115.8 kg (12.3 kJ). Engine `.out`
(`sims/E01_square_tube_axial/runs/E01_0001/E01_0001_0001.out`) shows the energy error stays within
-0.7 % during the crush, is -4.6 % at 16.7 ms when the impactor KE reaches ~0 (tube fully compacted,
bottoming out), and jumps to +18.4 % by 18.6 ms during the rebound from the compacted stack; it
stays there to the end (24 ms). The crush event itself is clean; the spurious energy is created
after the impactor stops. The spec says to terminate "when the impactor velocity reaches ~0 or at
the example's end time". Expect the same for other high-energy/thin samples (E01, E05, E06, E10)
and for the earlier E06_high / E09_mid pilot failures in `failed.csv`.

Fix (keep it general, all examples):
- In QC + Zarr conversion, define `t_stop` = first time the impactor velocity crosses zero (moves
  away from the structure / rebounds), from the history. Evaluate the energy gate on the window
  [0, t_stop + margin] with a small margin (e.g. 0.5 ms or 2 animation frames — choose and justify).
- If the full-run gate fails but the windowed gate passes, keep the run: store only frames up to the
  window end in the Zarr (and history up to it), record `t_stop`, `qc_window_end`, full-run and
  windowed energy errors in attrs/index, and add tag `truncated_at_stop`. If both fail -> failed.
- Runs that pass on the full run are unchanged (no truncation) so rebound data is kept where it is
  clean (e.g. E04).
- Re-evaluate `E01_0001` from its existing outputs if possible (its animation files may have been
  deleted; if so, it will simply be rerun by the batch). Re-check the 30 pilots with the new rule and
  report which pilots would change status.
- Make sure a failed run is retried by the batch on the next start only if the rule changed for it;
  simplest: failed runs are rerun on resume unless listed with the same rule version — document.
- Optionally reduce wasted solver time: set each example's end time (deck) so it is not far beyond
  the expected stop (e.g. estimate from energy / mean crush force, with margin). Only if safe.

## Problem 2: E10 bumper slides under the barrier (tag `bumper_outside_wall_y`)
In the new 120–190 kg pilots the bumper moved below the finite-height barrier. A full-width rigid
barrier should be effectively unbounded in the height (and width) direction for this test. Make the
wall large enough (or an infinite rigid wall plane moving with the mass, if supported) that the
bumper cannot leave it, check that the structure's vertical motion is plausible (if the whole
assembly dives because of asymmetry, constrain it like a real front end: e.g. rails' rear ends
fixed to the dash, which is fixed), and that the mid pilot stops (velocity reaches ~0) before the end
time. Rerun the 3 E10 pilots; report QC, rail EPS per part, and whether the tag disappears.
Update E10 rows in `sims/batch_plan.csv` only if the parameter ranges change (keep run_ids stable).

## Then
- Run the test suite. Run `sims/batch.py --examples E01 --limit 3` end-to-end to show E01_0001 now
  passes (rerun) with the new rule; then STOP. Do not start the full batch.
- Update `sims/BATCH.md` and the changelogs.

## Rules
Work only inside `C:\SourceCodes\crashtral-study`; do not edit `models/`, `train/`, `tests/` of
step 2 except to keep them passing if the Zarr attrs change (data reader must accept truncated
runs); no package installs; no git writes; do not touch processes you did not start.
Final stdout report: the rule, pilot status changes, E01_0001 result, E10 pilot results, and the
exact relaunch command.
