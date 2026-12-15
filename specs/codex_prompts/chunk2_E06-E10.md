# Codex task — Step 1, chunk 2: multi-part examples E06–E10 + pilots (and two E01/E02 fixes)

Read `specs/step1_dataset_spec.md` (source of truth) and `sims/CHANGELOG_chunk1.md` (what already
works with OpenCourant). Reuse `sims/generators/common.py`, `materials.py`, `qc.py`, `pilot.py`,
`history.py`, `plot_initial_final.py`; extend them rather than duplicating.

## Reviewer fixes from chunk 1 (do these first)
1. E02 mid/high (inclined wall) were still moving at -3.3 m/s at the end time and internal energy
   reached only ~80% of initial KE. Extend the E02 end time (or end when |v| < 0.2 m/s) so the
   impactor stops/rebounds in all three pilots; rerun E02 pilots.
2. E01_high bottoms out (force ~190 kN plateau at 15–19 ms: tube fully compacted). Keep the spec
   ranges, but add a `bottoming_out` flag to the run metadata/QC row (e.g. final crush > 80% of
   length or force > 2.5x mean crush force at the end) so these runs can be tagged in the dataset.

## New examples (multi-part; contact between parts is the point)
Implement generators `E06_double_hat_rail_welded.py` … `E10_simple_front_end.py` as in the spec:
- Each part is its own *PART with its own thickness; all deformable parts in one
  *CONTACT_AUTOMATIC_SINGLE_SURFACE (friction parameter). Make sure parts are offset by half
  thicknesses (no initial penetration) — check the starter `.out` for initial penetration warnings
  and fix them.
- Spot welds (E06, E07, E10, optional E08/E09): use what OpenCourant's .k reader actually supports
  (`*CONSTRAINED_SPOTWELD`, `*CONSTRAINED_NODAL_RIGID_BODY`, or beam welds +
  `*CONTACT_TIED_SHELL_EDGE_TO_SURFACE`); verify in the starter `.out` that each weld is created.
  Record each weld in metadata as connector: node pair + part pair.
- E09 cell modules: solid elements or thick shells, whichever OpenCourant handles robustly; keep
  < 30,000 nodes.
- E10: bumper, 2 crash boxes, 2 front rails, cross member, dash panel (5–8 parts), welds, full-width
  rigid wall, 35–56 km/h. This is the largest model; keep it < 30,000 nodes and note its runtime.
- Element size 3–5 mm (E10 may use up to 6 mm if needed to stay under 30k nodes — document it).
- Metadata per run: part list (id, name, thickness, material), element counts per part,
  connectors, contact definition, params.

## Pilots
- 3 pilots per example (low/mid/high corner), same runner/QC as chunk 1, `--jobs 2`, 4 threads.
- Physical sanity per example (check it yourself, write findings to `sims/CHANGELOG_chunk2.md`):
  E06 progressive folding of the closed rail, welds hold or fail plausibly, flanges stay together;
  E07 bumper bends, crash boxes fold (offset case: asymmetric folding);
  E08 pole intrudes, intrusion beam bends, outer panel contacts beam then inner panel (contact
  sequence visible); E09 case dents, modules contact case/each other, no penetration;
  E10 crash boxes fold before rails, load path into rails/dash.
  Energy: KE -> IE, hourglass small, contact energy reasonable (not negative or huge).
- PNG per example `reports/figures/<example>_pilot.png` (initial vs final, plastic strain, parts
  distinguishable) and extend `reports/figures/pilot_histories.png` (or a second figure) to E06–E10.
- Update `sims/pilot_summary.csv` for all 30 pilots.

## Budget estimate
Write `sims/budget_estimate.md`: mean runtime per example from the pilots, a proposed run count per
example (spec targets: 60–150 per example, more for cheap ones, fewer for E10; plus ~10
`contact_study` runs each for E06–E10; plus ~8 OOD runs per example), with 2 runs in parallel, and the
total estimated wall time. Fit it into about 24 h; say what you would cut if it does not fit.
Do NOT start the full batch.

## Rules
Work only inside `C:\SourceCodes\crashtral-study`; no package installs; do not touch processes you
did not start; at most 2 solver runs at once (you may set `CRASH_MIN_FREE_GB=0.75` for the runs);
do NOT run git commands that write (the reviewer commits). Finish with a short stdout report
(per example: nodes, elements, parts, welds, pilot runtimes, QC, physics verdict, PNG path; then the
budget table; then open issues and unsupported keywords with workarounds).
