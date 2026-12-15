# Codex task — Step 1, chunk 1: generators + pilot runs for E01–E05

Read `specs/step1_dataset_spec.md` first; it is the source of truth. This chunk covers ONLY the
single-part examples E01–E05 and the shared infrastructure they need. Do not start E06–E10.

## Hard rules
- Work only inside `C:\SourceCodes\crashtral-study`. Do not modify anything outside it (no system
  Python, no `~/.codex`, no `C:\SourceCodes\.tools`, no other repos). Do not install packages.
- Python: `.venv\Scripts\python.exe`, always with environment variable `PYTHONUTF8=1`.
- Solver: OpenCourant (OpenRadioss-based) through `sims\run_opencourant.ps1 -Deck <deck.k> -Threads 4`.
  At most 2 solver runs at the same time. Check free RAM (> 3 GB) before starting a run.
- Do not kill or touch any process you did not start (e.g. `llama-server`).
- Commit code and small files with git when the chunk is done (large results are git-ignored; keep it so).

## What exists
- `sims/smoke/make_plate_deck.py` + `plate.k`: a working minimal LS-DYNA-format deck that OpenCourant
  runs to NORMAL TERMINATION (shell part, *MAT_PLASTIC_KINEMATIC, *INITIAL_VELOCITY, *RIGIDWALL_PLANAR,
  fixed-width cards). Use it as a reference for card formats that the OpenCourant .k reader accepts.
- `sims/run_opencourant.ps1`: starter -> engine -> anim_to_vtk; returns timings. You may extend it
  (e.g. also run `th_to_csv_win64.exe` on the `*T01` time-history file, a `-WorkDir` option), but keep
  existing behaviour working for `sims/smoke`.
- OpenCourant executables: `C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant\exec\`
  (starter/engine, anim_to_vtk_win64.exe, th_to_csv_win64.exe). Read-only.

## Deliverables of this chunk
1. `sims/generators/common.py`: shared helpers — fixed-width keyword writer, structured shell meshing
   (tubes, hat sections, plates, grooves/tapers), node/element id management, rigid bodies
   (impactor as *MAT_RIGID shell part with mass via density or *PART_INERTIA, or *RIGIDWALL_PLANAR_MOVING
   with mass), metadata JSON writer (params, node/element counts, part ids, thickness per element,
   connectors list — empty for single-part).
2. `sims/generators/materials.py` (or `.k` include): DP590-like steel curve and Al 6061-T6 curve for
   *MAT_PIECEWISE_LINEAR_PLASTICITY, units mm, ms, kg, kN (so stress in GPa, density kg/mm^3,
   velocity m/s == mm/ms). State units in every generator header.
3. `sims/generators/E01_square_tube_axial.py` … `E05_tube_shape_variants.py`, each with:
   - a `PARAM_RANGES` dict (spec ranges; add sensible ranges where the spec only names the parameter),
   - `generate(params, out_dir) -> deck path` writing `<run_id>.k` + `<run_id>.json` metadata,
   - realistic boundary conditions (e.g. E01 tube base fixed, rigid mass with initial velocity on top;
     E02 rigid wall at angle; E03 rigid supports + rigid cylinder; E04 clamped edges + rigid sphere;
     E05 grooves as geometric indentations, taper).
   - element size 3–5 mm, < 30,000 nodes, BT shells (ELFORM=2) with 5 NIP, single-surface contact
     with friction parameter, hourglass control suitable for BT (e.g. *HOURGLASS type 4/5? — check what
     OpenCourant supports and document the choice).
   - output: animation every 0.5 ms; energies + impactor force/velocity history every 0.05 ms
     (use the keywords OpenCourant actually maps to /TH and /ANIM — verify in the starter `.out`).
4. `sims/qc.py`: parse engine `.out` / time-history CSV and evaluate the quality gates
   (normal termination, hourglass/internal < 10%, energy error < 5%, time-step drop < 10x,
   negative volume). Return a dict; log failures to `sims/<example>/failed.csv` with the reason.
5. `sims/pilot.py`: for each of E01–E05 create 3 pilot parameter sets (low / mid / high corner of
   the ranges), generate decks under `sims/<example>/pilot/<run_id>/`, run them (max 2 in parallel,
   4 threads each), apply QC, and write `sims/pilot_summary.csv` with: example, run_id, nodes,
   elements, starter_s, engine_s, total_s, termination, qc values, pass/fail.
6. `sims/plot_initial_final.py`: one PNG per example `reports/figures/<example>_pilot.png`
   showing initial and final deformed shape coloured by plastic strain (pyvista off-screen, from the
   VTK files).

## Physical sanity you must check yourself before finishing
- E01: progressive folding (several lobes) at the impacted end, not global buckling; impactor stops or
  rebounds; peak then plateau force.
- E02: at 0 deg axial folding; at 30 deg global bending.
- E03: plastic hinge at mid span; supports do not let the beam fall through.
- E04: dome-shaped dent, no perforation, sphere rebounds or stops.
- E05: crush starts at the groove / small end of the taper.
- Energy: kinetic energy converts to internal energy; hourglass small.
If a pilot fails a gate or looks unphysical, fix the generator (mesh, contact, hourglass, time-step
settings, end time) and rerun. Record what you changed and why in `sims/CHANGELOG_chunk1.md`.

## Finish with a short report (stdout) listing
per example: nodes, elements, pilot runtimes, QC pass/fail, PNG path, open issues; and the keywords
that OpenCourant's .k reader did NOT accept (with the workaround used).
