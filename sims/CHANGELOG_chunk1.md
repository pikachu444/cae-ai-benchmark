# E01–E05 pilot record

## 2026-12-15 · Inputs generated, native pilots pending

All 15 decks and metadata files were generated. Windows reported about 1 GiB
available on repeated checks, below the required launch threshold of more
than 3 GiB. No pilot Starter or Engine was launched. The `not_run` rows in
[pilot_summary.csv](pilot_summary.csv) have blank measurements and verdicts.
There are no pilot figures, solver failures, measured runtimes or qualified
physical results yet. The smoke run below is a separate, pre-existing case.

The [initial mesh preview](../reports/figures/chunk1_initial_meshes.png)
shows the tools, specimens and restraints read from five generated decks.
The preview uses E02 high and the other mid cases. It contains no simulated
deformation.

### Changes and checks

- Switched from the smoke model's tonne/s convention to mm, ms, kg, kN.
  The two illustrative flow curves in `generators/materials.py` use GPa
  and kg/mm³. They have no failure or rate calibration. Pilots use DP590.
- Built the rigid tools as 1 mm shells. Tool density equals target mass
  divided by discretized shell volume. Global Z translation is free on the
  striker. Rotation and transverse translation are fixed. The supports are
  fixed in all six directions. All parts share single-surface contact.
- Changed the sphere subdivision after a mesh check found 2.58 mm edges
  near cube seams. The revised equiangular grid limits the central arc to
  5 mm. Tests now cover every edge and corner orientation of every quad in
  every pilot. All edges measure 3–5 mm and all models have fewer than 7,000
  nodes. Independent integration of the exported tool meshes recovers each
  specified mass within 0.1%.
- The smoke Starter resolved `*SECTION_SHELL` with ELFORM 2 and NIP 5 to
  ISHELL 24 and five points, consistent with the
  [Radioss shell mapping](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/section_shell_lsdyna_r.htm).
  The decks retain the requested LS-DYNA BT input. OpenCourant uses QEPH
  physical stabilization. The [*HOURGLASS mapping](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/hourglass_lsdyna_r.htm)
  applies to solids, so no type 4/5 shell control was added.
- The smoke Starter mapped `*DATABASE_BINARY_D3PLOT` to `/ANIM` and
  `*DATABASE_GLSTAT` to `/TFILE`. The resulting Engine deck includes
  `/ANIM/ELEM/EPSP` and `/TFILE/4`. The new runner checks the requested
  0.5 ms animation and 0.05 ms history intervals against the Engine deck
  and actual sample times. It checks the pilot Starter for
  [LAW36](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/mat_024_piecewise_linear_plasticity_lsdyna_r.htm),
  [TYPE25](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/contact_automatic_single_surface_lsdyna_r.htm),
  [RBODY](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/mat_020_rigid_lsdyna_r.htm)
  and [/TH/NODE](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/database_history_node_lsdyna_r.htm).
  These pilot mappings remain unverified. No reader rejection has been
  observed for the new cards.
- Replaced PowerShell text redirection for VTK with a byte copy to avoid
  UTF-16 output. Re-converting a copy of smoke frame 30 reproduced the
  original VTK text. PyVista rendered smoke frames 1 and 30 off-screen
  with 100 physical cells and 121 physical nodes per frame. The coordinates
  already include deformation.
- Converted a copy of the smoke T01 history with the installed converter.
  QC found normal termination, zero global hourglass energy, 0.337% final
  part HE/internal, 0.811% maximum absolute energy error, a 1.003× time-step
  drop and no reported negative volume. QEPH damping is reported separately
  as [part HE](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/time_histories_overview_starter_r.htm).
  QC compares the [native energy balance](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/computation_checks_r.htm)
  at Engine and TH samples. Summary ratios are fractions.

### Physical review still required

| Example | Model choice | Evidence to inspect after solving |
|---|---|---|
| E01 | Fixed base, 0.3 mm forming imperfection 12 mm from rim | Several end folds, initial force peak and plateau, stop or rebound. The high corner carries 16.875 kJ. Check for densification or bottoming before interpreting a stop. |
| E02 | 85 kg wall moving vertically at 11.5 m/s, inclined 0°, 15° and 30° | Compare axial crush and lateral motion at 0° and 30° and inspect the bending mode. |
| E03 | 7.5 kg central cylinder, R16 supports, 48 mm overhang | Midspan hinge and sustained bearing of both flanges on the rollers. |
| E04 | 3 kg drop weight with spherical nose, clamped plate perimeter | Dome-shaped dent, intact contact and rebound or stop. With no damage law, an intact mesh alone cannot establish resistance to perforation. |
| E05 | 75 kg platen at 10 m/s, groove position measured from top | Compare the first plastic hotspot with the groove and small end. |

### Run and inspect

Run these commands from the project root in PowerShell once RAM is available.

```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -B -m unittest discover -s sims/tests -v
.venv\Scripts\python.exe -B sims/pilot.py
```

The runner skips existing attempts and re-evaluates their evidence. It
retries unstarted cases and launches at most two four-thread jobs. Use
`--jobs 1` for sequential launches. To replace a corrected case, append
`E01 --corner high --rerun` to the pilot command. This archives its prior
directory alongside the new attempt. Rejected attempts are recorded in
each example's `failed.csv`.

Each completed case should provide the original T01 CSV and a compact
`history.csv`. The latter uses +Z upward and reports force averaged over
the preceding sampling interval, starting with zero at the initial gap.
For these guided tools the contact impulse equals the change in Z momentum.
If the rigid mass is carried on a reference node, the fallback uses tracked
Z velocity and specified mass. The exporter checks initial velocity and
kinetic energy. Inspect energy transfer and the force trace alongside
`physical_metrics.json`. The ring peak count is an estimate for visual review.

The runner plots E02 high and the other mid cases after numerical checks
pass. To re-render an individual run, use
`.venv\Scripts\python.exe -B sims/plot_initial_final.py E02 --corner low`.
The plots show the deformable specimen on a shared strain scale. A numerical
pass still needs the physical checks above.
