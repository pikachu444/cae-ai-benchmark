# E01–E05 pilot record

## 2026-12-16 · Chunk 3c wall termination and native histories

The [E02 decks](generators/E02_round_tube_oblique.py) still use the
smooth, vertically guided 85 kg wall at 8 m/s. The translated
[`*CONTROL_TERMINATION`](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/control_termination_lsdyna_r.htm)
maps to `/RUN` and `/STOP`. Its `ENDENG` field concerns energy imbalance,
so it cannot stop on the wall's remaining kinetic energy. The Engine
runs to a row-specific maximum and the stored samples end at the first
measured wall KE below 27.2 J. The native histories keep the full run.

For sizing, 2,720 J over 171 mm of inclined pilot travel implies about
16 kN at 1.6 mm gauge. The axial pilot gave about 44 kN at 1.2 mm.
The estimate scales mean force linearly with gauge and limits the
estimated stroke to the fixed rim. Twice that stroke divided by initial
speed gives the constant-deceleration time. The generator adds 60% for
the slow tail after bending, rounds up to whole ms and includes one more
0.05 ms history interval. It preserves the previous minimum horizons.
The 83 plan rows span 65.05–81.05 ms. The estimate sets a time budget
only. [QC](BATCH.md#e02-wall-stop-and-fixed-base) checks actual speed
and peak downward travel separately. The three retry decks differ from
the originals only in the end-time field.

### Three E02 reruns

| Run | Deck end, ms | First KE < 1%, ms | Peak stroke, mm | Remaining stroke, mm | Full error | Outcome |
|---|---:|---:|---:|---:|---:|---|
| E02_0002 | 81.05 | 40.150 | 201.245 | −0.986 | 9.60% | Fixed base reached |
| E02_0005 | 77.05 | 59.150 | 188.629 | +11.624 | 0.60% | Verified |
| E02_0013 | 81.05 | 36.400 | 201.780 | −1.510 | 21.20% | Fixed base reached |

All three Engines terminated normally. E02_0002 and E02_0013 reached
the rim at 39.700 and 35.850 ms while descending at 2.817 and 3.960 m/s.
Their low KE samples occurred after base contact. Both are
[physically ill-posed](E02_round_tube_oblique/failed.csv) and have no
verified store. On E02_0005 the wall slowed from −0.80081 to −0.79802 m/s
across the threshold. Its last retained history sample has 0.9951% of
initial wall KE at 183.479 mm travel. The full history shows reversal
at 71.334 ms. The store contains 119 frames and 1,184 history samples.

### Native history repair

The original `th_to_csv` output put unescaped quotes in the padding
after node and interface variable names. The offending byte sequences
were `/"H` in E04_0005 and `Q"M` in E06_0002. The [reader](qc.py)
strips the short suffix on recognized native channels before strict
CSV tokenization. It still rejects ambiguous labels, inconsistent column
counts, malformed numeric rows and non-finite values. The [regressions](tests/test_qc.py)
use the original header and three samples from each file.

The recovered original histories contained 121 and 321 samples, with
full energy errors of 1.019% and 1.445%. The parser returned the same
values as before on 200 previously readable histories. Neither failed
directory retained animations, so both needed fresh solves on identical
keyword decks. The original E02, E04 and E06 evidence is preserved under
`sims/_superseded/<code>_20261216/`.

Both reruns [verified successfully](batch_progress.csv). E04_0005
retained 13 frames and 121 history samples at 1.019% full error.
E06_0002 retained 34 frames and 321 samples at 1.419%. The three new
stores, including E02_0005, had zero maximum difference on the sampled
VTK fields. The Step 2 reader loaded every frame and all six stored
history channels matched their source samples at float32 precision.

## 2026-12-15 · Chunk 3b stop-window check

All 15 current E01–E05 pilots still pass on the full run. The three E04
tools reverse at 3.047, 2.573 and 2.210 ms. Their full-run errors are
0.339%, 1.000% and 0.900%, so the converter keeps all 13 frames per case.
The [batch guide](BATCH.md) defines the stop rule and the archived E02
table below predates the longer inclined-tool runs in [chunk 2](CHANGELOG_chunk2.md).

The first batch tube, E01_0001, used 1.2241 mm steel, 115.829 kg and
14.602 m/s. Its original Engine and T01 outputs put the first reversal
at 16.6961 ms between velocities of −0.1773 and +0.0154 m/s. The largest
absolute error through 17.1961 ms was 4.60%. The Engine first exceeded
5% at 17.39 ms and reached 18.40% on rebound. The original rejection
remains in [failed.csv](E01_square_tube_axial/failed.csv). The saved
diagnostics establish eligibility for truncation. The animations had
already been removed, so a fresh solve was needed for the store.

### Limited batch rerun

The [three-row check](batch_progress.csv) completed with three verified
training stores. The E01_0001 keyword deck and generated Engine deck
matched the originals byte for byte. The late energy excursion differed
between solves, although both peaks in the stop window were 4.60%.
The source of that variability is unresolved. Both runs reached about
176.5 mm of travel, deep into the compacted stack.

| Row | Stop, ms | Window end, ms | Full error | Window error | Frames | History rows |
|---|---:|---:|---:|---:|---:|---:|
| E01_0001 | 16.674 | 17.174 | 7.542% | 4.600% | 35 | 344 |
| E01_0002 | 18.311 | 18.811 | 1.327% | 1.327% | 50 | 481 |
| E01_0003 | 9.225 | 9.725 | 1.600% | 1.600% | 50 | 481 |

E01_0001 carries both `bottoming_out` and `truncated_at_stop`. Its final
stored frame is at 17.00010 ms and the last retained history sample is at
17.15013 ms. All three runs had zero maximum absolute difference on the
sampled VTK fields. The Step 2 reader loaded every frame, and all six
stored history arrays matched the selected source samples exactly at
float32 precision. The other two runs retain clean rebound through 24.05 ms.

## 2026-12-15 · Chunk 1b completed

**15/15 final pilots passed numerical QC and showed the expected modes.**
Mean runtime was **46.6 s per run**, including Starter, Engine and conversion.
Engine alone averaged 37.2 s. These are elapsed times per pilot, excluding
queueing, plotting and superseded attempts. See the [full-precision CSV](pilot_summary.csv)
and [force, velocity and energy curves](../reports/figures/pilot_histories.png).

All 15 Engines terminated normally. Each had zero global hourglass/internal
energy, no reported negative volume and no lost specimen shells. The maximum
absolute energy error was 3.10% (limit 5%), and the largest initial/minimum
time-step ratio was 2.46 (limit 10). The separate HE column reports final
part damping divided by internal energy. IE/KE₀ is final internal energy
as a share of initial kinetic energy. Positive tool velocity points upward.

| Pilot | Nodes | Shells | Starter s | Engine s | Total s | HE % | Error % | Δt ratio | Peak kN | IE/KE₀ % | Final m/s | QC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E01_low | 3289 | 3184 | 2.2 | 43.3 | 54.3 | 0.0152 | 1.800 | 1.61 | 80.8 | 97.5 | +0.765 | Pass |
| E01_mid | 3289 | 3184 | 1.8 | 52.2 | 60.9 | 0.0148 | 1.600 | 2.33 | 115.3 | 98.3 | +0.606 | Pass |
| E01_high | 3289 | 3184 | 2.1 | 84.7 | 95.9 | 0.0153 | 1.325 | 2.46 | 192.4 | 98.3 | +1.051 | Pass |
| E02_low | 3289 | 3184 | 1.9 | 42.6 | 53.4 | 0.0025 | 0.134 | 1.46 | 97.4 | 99.4 | +0.564 | Pass |
| E02_mid | 5029 | 4864 | 1.9 | 50.7 | 65.1 | 0.0088 | 0.417 | 1.54 | 49.4 | 81.9 | −3.357 | Pass |
| E02_high | 5029 | 4864 | 1.9 | 42.5 | 54.4 | 0.0051 | 0.443 | 1.58 | 35.7 | 84.0 | −3.155 | Pass |
| E03_low | 5650 | 5432 | 1.9 | 19.8 | 28.2 | 0.0186 | 2.618 | 1.34 | 12.6 | 97.3 | +0.076 | Pass |
| E03_mid | 6160 | 5927 | 2.4 | 20.6 | 30.4 | 0.0091 | 3.100 | 1.34 | 19.6 | 96.0 | +0.788 | Pass |
| E03_high | 6670 | 6422 | 2.4 | 22.7 | 31.6 | 0.0195 | 2.900 | 1.31 | 24.1 | 95.7 | +1.149 | Pass |
| E04_low | 6162 | 6009 | 2.2 | 13.3 | 19.0 | 0.0095 | 0.339 | 1.08 | 15.7 | 78.5 | +3.637 | Pass |
| E04_mid | 6642 | 6489 | 2.1 | 16.9 | 23.1 | 0.0087 | 1.000 | 1.12 | 21.7 | 79.1 | +4.383 | Pass |
| E04_high | 6954 | 6801 | 2.4 | 17.2 | 23.6 | 0.0081 | 0.900 | 1.11 | 30.8 | 87.0 | +4.081 | Pass |
| E05_low | 3289 | 3184 | 2.3 | 53.6 | 62.7 | 0.0158 | 1.100 | 1.75 | 63.3 | 98.4 | +0.730 | Pass |
| E05_mid | 3289 | 3184 | 2.4 | 45.2 | 55.3 | 0.0100 | 0.700 | 1.51 | 83.3 | 99.1 | +0.591 | Pass |
| E05_high | 3289 | 3184 | 1.9 | 33.1 | 41.1 | 0.0285 | 3.100 | 1.45 | 149.4 | 96.1 | +1.015 | Pass |

### Physical review

Measurements below follow low, mid, high order. The linked images show the
initial and last sampled specimen on a common scale within each image.
The 0.5 ms animation samples describe shapes. The 0.05 ms histories give
forces and energy. Each run directory contains `physical_metrics.json` and
`history.csv`.

- **[E01 · square tube](../reports/figures/E01_square_tube_axial_pilot.png) · 70.4 s mean.**
  Progressive folding started within 10 mm of the struck rim. The tubes
  shortened 38.4, 94.6 and 153.5 mm with at most 0.11 mm final ring-center
  drift. Four, six and eight radial extrema correspond to about two, three
  and four folds, with some asymmetric folding at mid. Initial peaks of
  80.8, 115.3 and 162.6 kN gave way to oscillating plateaus averaging 38.7,
  71.0 and 101.8 kN (2–6 ms for low, 2–12 ms otherwise). High reached
  192.4 kN at 18.55 ms during densification. Maximum tool travel was
  154.6 mm, clear of the base. All three tools rebounded.
- **[E02 · round tube](../reports/figures/E02_round_tube_oblique_pilot.png) · 57.6 s mean.**
  At 0° the tube folded axially by 63.2 mm with less than 0.01 mm ring
  drift. Repeated force peaks ended in rebound. At 15° and 30° the tubes
  bent globally, with 138.9 and 113.0 mm lateral tip motion. The thicker
  30° tube bent near the base. Force peaked at 2.60 and 2.75 ms, then
  relaxed under continued loading. Both walls were still descending at
  the time limit, with 17.7% and 15.6% of initial KE remaining. Travel
  reached 112.5 and 119.1 mm. Every frame retained at least 16 mm of
  projected wall coverage beyond the tube. These corners also vary
  thickness and self-friction, so they cannot isolate an angle threshold.
- **[E03 · hat beam](../reports/figures/E03_hat_beam_3pt_bend_pilot.png) · 30.1 s mean.**
  Initial force peaks at 0.10–0.15 ms settled into sustained bending loads.
  A plastic hinge formed within 2 mm of midspan in all cases. Maximum
  outer-layer plastic strains there were 0.415, 0.530 and 0.381, versus
  at most 0.085 outside the striker footprint. Peak flange sag was 27.1,
  31.4 and 37.5 mm. Both flanges spanned both rollers in every frame,
  with at least 44.2 mm overhang. Estimated roller-axis gaps stayed
  between −0.14 and +0.17 mm after nominal shell thickness correction.
- **[E04 · clamped plate](../reports/figures/E04_plate_ball_impact_pilot.png) · 21.9 s mean.**
  Dome-shaped dents centered near the intended offsets reached 16.1, 16.9
  and 17.2 mm, then recovered to 10.7, 13.5 and 15.0 mm. Mean depth fell
  from the axis to one and two ball radii in all cases. Force peaked at
  2.2–3.3 ms and returned to zero as the balls rebounded. Final sampled
  ball clearances were 3.4, 9.0 and 11.2 mm. No ball passed through the
  plate. The model has no damage law and cannot establish a real material's
  perforation threshold.
- **[E05 · grooved tube](../reports/figures/E05_tube_shape_variants_pilot.png) · 53.0 s mean.**
  At 0.5 ms the strongest plasticity lay 2, 22 and 34 mm from the struck
  end. Low began at the small end where the groove starts, with its center
  12 mm down. Mid and high localized within 2 mm of the 24 and 36 mm
  groove centers. Repeated force peaks accompanied 93.9, 62.7 and 38.4 mm
  of shortening. The thicker high case reached 149.4 kN and reversed
  earliest. All three tools rebounded.

### Corrections and evidence

1. The converter left stray bytes after padded node and interface labels,
   including `8f 71 56` in E01_mid. Latin-1 preserves every byte and the
   parser keeps the facility, ID and variable while discarding the suffix.
   It retains strict column counts, unique labels and finite-value checks.
   [The compressed fixture](tests/fixtures/E01_midT01.csv.gz) reproduces
   the original 481 samples. Reprocessing the existing 52.2 s Engine run
   recovered node 2449 VZ and a 115.35 kN peak without a new solve.
   The [original read failure](E01_square_tube_axial/failed.csv) remains logged.
2. The first E02 model used the same friction for wall sliding and tube
   self-contact. At 15° and 30° the native energy errors reached 13.14%
   and 30.60%. Friction accounted for 741.5 and 1716.1 J. Including contact
   in a separate balance left under 0.08% residual, consistent with the
   [native error definition](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/computation_checks_r.htm).
   The original 5% gate remains unchanged. To study normal wall loading
   without tangential dragging, all three angles now use an ideal smooth
   [surface-to-surface tool contact](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/contact_automatic_surface_to_surface_lsdyna_r.htm)
   and [single-surface self-contact](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/contact_automatic_single_surface_lsdyna_r.htm)
   on the tube alone (μ = 0.1, 0.2, 0.3). Starter confirmed two TYPE25
   interfaces and the intended coefficients. Extended the inclined platen
   upslope to cover the swept tube. These results apply to a smooth wall.
3. The 11.5 m/s smooth fixture passed numerical QC but approached the fixed
   rim after 199.8 and 198.4 mm of travel at 15° and 30°. The tools were
   still descending at 7.56 and 5.88 m/s. Reran all angles with the same
   85 kg mass at 8 m/s (2720 J), bounding free travel to 176.4 mm over
   22.05 ms. [Rejected E02 attempts](E02_round_tube_oblique/failed.csv)
   retain the measured values. Timestamped directories under the E02
   pilot folder preserve both earlier sets, including their axial controls.
4. All final Starter files reported zero errors. No required keyword was
   rejected. Deformable LAW36 shells resolved to QEPH (24) with five points.
   Warning 1084 switched rigid LAW1 tool shells to global integration.
   Verified the Engine decks, sample times and initial KE. Rigid part mass
   and momentum channels were zero, so the guided tool reaction uses
   mass times ΔVZ/Δt on the tracked node. The plots use
   [mid-layer EPSP and separate QEPH part damping](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/faq_rad_post_processing_r.htm).
   Physical shell selection excludes zero-ID rigid display links, which can
   reuse a roller's part ID. Some local tube strains exceed the last
   tabulated flow point (0.60). Interpret these as qualitative pilot modes
   with illustrative material data.

Ran with `--jobs 2` and four threads per solver. With about 1 GiB available,
the default check initially deferred launches. The cached E01_mid Engine
reported 58 MB and Starter 201 MB. This batch used a process-local
`CRASH_MIN_FREE_GB=0.75` with both checks enabled. The default remains
1.0 GiB. A final `sims/pilot.py --jobs 2` pass reused all 15 attempts.

## 2026-12-15 · Chunk 1 before native pilots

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
