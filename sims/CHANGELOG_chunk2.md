# E01–E02 corrections and E06–E10 pilot review

## 2026-12-15

**30 of 30 final pilots passed numerical QC and the output checks.** All
impactors rebounded. The new assemblies averaged 50.8 s from Starter through
conversion. E06 needs a qualification about flange opening between welds.
E09 had the smallest margin to the 5% energy gate. The results support
qualitative comparisons of load paths with illustrative materials.

[Pilot data](pilot_summary.csv) · [E01–E05 histories](../reports/figures/pilot_histories.png) ·
[E06–E10 histories](../reports/figures/pilot_histories_multipart.png) ·
[Contact sequence](../reports/figures/pilot_contact_sequence.png) ·
[Compute and storage budget](budget_estimate.md)

Triples below use low, mid, high order. Counts include the moving rigid tool.
Node counts refer to input meshes. Starter also creates one primary node per
rigid body. The largest case has 7,949 nodes including these primaries.

| Pilot | Nodes | Shells | Parts | Verified welds | Elapsed s | Worst energy error | QC |
|---|---:|---:|---:|---:|---|---:|---|
| E01 | 3,289 | 3,184 | 2 | 0 | 54.3 / 60.9 / 95.9 | 1.80% | 3/3 |
| E02 | 3,289 / 5,029 / 5,029 | 3,184 / 4,864 / 4,864 | 2 | 0 | 57.0 / 204.4 / 210.1 | 0.70% | 3/3 |
| E06 | 2,397 | 2,232 | 3 | 14 / 8 / 6 | 51.6 / 50.8 / 48.4 | 1.75% | 3/3 |
| E07 | 4,620 / 4,620 / 3,957 | 4,472 / 4,472 / 3,848 | 5 | 32 | 52.9 / 55.7 / 53.2 | 0.80% | 3/3 |
| E08 | 4,945 | 4,672 | 4 | 0 | 26.5 / 28.4 / 28.2 | 0.44% | 3/3 |
| E09 | 4,665 | 4,604 | 6 | 4 | 18.4 / 19.0 / 20.6 | 4.67% | 3/3 |
| E10 | 7,884 | 7,720 | 8 | 64 | 112.7 / 105.1 / 90.5 | 0.80% | 3/3 |

## Reviewer corrections

- **[E01](../reports/figures/E01_square_tube_axial_pilot.png)** keeps the
  original parameter ranges and solves. The new `bottoming_out` tag uses
  maximum downward tool DZ less the 0.25 mm air gap, at least 75% of 200 mm.
  A compacted stack retains thickness. The measured peak travels of 37.21,
  94.76 and 154.61 mm put only high in this category. An 80% cutoff misses
  the observed 192.4 kN late peak at 18.55 ms. Final force after rebound
  also misses it. The flag is recorded in run JSON and CSV independently of QC.
- **[E02](../reports/figures/E02_round_tube_oblique_pilot.png)** was rerun
  at 0°, 15° and 30° with the same smooth 85 kg tool at 8 m/s. Termination
  is now 24.05 ms axially and 65.05 ms for inclined walls. Final velocities
  were +0.564, +0.437 and +0.692 m/s and final IE reached 99.4%, 99.0% and
  98.8% of initial KE. Travel peaked at 61.23, 171.02 and 150.01 mm, clear
  of the fixed rim. The least projected wall margin was 13.6 mm. The axial
  case folded and the inclined tubes bent globally with 162 and 131 mm
  final lateral tip motion. The runner rejects incomplete stops and travel
  reaching the base. The earlier 22.05 ms runs remain archived.
- E03–E05 used the [previous native runs](CHANGELOG_chunk1.md). The final
  review checked their histories, shapes and QC again.

## Physical findings

**[E06 · double hat](../reports/figures/E06_double_hat_rail_welded_pilot.png).**
The pressed bead initiated local crush near the loaded end. Subsequent
lobes and renewed force peaks accompanied 51.8, 61.8 and 66.0 mm peak tool
travel. Both halves absorbed energy. At 20, 40 and 60 mm pitch, weld lengths
changed by less than 0.00044 mm. The flanges stayed attached at the welds,
but opened between them. Maximum distances between corresponding free-edge
nodes were 14.2, 16.4 and 32.8 mm, including slip. Distances to the nearest
opposing flange triangles peaked at about 8.9, 11.4 and 21.1 mm. The sparse
joint is a poor approximation to a continuous seam. Thickness and speed
also change with pitch, so the pilots alone do not isolate pitch effects.

**[E07 · bumper](../reports/figures/E07_bumper_crashbox_pilot.png).**
Maximum rear-face bow relative to the end chord was 21.0, 18.1 and
18.8 mm. Full-width impacts folded both 90 mm boxes at their beads.
Peak left/right shortening was 8.1/8.1 and 15.1/15.1 mm. The figure shows
the 40% overlap from the left. The struck box shortened 34.3 mm and the
opposite one 0.1 mm. Their final internal energies were 1,457 and 26 J.

**[E08 · door](../reports/figures/E08_door_side_pole_pilot.png).**
The pole travelled 26.8, 31.8 and 33.0 mm. Beam motion reached 22.7, 27.6
and 28.9 mm with the ends fixed. The first sampled outer-to-beam closure
was at 0.5 ms and beam-to-inner closure at 1.0 ms in every case. Direct
outer-to-inner contact near the formed shoulders followed at 1.5, 3.0 and
1.5 ms. The original flat skins remained apart outside the beam at mid.
A shallow 3.25 mm return still left 0.75 mm at low. The final inner stamping
has 10 mm returns beyond the beam edges and preserves the requested 19–23 mm
central clearance. All three corners were rerun.

**[E09 · battery enclosure](../reports/figures/E09_battery_underbody_pilot.png).**
The underside faces +Z. The guided spherical nose strikes the tray from
below in vehicle coordinates. Two closed 2.5 mm thick shell envelopes
represent the modules. The model omits internal cell mechanics. The tray
dented 13.0, 11.5 and 14.3 mm. Case contact with the near module first
appeared at 1.5, 1.5 and 1.0 ms. Both modules contacted each other by
1.5 ms in all cases and loaded the transverse supports. At mid the two
modules moved 3.30 mm each and absorbed 18.7 and 19.1 J.

For E08 and E09, the [contact chart](../reports/figures/pilot_contact_sequence.png)
uses the smallest vertex-to-opposing-facet distance in both directions
minus both nominal half-thicknesses. A nonpositive gap indicates probable
contact. The shared interface does not resolve pairwise forces. All
triangulated part pairs, including the tool, were checked in every frame.
There were **no sampled midsurface crossings**. Finite penalty overlap
remained, up to 0.29 mm for E08, 0.33 mm between case and module and
0.029 mm between modules. A separate E09 low sensitivity check with four
times the self-contact stiffness reduced the case overlap only from 0.333
to 0.318 mm. Starter confirmed the factor. The pilots retain the default.
Sampling cannot exclude short events between frames.

**[E10 · front end](../reports/figures/E10_simple_front_end_pilot.png).**
At 35, 45.5 and 56 km/h the boxes crossed 2 mm shortening at 4.5, 2.5
and 2.0 ms. Peak shortening reached about 18, 25 and 37 mm per box.
The cross member bent, transferring load into both rails and the restrained
dash. The rails remained largely straight and never reached 2 mm mean
axial shortening. Their combined peak internal energies were about 11, 28
and 29 J. The dash absorbed 111, 201 and 304 J and moved up to 4.6, 5.1
and 5.5 mm. The box-first collapse is clear. Later rail collapse was not
observed. The seven deformable parts and wall use 4.5–5.0 mm edges, so
the 6 mm allowance was unnecessary. Mean elapsed time was **102.8 s**.

## Energy and native input checks

| Example | Final IE / initial KE, % | Peak contact / initial KE, % | Largest step ratio |
|---|---|---|---:|
| E06 | 98.6 / 97.6 / 97.7 | 1.00 / 1.75 / 1.67 | 1.90 |
| E07 | 97.5 / 98.4 / 98.1 | 0.53 / 0.53 / 0.75 | 1.64 |
| E08 | 93.6 / 94.6 / 95.4 | 0.37 / 0.33 / 0.40 | 1.80 |
| E09 | 84.6 / 81.8 / 87.3 | 1.95 / 4.55 / 2.22 | 1.24 |
| E10 | 96.9 / 97.7 / 98.3 | 0.56 / 0.71 / 0.78 | 1.67 |

All 30 Engines terminated normally with zero reported global hourglass
energy, no negative volume, no lost deformable shells and no negative
sampled contact energy. The worst time-step ratio was 2.46. Maximum
final part HE/IE was 0.298%. QEPH damping is separate from global
hourglass energy. Including contact work in an additional balance left at
most 0.254% residual over E06–E10. QC still applies the original 5% limit
to the [native energy error](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/computation_checks_r.htm).

- OpenCourant 20261011 translated the [BT shell input](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/section_shell_lsdyna_r.htm)
  to QEPH (24) with five integration points. Warning 1084 concerns global
  integration on the rigid LAW1 tool. It was the only Starter warning in
  the new pilots. There were no initial penetration warnings. Independent
  deck checks verify the thickness offsets and 3–5 mm edge lengths.
- One [single-surface interface](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/contact_automatic_single_surface_lsdyna_r.htm)
  uses a part set containing all deformable sheets with μ = 0.1, 0.2, 0.3.
  The separate smooth tool interface applies normal loading without guide
  drag. Starter reported both TYPE25 contacts and the specified coefficients.
- Each intact spot uses a two-node [*CONSTRAINED_NODAL_RIGID_BODY](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/constrained_nodal_rigid_body_lsdyna_r.htm).
  The reader produced /RBODY. All 328 IDs and secondary node pairs matched
  metadata, counting repeated Starter listings once. This idealization
  cannot predict rupture. No required input keyword was rejected. The
  alternatives involving breakable welds or tied beams were not tested.
- The uncalibrated DP590 curve ends at 0.60 plastic strain. Some fold
  surfaces in E06, E07 and E10 exceed this value. A few E06 quads warp
  sharply across a diagonal. Use these as pilot modes, with limited
  confidence in local peak strains or failure predictions.

## Rejected attempts and reproduction

- [E06 high](E06_double_hat_rail_welded/failed.csv) gained 20.9% energy.
  Rear web shell 880 folded over near the rim and rear part HE reached
  184 J. The revised 1.4 mm bead wraps the webs and crown 16 mm below the
  rim, with axial spacing at most 4.2 mm. Rerunning all pitches at the
  same loads brought high to 1.70% error and rear HE to 0.41 J.
- [E09 mid](E09_battery_underbody/failed.csv) initially lost 8.71% on
  the native measure. Free modules dissipated 14.98 J in friction from
  180.63 J initial KE. Outboard mounts on both cross members reduced the
  error to 6.80%. A 5 mm floor clearance still gave 5.81%. The 55 mm deep
  final tray provides 8 mm of deflection space before the shield contacts
  the stiff central seam. The three new pilots passed, with mid at 4.67%
  and 6.64 J of friction. Keep screening the center strikes in any sweep.

The original decks and results remain in timestamped sibling folders.
Current runs contain the deck, JSON metadata, Starter and Engine output,
VTK frames, native T01 data, `history.csv` and `physical_metrics.json`.
The metadata includes per-part gauges, material and shell counts, connectors
and contact scope. The runner checks 0.05 ms histories and 0.5 ms frames
and uses the guided node's change in momentum for the reaction.

From the project root, the following commands check the decks and reuse
existing pilot attempts. Both memory checks remain enabled. Launches
deferred for low RAM were retried after memory became available.

```powershell
$env:PYTHONUTF8 = '1'
$env:CRASH_MIN_FREE_GB = '0.75'
.venv\Scripts\python.exe -B -m unittest discover -s sims/tests -v
.venv\Scripts\python.exe -B sims/pilot.py --jobs 2
```
