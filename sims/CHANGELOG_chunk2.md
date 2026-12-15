# E01–E02 corrections and E06–E10 pilot review

## 2026-12-16 · Chunk 3c initial gaps and E09 floor clearance

The [new generator check](generators/contact.py) measures minimum
triangle separation for every pair of parts in the single-surface set,
including edge and face intersections. It subtracts both shell
half-thicknesses and rejects a gap below −0.02 mm before writing a deck.
The tolerance does not change any solver contact setting.

All 690 multipart plan rows generated successfully, including 40 OOD
and 50 contact-study rows. These are the smallest surface gaps over all
part pairs and rows. The separate rigid tool interface is outside this set.

| Example | Plan rows | Smallest initial gap, mm | Parts at the minimum |
|---|---:|---:|---|
| E06 | 138 | 0.050 | Hat flanges |
| E07 | 138 | 0.050 | Welded box interfaces |
| E08 | 158 | 3.446 | Beam and inner panel |
| E09 | 168 | 0.150 | Left and right modules |
| E10 | 88 | 0.050 | Welded sheets |

All 56 previously verified E06, E07, E08 and E10 decks matched the new
generators byte for byte. The 14 archived E09 batch decks also had
positive initial clearances, with minima from 0.157 to 0.300 mm. The
0.33 mm overlap in the earlier low pilot developed **during impact**.

The original E09_0014 reached 7.5% native error. At 1.800 ms its contact
energy was 16.78 J out of 227.52 J initial KE. Friction contributed
12.36 J, elastic storage 4.31 J and damping 0.11 J. The
[native error](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/computation_checks_r.htm)
excludes contact work. Adding it back as a diagnostic left a −0.084%
residual at that sample. The acceptance limit remains strictly below 5%
on the original measure.

The [revised tray](generators/E09_battery_underbody.py) has 12 mm of
clear space ahead of the module seam, up from 8 mm. This allows more
local deformation before sliding against the two 2.5 mm shell envelopes.
An extra 5 mm mesh row deepens the tray to 60 mm and keeps the cross
members inside the rim. Module spacing, sheet gauges, welds, friction,
time step controls and loading are unchanged. The new midpoint's peak
contact energy fell from 8.22 to 6.34 J. The frictional component at
those peaks fell from 5.33 to 2.91 J.

### Revised E09 pilots

All three passed on their entire records. Each 4,765-node deck has
4,704 shells and four verified welds. The following measurements use
the [native histories](pilot_summary.csv) for reversal, velocity and
energy, and the 0.5 ms animation samples for peak tray displacement.

| Pilot | Full error | First reversal, ms | Final VZ, m/s | Tray dent, mm | Final module IE left / right, J |
|---|---:|---:|---:|---:|---:|
| Low | 1.137% | 3.149 | +2.314 | 15.59 | 21.13 / 0.09 |
| Mid | 3.600% | 2.318 | +3.050 | 14.43 | 10.29 / 10.24 |
| High | 0.800% | 2.412 | +3.047 | 16.74 | 0.73 / 29.44 |

The ±15 mm strikes predominantly loaded the nearer module. In the
[central strike](../reports/figures/E09_battery_underbody_pilot.png)
both modules moved about 2.27 mm and the two cross members absorbed
13.77 and 13.71 J. The [sampled gaps](../reports/figures/pilot_contact_sequence.png)
first closed between the tray and the nearer module at 2.0, 2.0 and
1.5 ms. Both modules came into contact in each pilot. The largest
sampled tray-to-module penalty overlap was 0.262 mm during the low
impact. No sampled midsurfaces crossed, no physical shells were lost
and weld lengths changed by less than 0.0001 mm. The model represents
module envelopes only. The shared interface cannot isolate pair forces.

All Engines terminated normally, with zero global hourglass energy,
no reported negative volumes and time-step ratios below 1.21. Each of
the [three conversions](pilot_zarr_summary.csv) retained 13 frames with
zero maximum difference on the sampled VTK fields. These pilots qualify
the revised corners only. The full E09 plan still requires native QC.

The six old stores, 14 batch run directories and nine prior pilot
directories are preserved under the dated [archive paths](BATCH.md#initial-contact-clearance).
All 168 E09 plan rows remain eligible. The [E02 and history notes](CHANGELOG_chunk1.md)
cover the other targeted reruns.

## 2026-12-15 · Chunk 3b stop-window recheck

The [new QC rule](BATCH.md#energy-check-at-impactor-stop) changed **zero
of the 30 current pilot verdicts** on the pre-change decks. All passed on
their full records, including the former E10 midpoint which had no reversal.
The three extra 42 kg E10 controls also passed in full. All four archived
E06 and E09 energy rejections still fail. These native measurements use
the Engine and history clocks together.

| Archived attempt, by timestamp | First stop, ms | Full error | Through stop + 0.5 ms |
|---|---:|---:|---:|
| E06 high 19:00:01 | 8.703 | 20.90% | 17.40% |
| E09 mid 18:59:39 | 1.571 | 8.71% | 8.71% |
| E09 mid 19:01:17 | 1.239 | 6.80% | 6.80% |
| E09 mid 19:03:10 | 1.533 | 5.81% | 5.81% |

The earlier [E01 batch rejection](CHANGELOG_chunk1.md) did change status.
We retained the existing E01–E09 solver horizons because shortening them
could discard clean rebound or miss a late stop.

## 2026-12-15 · Chunk 3b E10 barrier and rear mounts

The former 330 × 80 mm wall covered only ±40 mm in Y. The old midpoint
bumper reached about −150 mm while the rail feet moved about −3 mm on
average. The dash could bend inside its perimeter and let both rails
pitch together. The new **450 × 450 mm** wall spans ±225 mm in X and Y
with 5 mm shells. The [guided rigid tool](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/mat_020_rigid_lsdyna_r.htm)
still moves freely along Z. Density is recomputed from the meshed area
and the requested mass. The smooth interface and all 64 welds remain.

Two 40 mm square [fixed rings](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/boundary_spc_lsdyna_r.htm)
on the dash support the rear rail rims in addition to the original dash
perimeter. Eight welds per foot lie 5 mm inside each ring, with no weld
node fixed directly. This idealizes a stiff mounting structure and reduces
dash compliance. The 36.05 ms horizon allows four extra milliseconds for
late stops. Each deck has 15,026 input nodes and 14,764 shells. Load and
gauge ranges, plan rows and run IDs are unchanged. The previous barrier
attempts are in timestamped siblings of the `E10_rail_*` pilot directories.

### Revised pilot results

All three passed full-run QC. Each Engine terminated normally with zero
global hourglass energy, no negative volume and no lost deformable shells.
Starter reported zero errors, matched all 64 weld pairs and issued only
the expected rigid LAW1 integration warning (1084). The largest sampled
change in weld length was below 0.001 mm. The midpoint reversed between
−0.01131 m/s at 27.90009 ms and +0.00221 m/s at 27.95009 ms.

| Pilot | Stop, ms | Final VZ, m/s | Energy error | Δt ratio | Wall travel, mm | Runtime, s |
|---|---:|---:|---:|---:|---:|---:|
| Low | 16.609 | +1.222 | 1.40% | 2.45 | 103.71 | 341.4 |
| Mid | 27.942 | +0.597 | 2.80% | 2.54 | 157.47 | 767.7 |
| High | 19.925 | +0.760 | 1.70% | 2.05 | 158.48 | 717.1 |

The following values are **maximum / mean** dimensionless effective
plastic strain at the final frame, using the middle integration point
of every shell in each rail. Local peaks above 0.60 extend beyond the
illustrative DP590 curve and should be interpreted qualitatively.

| Pilot | Left rail, part 6 | Right rail, part 7 | Peak shortening L/R, mm | Minimum X/Y edge margins, mm |
|---|---:|---:|---:|---:|
| Low | 0.05715 / 0.00756 | 0.07682 / 0.01192 | 2.2 / 3.2 | 72.0 / 195.3 |
| Mid | 0.79943 / 0.06972 | 0.86561 / 0.06716 | 52.4 / 52.4 | 73.2 / 129.9 |
| High | 0.85284 / 0.15379 | 0.75583 / 0.15353 | 61.6 / 62.5 | 73.7 / 155.0 |

The 200 restrained nodes had zero displacement in all three cases.
The entire bumper stayed within the wall in all 74 frames per case.
The [verified conversions](pilot_zarr_summary.csv) have no
`bumper_outside_wall_y` tag. Vertical translation of the bumper centroid
peaked at 2.7, 78.4 and 40.8 mm in magnitude. The rear rail faces moved
less than 0.027 mm in mean Y throughout. The largest absolute mean Y
motions at the rail heads were 0.4, 47.3 and 23.9 mm. The boxes shortened
by 2 mm before the rails in every case. The [midpoint section through
the left rail](../reports/figures/E10_simple_front_end_pilot.png) shows
substantial pitch and folding ahead of the restrained feet. This is
consistent with local collapse in the simplified assembly. A complete
vehicle's vertical motion cannot be inferred from these supports.

## 2026-12-15 · Superseded E10 higher-mass pilots for chunk 3

**All three new pilots passed numerical QC. Both front rails yielded in
each pilot.** The full-width wall has a finite height, and the bumper
eventually moved below its lower edge in every new pilot. The results
describe this particular barrier and the subsequent redistribution of load.

These pilots used **120–190 kg at 35–56 km/h**, with a 32.05 ms end
time. Original 42 kg decks and outputs remain in `pilot/E10_low`,
`pilot/E10_mid` and `pilot/E10_high`, tagged `e10_lowmass` in the run
metadata and [pilot summary](pilot_summary.csv). The new directories use
`E10_rail_low`, `E10_rail_mid` and `E10_rail_high`. No pilots enter the
[batch plan](batch_plan.csv).

### Energy estimate

The nominal 42 kg pilot put 1.62 kJ into the two boxes over about 25.5 mm
of shortening and 1.65 kJ into the rest of the assembly. Extrapolating
box work to 60–70 mm and allowing for bumper, cross member and dash
deformation gives roughly 6–8 kJ ahead of substantial rail work. The
50 mm E01 mid tube averaged 71 kN on its plateau. Using 60–80 kN as an
approximate per-rail force for the 40 mm rails, two rails working
through 20–40 mm of useful shortening require another 2.4–6.4 kJ.
These are sizing estimates. The nominal 155 kg impact at 45.5 km/h
supplies 12.38 kJ. The longer recording window allows for deceleration
over the increased travel. Wall geometry, welds, material law and the
original ±20% gauge ranges are unchanged.

| Pilot | kg | km/h | Initial KE, kJ | Max energy error | Δt ratio | Final VZ, m/s | Wall s | QC |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Low | 120 | 35 | 5.671 | 1.20% | 2.14 | +0.366 | 221.8 | Pass |
| Mid | 155 | 45.5 | 12.380 | 1.85% | 2.15 | −0.795 | 517.1 | Pass |
| High | 190 | 56 | 22.988 | 3.80% | 2.07 | +1.897 | 524.0 | Pass |

All three Engines terminated normally with zero global hourglass energy,
no reported negative volume and no lost deformable shells. All 64 welds
per case matched the resolved Starter nodes. The final history sample at
mid still shows downward travel with 50 J of kinetic energy (0.40% of
initial KE). Low and high rebounded. The pilots used four threads apiece,
at most two concurrent jobs and a process-local RAM threshold of 0.55 GiB.
Cached E10 Starter and Engine memory reports were 244 MB and 86 MB.
The runner default remains 1.0 GiB.

### Final effective plastic strain

Each cell gives **maximum / arithmetic mean** over all physical shells
of the part at the final animation sample, including zero-strain shells.
The dimensionless field is [middle integration point EPSP](https://help.altair.com/hwsolvers/rad/topics/solvers/rad/faq_rad_post_processing_r.htm).
Peaks above the illustrative curve's last point (0.60) have limited
quantitative meaning. No failure law was fitted.

| Part | Low | Mid | High |
|---|---:|---:|---:|
| Bumper | 0.13129 / 0.01040 | 0.13968 / 0.01264 | 0.23187 / 0.01929 |
| Rigid wall | 0 / 0 | 0 / 0 | 0 / 0 |
| Left box | 0.92804 / 0.14481 | 0.92821 / 0.17751 | 0.84467 / 0.20944 |
| Right box | 0.79428 / 0.14242 | 0.82438 / 0.17192 | 0.75372 / 0.20870 |
| Cross member | 0.18620 / 0.01794 | 0.18132 / 0.01523 | 0.21305 / 0.02055 |
| Left rail | 0.29315 / 0.01097 | 0.50721 / 0.06293 | 1.02709 / 0.11028 |
| Right rail | 0.30110 / 0.01088 | 0.49056 / 0.06425 | 1.02381 / 0.10765 |
| Dash | 0.20219 / 0.03303 | 0.38024 / 0.05361 | 0.50987 / 0.09252 |

Peak left/right rail shortening was 19.0/19.0, 49.4/48.6 and 53.2/52.9 mm.
The two rails together retained 0.473, 4.089 and 8.686 kJ of internal
energy. At mid, 542/800 left and 550/800 right rail shells exceeded 0.01
EPSP. At high the counts were 727 and 724. The old midpoint had mean
rail EPSP of 0.00033 and 0.00034 and less than 2 mm axial shortening.

The rails crossed 2 mm shortening by 14.5, 10.5 and 8.5 ms. The first
sample with the entire bumper outside the wall's Y extent (−40 to +40 mm)
occurred later, at 16.5, 12.0 and 10.0 ms respectively. The converter
records `bumper_exit_ms` and tags these runs `bumper_outside_wall_y` for
filtering separately from QC. High reached 235.6 mm wall travel and a
late 831 kN total wall reaction at 23.90 ms during deep compaction.
The shared contact interface cannot isolate the contribution of the rails.
A taller barrier would need its own validation.

All [33 pilot conversions](pilot_zarr_summary.csv) passed the array,
clock and VTK round-trip checks. See the [batch guide](BATCH.md).

## 2026-12-15 · Original chunk 2 review with 42 kg E10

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
