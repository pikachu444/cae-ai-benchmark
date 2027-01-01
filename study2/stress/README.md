# Study 2 crash designs with stress and plastic strain

The first solves of examples 01 (side member) and 02 (bumper) saved displacement and contact
force only. `solve.py` solves the same 120 keyword decks again with OpenCourant and adds stress
output. Geometry, material, load, contact and end time are untouched; only the engine file changes.

| Added request | Use |
|---|---|
| `/H3D/SHELL/TENS/STRESS/NPT=ALL` | stress history of the five layers, stored as von Mises |
| `/H3D/SHELL/EPSP/NPT=ALL` | plastic strain history of the five layers |
| `/H3D/SHELL/VONM/TMAX` | maximum over all cycles of the thickness-averaged von Mises stress |
| `/H3D/SHELL/TENS/STRESS/TMAX`, `/H3D/SHELL/TENS/STRAIN/TMAX` | extreme stress and strain tensors |

**TMAX order.** The requests must be in the engine file before the starter runs, because they go
into the restart file. The starter then overwrites the engine file, so it is written twice.
Requests added only after the starter give zeros without an error; `solve.py` rejects zeros.

**Surface maximum.** The solver has no TMAX for single layers, and `VONM/TMAX` is a thickness
average that misses bending stress at the surfaces. `von_mises_tmax` is therefore built per layer:
a layer that has yielded was last on its yield surface at its final plastic strain, so its maximum
is the flow stress of that strain (the largest excess over the flow curve is recorded as
`above_flow_curve_GPa`). Layers below yield use the 0.5 ms frames. Plastic strain never decreases,
so its last value is its maximum. The solver offers no `EPSP/TMAX`.

**Data in `KEY.npz`** (mm, ms, kN, GPa; nodes and elements in deck order)

| Array | Shape |
|---|---|
| `time`, `displacement` | T, T x nodes x 3 |
| `von_mises`, `plastic_strain` | T x elements x 5 layers |
| `displacement_tmax`, `contact_force_tmax` | nodes x 3 |
| `von_mises_tmax`, `plastic_strain_tmax` | elements x 5 |
| `von_mises_membrane_tmax`, `max_stress`, `min_stress`, `max_strain`, `min_strain` | elements |
| `impactor` | time, displacement, velocity, acceleration every 0.05 ms |

The impactor (part 2) is rigid: its plastic strain is zero and its stress has no meaning.

```
export OPENCOURANT=/path/to/OpenCourant        # Linux build with the h3d libraries
python solve.py DECKS OUTPUT --jobs 4          # resumes where it stopped
python compare.py OUTPUT REFERENCE table.csv   # quality checks and displacement against the first solves
```

`reduce.py RESULTS BUNDLE.tar` writes the 80 training and validation designs in the definition of
study 1: stress is the larger value of the two outermost integration points, plastic strain is the
middle point. It refuses files that differ from `quality.csv` and never reads a test design.

The decks come from `src/geometry.py` and `src/drive_specs.py`. The quality rules are those of
`src/pc_val10.py`: normal termination, no negative volume, energy error below 5 %, hourglass energy
below 10 %, time-step drop below 10, no added mass, and the impactor separated for at least 1 ms.

## Result of 29 December 2026

`quality.csv` lists all 120 designs (64 training, 16 validation, 40 test) with the SHA-256 of the deck
and of the result file. Responses of the test designs are left out.
The same checks are in
`conf/quality.csv` under the purpose `stress`; the records of the first solves keep the purpose `data`.

| | 01 side member | 02 bumper |
|---|---|---|
| Designs that passed every check | 60 of 60 | 60 of 60 |
| Largest energy error | 1.1 % | 1.4 % |
| Largest hourglass energy (all, sum over parts) | 0, 0.05 % | 0, 0.10 % |
| Largest time-step drop | 1.51 | 1.04 |
| Displacement against the first solve, largest relative L2 difference | 1.04 % | 0.20 % |
| Same, largest distance of one node | 1.85 mm | 0.42 mm |
| Mean solve time, four at a time on four cores | 6.4 min | 8.0 min |

The displacement difference comes from the machine (Windows, two threads against Linux, one thread):
on one machine the original and the new engine file agree within 0.006 mm in the two pilot designs.

The deck material has no fracture and its flow curve is tabulated up to a plastic strain of 0.6.
Peak plastic strain reaches 1.0 in example 01, so the highest stresses lie on the extrapolated part.
