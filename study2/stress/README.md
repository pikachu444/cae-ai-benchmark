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

The decks come from `src/geometry.py` and `src/drive_specs.py`. The quality rules are those of
`src/pc_val10.py`: normal termination, no negative volume, energy error below 5 %, hourglass energy
below 10 %, time-step drop below 10, no added mass, and the impactor separated for at least 1 ms.
