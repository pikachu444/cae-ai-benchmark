# Run stores

Keep `data/index.csv` beside the example directories. A batch store is `data/<example>/<run_id>.zarr/`. `open_run` opens read-only; `CrashDataset` exposes `Run`, `Mesh` and `Sample` views. The writer emits Zarr format 2 with Blosc/Zstd. The reader also accepts compatible format 3 stores.

Let N be nodes, E shells, W welds, F animation frames and H history samples. Physical arrays are float32. Tool geometry is included.

| Path | Shape | Meaning |
| --- | --- | --- |
| `mesh/coords` | N × 3 | undeformed coordinates, mm |
| `mesh/shells` | E × 4 | zero-based node rows in corner order |
| `mesh/part_id`, `mesh/node_part` | E, N | deck part numbers |
| `mesh/thickness` | E | shell gauge, mm |
| `connectors/pairs`, `connectors/parts` | W × 2 each | node rows and corresponding part numbers |
| `time` | F | animation time, ms |
| `fields/displacement` | F × N × 3 | nodal displacement, mm |
| `fields/von_mises` | F × E | larger upper/lower stress, GPa |
| `fields/plastic_strain` | F × E | middle integration point, dimensionless |
| `history/time` | H | history time, ms |
| `history/impactor_force`, `history/impactor_velocity` | H each | signed z force (kN) and velocity (m/s) |
| `history/internal_energy`, `history/kinetic_energy`, `history/hourglass_energy` | H each | energies, J |

Root attributes include identity, parts, split, tags and QC diagnostics. Attributes on `params` include physical inputs and solver provenance. Only the fixed input allowlist enters the global feature vector. Fit normalization on training runs only.

Animation and history clocks are independent (nominally 0.5 and 0.05 ms). Read their stored values. Under `stop-v1`, a passing window with full energy error ≥ 0.05 sets `truncated_at_stop`; both clocks are then capped at `qc_window_end` (stop plus one animation interval, bounded by the run). A passing full trajectory can extend past that window. Older stores may lack these diagnostics.

`verify` compares the store with native output. Batch publishes `.verified` only after verification; do not synthesize markers. `python -m crashbench.data.physicsnemo_export SOURCE TARGET` creates a separate flat recipe export, not another indexed study run.
