"""Export one study Zarr to NVIDIA's PhysicsNeMo crash recipe Zarr format.

The recipe's readers.zarr_reader.Reader discovers one *.zarr per run in
the supplied directory. Use a separate output directory for each split.
See load_zarr_store and process_zarr_data in
https://github.com/NVIDIA/physicsnemo/blob/main/examples/structural_mechanics/crash/readers/zarr_reader.py

mesh_pos[T,N,3] holds absolute positions in mm. edges[E,2] contains each
undirected shell side and weld once, with zero-based node indices. thickness[N]
is the mean incident shell gauge in mm. The reader interprets other arrays
as node features, so time_ms is an attribute. Element fields and histories
remain in the study store. For fixed dt=0.0005 s use the regular 0.5 ms
samples only. Some runs include an extra terminal frame about 0.05 ms
after the last regular sample. Check time_ms when choosing num_steps.

The upstream Zarr reader returns three lists. For versions of CrashBaseDataset
that also unpack global features, append a fourth list of empty dicts, one
per run, when calling that reader without global features.

From the project root run
    python -m crashbench.data.physicsnemo_export data/E04_plate_ball_impact/E04_0001.zarr data/physicsnemo/train/E04_0001.zarr
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import numpy as np
from numcodecs import Zstd
import zarr


def _graph(source, nodes):
    shells = source["mesh/shells"][:]
    welds = source["connectors/pairs"][:]
    gauge = source["mesh/thickness"][:]
    if gauge.ndim != 1 or shells.shape != (len(gauge), 4) or not len(shells):
        raise ValueError("Expected one thickness per quadrilateral shell")
    if not np.isfinite(gauge).all() or (gauge <= 0).any():
        raise ValueError("Shell gauges must be positive and finite")
    sides = np.stack((shells, np.roll(shells, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges = np.concatenate((sides, welds))
    if edges.min() < 0 or edges.max() >= nodes:
        raise ValueError("Shell or connector references a missing node")
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)

    counts = np.bincount(shells.ravel(), minlength=nodes)
    if not counts.all():
        raise ValueError("Cannot assign thickness to a node without incident shells")
    totals = np.bincount(shells.ravel(), weights=np.repeat(gauge, 4))
    return edges, (totals / counts).astype(np.float32)


def export(source_zarr: Path, target_zarr: Path) -> Path:
    """Write a new recipe store from one verified study store."""
    source_path = Path(source_zarr).resolve()
    target = Path(target_zarr).resolve()
    if target.exists():
        raise FileExistsError(target)
    if target.suffix != ".zarr" or source_path in target.parents:
        raise ValueError("Use a separate .zarr output path outside the source store")

    source = zarr.open_group(source_path, mode="r")
    coords = source["mesh/coords"][:]
    times = source["time"][:]
    displacement = source["fields/displacement"]
    if coords.shape != (len(coords), 3) or displacement.shape != (len(times), *coords.shape):
        raise ValueError("Inconsistent coordinates, displacement or time dimensions")
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Expected finite, strictly increasing times")
    edges, thickness = _graph(source, len(coords))

    # Never let the recipe discover an incomplete run after an interruption.
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        staging = Path(folder) / "store"
        out = zarr.open_group(staging, mode="w-", zarr_format=2)
        out.attrs["time_ms"] = times.tolist()
        out.create_array("edges", data=edges, compressor=Zstd())
        out.create_array("thickness", data=thickness, compressor=Zstd())
        positions = out.create_array("mesh_pos", shape=displacement.shape, dtype="f4",
                                     chunks=(1, *coords.shape), compressor=Zstd())
        for i in range(len(times)):
            pos = coords + displacement[i]
            if not np.isfinite(pos).all():
                raise ValueError(f"Nonfinite position in frame {i}")
            positions[i] = pos
        staging.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert one study Zarr for the PhysicsNeMo crash reader.")
    parser.add_argument("source_zarr", type=Path)
    parser.add_argument("target_zarr", type=Path, help="New <recipe split directory>/<run_id>.zarr")
    args = parser.parse_args()
    print(export(args.source_zarr, args.target_zarr))
