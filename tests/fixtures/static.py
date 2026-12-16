"""Synthetic, conforming C3D10 solids with a shared interface between parts."""
import json
from pathlib import Path

import numpy as np
import zarr


def static_root(root: Path, example="E8_chip_package_warpage", train=10, test=2) -> Path:
    folder = root / example
    folder.mkdir(parents=True)
    xyz = [np.array(point, dtype=np.float32) for point in (
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1), (0, -1, 0),
    )]
    midpoints, tets = {}, []
    for corners in ((0, 1, 2, 3), (0, 2, 1, 4), (0, 1, 3, 5)):
        tet = list(corners)
        for a, b in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)):
            i, j = sorted((corners[a], corners[b]))
            if (i, j) not in midpoints:
                midpoints[i, j] = len(xyz)
                xyz.append((xyz[i] + xyz[j]) / 2)
            tet.append(midpoints[i, j])
        tets.append(tet)
    entries = []
    for i in range(train + test):
        run_id = f"run_{i:03}"
        entries.append(dict(run_id=run_id))
        group = zarr.open_group(folder / f"{run_id}.zarr", mode="w", zarr_format=3)
        group.attrs.update(split="train" if i < train else "test", qoi=dict(node_id=1, component=2))
        scale = 1 + 0.05 * i if i < train else 3 + i
        group.create_group("params").attrs.update(
            thickness=scale, modulus=200, cte=0.00001 * scale, pressure=scale / 2,
            length=1 + scale, width=1.2 * scale,
        )
        mesh = group.create_group("mesh")
        coords = np.asarray(xyz) * np.array([1, 1, scale], dtype=np.float32)
        mesh.create_array("coords", data=coords)
        mesh.create_array("tets", data=np.array(tets, dtype=np.int32))
        mesh.create_array("elem_part", data=np.array([1, 1, 2], dtype=np.int32))
        group.create_array("time", data=np.array([0], dtype=np.float32))
        values = (coords + np.array([1, 2, 3], dtype=np.float32)) * (0.001 * scale)
        group.create_group("fields").create_array("displacement", data=values[None])
    (folder / "index.json").write_text(json.dumps(dict(runs=entries)), encoding="utf-8")
    return root
