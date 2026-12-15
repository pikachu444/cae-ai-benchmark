"""Small synthetic Zarr runs. E01 is a split selector here, not a tube simulation."""

import csv
import json
from pathlib import Path

import numpy as np
import zarr


ROOT = Path(__file__).parent
EXAMPLE = "E01_square_tube_axial"


def _write_run(split: str, nx: int, scale: float) -> dict:
    run_id = f"synthetic_{split}"
    # Exercise native Zarr 3 and the v2 stores written by Step 1 via zarr 3.
    version = 3 if split == "train" else 2
    group = zarr.open_group(ROOT / EXAMPLE / f"{run_id}.zarr", mode="w", zarr_format=version)
    group.attrs.update(node_index_base=0, example=EXAMPLE, run_id=run_id, split=split,
                       units="mm ms kg kN",
                       parts=[dict(id=pid, material="DP590", rigid=False) for pid in (1, 3)])
    params = dict(material="DP590", velocity=8.0 * scale, mass=60.0, angle=5.0,
                  friction=0.2, barrier_distance=0.5, thickness=1.2, offset=0.0)
    group.create_group("params").attrs.update(
        dict(**params, solver="synthetic", version="1", wall_time=0.0)
    )

    # Two parallel sheets with distinct part IDs, joined at two interior nodes.
    ny = 11
    sheet = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
    y, x = np.indices(sheet.shape, dtype=np.float32)
    xyz = np.stack([4 * x, 4 * y, np.zeros_like(x)], axis=-1).reshape(-1, 3)
    coords = np.concatenate([xyz, xyz + np.array([0, 0, 2], dtype=np.float32)])
    first = sheet[:-1, :-1].ravel()
    quads = np.stack([first, first + 1, first + nx + 1, first + nx], axis=1)
    shells = np.concatenate([quads, quads + sheet.size])
    mesh = group.create_group("mesh")
    mesh.create_array("coords", data=coords)
    mesh.create_array("shells", data=shells)
    mesh.create_array("part_id", data=np.repeat(np.array([1, 3], np.int32), len(quads)))
    mesh.create_array("node_part", data=np.repeat(np.array([1, 3], np.int32), sheet.size))
    mesh.create_array("thickness", data=np.repeat(np.array([1.2, 1.6], np.float32), len(quads)))
    if split == "train":
        mesh.create_array("material_id", data=np.ones(len(shells), dtype=np.int32))
    ends = sheet[[2, -3], [2, -3]]
    connectors = group.create_group("connectors")
    connectors.create_array("pairs", data=np.column_stack([ends, ends + sheet.size]))
    connectors.create_array("parts", data=np.array([[1, 3], [1, 3]], dtype=np.int32))

    times = np.array([0, 0.45, 1.02, 1.53, 2.0], dtype=np.float32)
    group.create_array("time", data=times)
    x, y, z = coords.T
    shape = np.column_stack([0.01 * x, -0.02 * y, -2 - 0.001 * x * y - 0.1 * z])
    response = scale * times[:, None]
    magnitude = -shape[shells, 2].mean(axis=1)
    fields = group.create_group("fields")
    for name, values in {
        "displacement": response[:, :, None] * shape,
        "von_mises": 0.08 * response * magnitude,
        "plastic_strain": 0.01 * np.maximum(response * magnitude - 1, 0),
    }.items():
        fields.create_array(name, data=values.astype(np.float32), chunks=(1, *values.shape[1:]))

    history = group.create_group("history")
    clock = np.linspace(0, times[-1], 41, dtype=np.float32)
    speed = params["velocity"] * (1 - clock / times[-1])
    kinetic = 0.5 * params["mass"] * speed**2
    internal = kinetic[0] - kinetic
    for name, values in {
        "time": clock,
        "impactor_force": np.full_like(clock, params["mass"] * params["velocity"] / times[-1]),
        "impactor_velocity": -speed,
        "internal_energy": internal,
        "kinetic_energy": kinetic,
        "hourglass_energy": np.zeros_like(clock),
    }.items():
        history.create_array(name, data=values.astype(np.float32))
    return dict(run_id=run_id, example=EXAMPLE, split=split, tags="synthetic",
                params=json.dumps(params), nodes=len(coords), elements=len(shells),
                wall_time=0.0, termination="normal", hg_ratio=0.0, energy_error=0.0,
                negative_volume=False, dt_drop=1.0, passed=True)


def fixture_index() -> Path:
    """Materialize both runs once. A different validation scale exposes split leakage."""
    index = ROOT / "index.csv"
    if not index.exists() or not all(
        (ROOT / EXAMPLE / f"synthetic_{split}.zarr" / marker).is_file()
        for split, marker in (("train", "zarr.json"), ("val", ".zgroup"))
    ):
        rows = [_write_run("train", 13, 1.0), _write_run("val", 14, 3.0)]
        with index.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return index
