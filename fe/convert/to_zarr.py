"""Convert one OpenCourant run and check the stored arrays against its native output.

    python fe/convert/to_zarr.py RUN_DIRECTORY NEW_STORE.zarr

Rows follow deck IDs starting at 1. Shell connectivity and connector pairs are
zero-based indices into coords. Part IDs stay native. Physical rigid shells
are included, unlike the solver's extra primary nodes and display links.

Use the global Displacement vector in mm. VTK points are already deformed
and independently rounded. The deck requests /ANIM/ELEM/EPSP (middle shell
integration point) and only the upper and lower stress tensors. Store the
larger of the two von Mises equivalents in GPa.
See the Radioss post-processing FAQ and /ANIM/SHELL/TENS reference.
https://help.altair.com/hwsolvers/rad/topics/solvers/rad/faq_rad_post_processing_r.htm
https://help.altair.com/hwsolvers/rad/topics/solvers/rad/anim_shell_tens_engine_r.htm

Clocks are in ms. Histories keep the +Z sign convention in history.csv,
with force in kN, velocity in m/s and energy in J.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from numcodecs import Blosc
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import VTK_QUAD
from vtkmodules.vtkIOLegacy import vtkUnstructuredGridReader
import zarr

if __package__:
    from .history import animation_time
    from .qc import WALL_FIELDS, WINDOW_FIELDS, evaluate
else:
    from history import animation_time
    from qc import WALL_FIELDS, WINDOW_FIELDS, evaluate


HISTORY = {
    "time": "time_ms",
    "impactor_force": "impactor_force_z_kN",
    "impactor_velocity": "impactor_velocity_z_m_s",
    "internal_energy": "internal_J",
    "kinetic_energy": "kinetic_J",
    "hourglass_energy": "hourglass_J",
}


def _inputs(run_dir):
    deck, = run_dir.glob("*.k")
    meta = json.loads(deck.with_suffix(".json").read_text(encoding="utf-8"))
    timing = json.loads((run_dir / "timing.json").read_text(encoding="utf-8"))
    paths = sorted(run_dir.glob(f"{deck.stem}A[0-9][0-9][0-9].vtk"))
    if meta["run_id"] != deck.stem or len(paths) != timing["vtk_files"] or any(
            p.name != f"{deck.stem}A{i:03d}.vtk" for i, p in enumerate(paths, 1)):
        raise ValueError(f"Inconsistent run ID or missing VTK files in {run_dir}")
    # Historical pilots used the 20261011 distribution pinned in run_opencourant.ps1.
    params = dict(meta["params"], solver="OpenCourant", version=timing.get("version", "20261011"),
                  wall_time_s=timing["total_s"])
    if not np.isfinite(params["wall_time_s"]) or not paths:
        raise ValueError(f"Missing timing or animation data in {run_dir}")
    return meta, params, paths


def _check_clock(times, step, end, *, animation):
    # The Engine can emit one extra animation at termination, between regular
    # samples. TH output can instead stop one interval before termination.
    expected = np.arange(int(end / step + 1e-6) + 1) * step
    if animation and len(times) == len(expected) + 1:
        expected = np.append(expected, end)
    if not animation and len(times) == len(expected) - 1:
        expected = expected[:-1]
    if (times.shape != expected.shape or not np.all(np.diff(times) > 0)
            or not np.allclose(times, expected, rtol=0, atol=0.005)):
        raise ValueError(f"Invalid {'animation' if animation else 'history'} time samples")


def _samples(run_dir, meta, paths, qc):
    """Validate both source clocks before taking their independent inclusive prefixes."""
    times = np.array([animation_time(path) for path in paths])
    end = meta["params"]["end_time"]
    _check_clock(times, meta["animation_ms"], end, animation=True)
    rows = np.genfromtxt(run_dir / "history.csv", delimiter=",", names=True,
                         dtype=np.float64, ndmin=1, encoding="utf-8")
    _check_clock(rows["time_ms"], meta["history_ms"], end, animation=False)
    cutoff = qc.get("t_ke_1pct")
    if qc.get("truncated_at_stop"):
        cutoff = min(qc["qc_window_end"], cutoff if cutoff is not None else end)
    if cutoff is not None:
        count = np.searchsorted(times, cutoff, side="right")
        paths, times = paths[:count], times[:count]
        rows = rows[rows["time_ms"] <= cutoff]
        if len(paths) < 2 or len(rows) < 2:
            raise ValueError("Stop window contains too few samples")
    history = {f"history/{key}": rows[col].astype(np.float32) for key, col in HISTORY.items()}
    return paths, times.astype(np.float32), history


def _native_qc(run_dir, meta):
    # Keep VTK-only imports usable. Native runs must pass the same gate as batch.
    if any(run_dir.glob("*_0001.out")) or any(run_dir.glob("*T01.csv")):
        return evaluate(run_dir, meta)
    return {}


def _von_mises(tensor):
    xx, xy, xz, _, yy, yz, _, _, zz = tensor.astype(np.float64).T
    normal = ((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2) / 2
    return np.sqrt(normal + 3 * (xy**2 + xz**2 + yz**2)).astype(np.float32)


def _frame(path, meta):
    reader = vtkUnstructuredGridReader()
    events = []
    for event in ("ErrorEvent", "WarningEvent"):
        reader.AddObserver(event, lambda obj, name: events.append(name))
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.ReadAllVectorsOn()
    reader.ReadAllTensorsOn()
    reader.Update()
    if events or reader.GetErrorCode():
        raise ValueError(f"VTK could not read {path.name} cleanly")
    grid = reader.GetOutput()

    def array(data, name):
        value = data.GetArray(name)
        if value is None:
            raise ValueError(f"Missing {name} in {path.name}")
        return vtk_to_numpy(value)

    points, cells = grid.GetPointData(), grid.GetCellData()
    nid, eid = array(points, "NODE_ID"), array(cells, "ELEMENT_ID")
    n, e = meta["nodes"], meta["elements"]
    nodes = np.flatnonzero((nid > 0) & (nid <= n))
    nodes = nodes[np.argsort(nid[nodes])]
    quads = np.flatnonzero((eid > 0) & (vtk_to_numpy(grid.GetCellTypes()) == VTK_QUAD))
    quads = quads[np.argsort(eid[quads])]
    if (not np.array_equal(nid[nodes], np.arange(1, n + 1))
            or not np.array_equal(eid[quads], np.arange(1, e + 1))):
        raise ValueError(f"Missing or duplicate physical IDs in {path.name}")
    parts = array(cells, "PART_ID")[quads]
    if not np.array_equal(parts, meta["part_id"]):
        raise ValueError(f"Shell part IDs differ from metadata in {path.name}")
    # Rigid shells have status 0 even at t=0. Only check deformable shells.
    rigid = [part["id"] for part in meta["parts"] if part["rigid"]]
    if np.any(array(cells, "EROSION_STATUS")[quads[~np.isin(parts, rigid)]] != 1):
        raise ValueError(f"Inactive deformable shell in {path.name}")
    topology = grid.GetCells()
    offsets = vtk_to_numpy(topology.GetOffsetsArray())[quads]
    indices = vtk_to_numpy(topology.GetConnectivityArray())[offsets[:, None] + np.arange(4)]
    shells = nid[indices].astype(np.int32) - 1
    xyz = vtk_to_numpy(grid.GetPoints().GetData())[nodes]
    time = np.float32(array(grid.GetFieldData(), "TIME").item())
    fields = {
        "displacement": array(points, "Displacement")[nodes],
        "plastic_strain": array(cells, "2DELEM_Plastic_Strain")[quads],
        "von_mises": np.maximum(
            _von_mises(array(cells, "2DELEM_Stress_(upper)")[quads]),
            _von_mises(array(cells, "2DELEM_Stress_(lower)")[quads])),
    }
    return time, xyz, shells, fields


def _mesh(meta, xyz, shells):
    n, e = meta["nodes"], meta["elements"]
    part = np.asarray(meta["part_id"], np.int32)
    thickness = np.asarray(meta["thickness"], np.float32)
    if (xyz.shape != (n, 3) or shells.shape != (e, 4) or thickness.shape != (e,)
            or np.any(thickness <= 0) or np.any((shells < 0) | (shells >= n))):
        raise ValueError("Invalid mesh dimensions, connectivity or gauge")
    node_part = np.zeros(n, np.int32)
    node_part[shells] = part[:, None]
    if np.any(node_part == 0) or np.any(node_part[shells] != part[:, None]):
        raise ValueError("Unassigned node or ambiguous part membership")

    def joints(key):
        return np.asarray([w[key] for w in meta["connectors"]], np.int32).reshape(-1, 2)

    pairs, parts = joints("nodes") - 1, joints("parts")
    if np.any((pairs < 0) | (pairs >= n)) or not np.array_equal(node_part[pairs], parts):
        raise ValueError("Connector endpoints disagree with mesh parts")
    return {"mesh/coords": xyz, "mesh/shells": shells, "mesh/part_id": part,
            "mesh/thickness": thickness, "mesh/node_part": node_part,
            "connectors/pairs": pairs, "connectors/parts": parts}


def _field_shapes(meta, frames):
    return {"displacement": (frames, meta["nodes"], 3),
            "von_mises": (frames, meta["elements"]),
            "plastic_strain": (frames, meta["elements"])}


def _check_geometry(path, mesh, xyz, shells, displacement):
    if not np.array_equal(shells, mesh["mesh/shells"]):
        raise ValueError(f"Changed shell connectivity in {path.name}")
    # The ASCII converter prints points and vectors to six significant digits.
    if not np.allclose(mesh["mesh/coords"] + displacement, xyz, rtol=0, atol=0.002):
        raise ValueError(f"Coordinates disagree with displacement in {path.name}")


def bumper_exit_ms(times, coords, node_part, displacement):
    """First E10 sample with no overlap of the bumper and wall midsurfaces along Y."""
    bumper = node_part == 1
    tool = node_part == 2
    # The guided wall can translate only in Z. Its height is constant.
    y = coords[bumper, 1] + displacement[:, bumper, 1]
    wall = coords[tool, 1]
    clear = (y.max(axis=1) < wall.min()) | (y.min(axis=1) > wall.max())
    return float(times[clear][0]) if clear.any() else None


def convert(run_dir, zarr_path, *, split="", tags="", qc=None):
    """Create a new store. Leave verification and the resume marker to the caller."""
    run_dir, zarr_path = Path(run_dir), Path(zarr_path)
    meta, params, paths = _inputs(run_dir)
    if qc is None:
        qc = _native_qc(run_dir, meta)
    if qc.get("passed") is False:
        raise ValueError(f"Failed QC: {qc.get('reason', '')}")
    paths, times, arrays = _samples(run_dir, meta, paths, qc)
    fields = {name: np.empty(shape, np.float32)
              for name, shape in _field_shapes(meta, len(paths)).items()}
    for i, path in enumerate(paths):
        time, xyz, shells, frame = _frame(path, meta)
        if time != times[i]:
            raise ValueError(f"Time mismatch at {path.name}")
        if i == 0:
            arrays.update(_mesh(meta, xyz, shells))
        _check_geometry(path, arrays, xyz, shells, frame["displacement"])
        for name, values in frame.items():
            fields[name][i] = values
    arrays["time"] = times
    arrays.update({f"fields/{key}": values for key, values in fields.items()})
    root = zarr.open_group(zarr_path, mode="w-", zarr_format=2)
    attrs = {k: meta[k] for k in ("run_id", "example", "nodes", "elements", "parts", "units")}
    tags = tags or meta.get("tags", "")
    if isinstance(tags, list):
        tags = " ".join(tags)
    if qc.get("truncated_at_stop") and "truncated_at_stop" not in tags.split():
        tags = (tags + " truncated_at_stop").strip()
    if qc.get("t_ke_1pct") is not None and "wall_ke_stop" not in tags.split():
        tags = (tags + " wall_ke_stop").strip()
    if meta["example"] == "E10_simple_front_end":
        exit_ms = bumper_exit_ms(times, arrays["mesh/coords"], arrays["mesh/node_part"],
                                  fields["displacement"])
        attrs["bumper_exit_ms"] = exit_ms
        if exit_ms is not None and "bumper_outside_wall_y" not in tags.split():
            tags = (tags + " bumper_outside_wall_y").strip()
    root.attrs.update(**attrs, split=split, tags=tags, qc=qc,
                      node_index_base=0, von_mises="max(upper, lower) GPa",
                      plastic_strain="middle shell integration point")
    root.create_group("params").attrs.update(params)
    codec = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    for key, values in arrays.items():
        chunks = (1, *values.shape[1:]) if key.startswith("fields/") else (
            max(1, len(values)), *values.shape[1:])
        # Missing chunks must fail verification even for fields initially all zero.
        fill = np.nan if values.dtype.kind == "f" else -1
        root.create_array(key, data=values, chunks=chunks, compressor=codec, fill_value=fill)
    return zarr_path


def verify(run_dir, zarr_path):
    """Check every array and compare first, middle and last fields to VTK. Raise on failure."""
    run_dir = Path(run_dir)
    meta, params, paths = _inputs(run_dir)
    root = zarr.open_group(zarr_path, mode="r")
    for key in ("run_id", "example", "nodes", "elements", "parts", "units"):
        if root.attrs[key] != meta[key]:
            raise ValueError(f"Incorrect metadata for {key}")
    if root["params"].attrs.asdict() != params:
        raise ValueError("Generator or solver parameters differ")
    qc = root.attrs["qc"]
    native = _native_qc(run_dir, meta)
    if native and (not native["passed"] or any(
            qc.get(key) != native.get(key) for key in (*WINDOW_FIELDS, *WALL_FIELDS, "energy_error"))):
        raise ValueError("Stored QC window differs from native diagnostics")
    if ("truncated_at_stop" in root.attrs["tags"].split()) != bool(qc.get("truncated_at_stop")):
        raise ValueError("Inconsistent truncation tag")
    if ("wall_ke_stop" in root.attrs["tags"].split()) != (qc.get("t_ke_1pct") is not None):
        raise ValueError("Inconsistent wall KE tag")
    paths, expected_times, static = _samples(run_dir, meta, paths, qc)

    def read(key, shape, dtype=np.float32):
        array = root[key]
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"Invalid shape or dtype for {key}")
        values = array[:]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite data in {key}")
        return values

    times = read("time", (len(paths),))
    if not np.array_equal(times, expected_times):
        raise ValueError("Animation times differ from source")
    fields = {k: read(f"fields/{k}", shape) for k, shape in _field_shapes(meta, len(paths)).items()}
    max_diff = 0.0
    for i in sorted({0, len(paths) // 2, len(paths) - 1}):
        time, xyz, shells, frame = _frame(paths[i], meta)
        if i == 0:
            static.update(_mesh(meta, xyz, shells))
        _check_geometry(paths[i], static, xyz, shells, fields["displacement"][i])
        if time != times[i]:
            raise ValueError(f"Time mismatch at {paths[i].name}")
        for key, reference in frame.items():
            diff = float(np.max(np.abs(fields[key][i] - reference)))
            if not diff <= 1e-6:
                raise ValueError(f"{key} differs by {diff:g} at {paths[i].name}")
            max_diff = max(max_diff, diff)
    for key, expected in static.items():
        if not np.array_equal(read(key, expected.shape, expected.dtype), expected):
            raise ValueError(f"{key} differs from source")
    return {"frames": len(paths), "nodes": meta["nodes"], "elements": meta["elements"],
            "max_abs_diff": max_diff}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("zarr_path", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gate import crash

    crash(args.run_dir)  # stops here when the analysis fails the quality check
    if not args.verify_only:
        convert(args.run_dir, args.zarr_path)
    print(json.dumps(verify(args.run_dir, args.zarr_path)))
