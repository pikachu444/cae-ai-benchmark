"""HiDeNN static examples. Read the per-example manifest and native Zarr v3 stores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .schema import Mesh, Run
from .splits import assign_splits


def _entries(index: Path):
    data = json.loads(index.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        for key in ("runs", "samples", "records", "entries", "items", "run_ids", "data"):
            if key in data:
                data = data[key]
                break
        else:
            if isinstance(data.get("train"), list) and isinstance(data.get("test"), list):
                data = data["train"] + data["test"]
    if isinstance(data, dict):
        # An ID-keyed mapping can also carry the individual run metadata.
        data = [dict(row, run_id=key) if isinstance(row, dict) else key for key, row in data.items()]
    if not isinstance(data, list) or not data:
        raise ValueError(f"expected a nonempty list or mapping of runs in {index}")
    for row in data:
        if isinstance(row, (str, int)):
            row = {"path": str(row)}
        if not isinstance(row, dict):
            raise ValueError(f"invalid run entry in {index}: {row!r}")
        run_id = row.get("run_id", row.get("id"))
        raw = row.get("path") or row.get("zarr_path") or row.get("zarr") or row.get("store")
        if run_id is None and not raw:
            raise ValueError(f"missing run ID or path in {index}: {row!r}")
        relative = Path(str(raw if raw else run_id).replace("\\", "/"))
        folder = index.parent
        if relative.parent not in (Path("."), Path(folder.name)) or not relative.name:
            raise ValueError(f"expected a local run store in {index}: {relative}")
        stem = relative.name.removesuffix(".zarr")
        name = stem if run_id is None else str(run_id).removesuffix(".zarr")
        if not name or not stem or "/" in name or "\\" in name:
            raise ValueError(f"invalid run ID in {index}: {row!r}")
        yield Run(folder.name, name, folder / f"{stem}.zarr")


def static_runs(root: Path, split: str, examples: list[str] | None) -> list[Run]:
    """Hold out only from the original training population, independently per example."""
    if root.is_file() or root.suffix == ".json":
        indices = [root]
    elif (root / "index.json").is_file():
        indices = [root / "index.json"]
    else:
        indices = sorted(root.glob("*/index.json"))
    if not indices:
        raise FileNotFoundError(f"no per-example index.json under {root}")
    runs = []
    for index in indices:
        example = index.parent.name
        if examples and example not in examples and example.split("_")[0] not in examples:
            continue
        population, seen = {}, set()
        for run in _entries(index):
            if run.run_id in population or run.path in seen:
                raise ValueError(f"duplicate run in {index}: {run.run_id}")
            seen.add(run.path)
            # Split assignment needs only group metadata, never fields or geometry.
            meta = json.loads((run.path / "zarr.json").read_text(encoding="utf-8"))
            original = meta.get("attributes", {}).get("split")
            if meta.get("zarr_format") != 3 or meta.get("node_type") != "group" or original not in ("train", "test"):
                raise ValueError(f"expected Zarr v3 group with split train or test in {run.path}")
            population[run.run_id] = run, original
        training = [dict(example=example, run_id=key, split="train")
                    for key, (_, original) in population.items() if original == "train"]
        assigned = assign_splits(training, seed=20261215, fractions=(0.9, 0.1, 0.0))
        runs.extend(run for key, (run, original) in population.items() if assigned.get(key, original) == split)
    return runs


def _params(group):
    if "params" in group:
        attrs = dict(group["params"].attrs)
        params = attrs.get("params", attrs)
    else:
        params = group.attrs.get("params")
    if isinstance(params, str):
        params = json.loads(params)
    if not isinstance(params, dict):
        raise ValueError("expected generator parameters in params group attributes")
    metadata = {"run_id", "seed", "solver", "version", "wall_time", "wall_time_s"}
    names = tuple(sorted(k for k, v in params.items() if type(v) in (float, int) and k not in metadata))
    values = torch.tensor([params[k] for k in names], dtype=torch.float32)
    if not names or not values.isfinite().all():
        raise ValueError("expected finite numeric generator parameters")
    return names, values


def _qoi(attrs, n):
    qoi = attrs.get("qoi")
    if isinstance(qoi, str):
        qoi = json.loads(qoi)
    if isinstance(qoi, list) and len(qoi) == 2:
        qoi = dict(node_id=qoi[0], component=qoi[1])
    if not isinstance(qoi, dict):
        raise ValueError("expected qoi with a node and component")
    node = qoi.get("node_id", qoi.get("node", qoi.get("node_index", qoi.get("node_idx"))))
    axis = qoi.get("component", qoi.get("comp"))
    node_base = qoi.get("node_index_base", attrs.get("qoi_node_index_base", 0))
    axis_base = qoi.get("component_index_base", attrs.get("qoi_component_index_base", 0))
    if node_base not in (0, 1) or axis_base not in (0, 1):
        raise ValueError("qoi index bases must be zero or one")
    if isinstance(node, str) and node.isdecimal():
        node = int(node)
    if isinstance(axis, str) and axis.isdecimal():
        axis = int(axis)
    elif isinstance(axis, str):
        axes = {"x": 0, "y": 1, "z": 2, "ux": 0, "uy": 1, "uz": 2, "u1": 0, "u2": 1, "u3": 2}
        axis, axis_base = axes.get(axis.lower()), 0
    if type(node) is not int or type(axis) is not int:
        raise ValueError("invalid qoi node or component")
    node, axis = node - node_base, axis - axis_base
    if not (0 <= node < n and 0 <= axis < 3):
        raise ValueError("qoi node or component outside displacement array")
    return node, axis


def static_mesh(group) -> tuple[Mesh, torch.Tensor]:
    """Validate the 0-based C3D10 connectivity and read the physical parameter vector."""
    names, params = _params(group)
    xyz = torch.as_tensor(group["mesh/coords"][:], dtype=torch.float32)
    conn, parts = group["mesh/tets"][:], group["mesh/elem_part"][:]
    if not all(np.issubdtype(a.dtype, np.integer) for a in (conn, parts)):
        raise ValueError("tets and elem_part must contain integers")
    tets, part = torch.as_tensor(conn, dtype=torch.long), torch.as_tensor(parts, dtype=torch.long)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not xyz.isfinite().all():
        raise ValueError("expected nonempty finite N x 3 coordinates")
    if tets.ndim != 2 or tets.shape[1] != 10 or not len(tets) or part.shape != (len(tets),):
        raise ValueError("expected nonempty C3D10 tets and one elem_part per tet")
    if (tets < 0).any() or (tets >= len(xyz)).any() or (tets.sort(dim=1).values.diff(dim=1) == 0).any():
        raise ValueError("invalid or repeated C3D10 node index")
    if torch.bincount(tets.flatten(), minlength=len(xyz)).eq(0).any():
        raise ValueError("node has no incident tet")
    # A node can belong to several parts. Keep the original per-element IDs
    # and use the lowest incident part for a single-valued nodal label.
    node_part = part.new_zeros(len(xyz))
    node_part.scatter_reduce_(0, tets.flatten(), part.repeat_interleave(10), "amin", include_self=False)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(xyz.shape).encode())
    digest.update(tets.numpy().tobytes())
    digest.update(part.numpy().tobytes())
    topology_key = digest.hexdigest()
    digest.update(xyz.numpy().tobytes())
    mesh = Mesh(coords=xyz, shells=tets.new_empty((0, 4)), tets=tets, part_id=part, node_part=node_part,
                thickness=xyz.new_empty(0), material_id=part.new_empty(0), pairs=tets.new_empty((0, 2)),
                parts=tets.new_empty((0, 2)), key=digest.hexdigest(), topology_key=topology_key,
                qoi=_qoi(group.attrs, len(xyz)), param_names=names)
    return mesh, params
