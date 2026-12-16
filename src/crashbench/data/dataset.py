"""Shell trajectories (mm, ms, GPa) and single-frame HiDeNN solids.

Samples expose physical targets. Shell inputs use fixed scales, while static
inputs use training statistics. Loading a frame never reads history.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import Dataset

from .schema import FIELDS, MATERIALS, PARAM_SCALES, Mesh, Sample, Run
from .static import static_mesh, static_runs

zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1})


def _params(group, example):
    attrs = dict(group["params"].attrs)
    nested = attrs.get("params", {})
    attrs.update(json.loads(nested) if isinstance(nested, str) else nested)
    if example.startswith("E07"):
        # E07 uses a fraction, E04 uses a distance.
        attrs["overlap"] = attrs.pop("offset", 0)
    attrs.setdefault("wall_friction", attrs.get("friction", 0))
    # These generators place the impact tool 0.25 mm beyond the combined
    # shell half-gauges. This is air clearance, not midsurface separation.
    default_gap = 0.25 if example.split("_")[0] in {f"E{i:02}" for i in range(1, 11)} else 0
    attrs.setdefault("barrier_distance", attrs.get("barrier_gap", attrs.get("gap", default_gap)))
    values = torch.tensor([float(attrs.get(k, 0)) / scale for k, scale in PARAM_SCALES.items()])
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite generator parameter")
    return values, attrs


def _mesh(group, attrs, example):
    def read(name, dtype):
        array = group[name][:]
        if dtype == torch.long and not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"{name} must contain integer indices")
        return torch.as_tensor(array, dtype=dtype)

    xyz = read("mesh/coords", torch.float32)
    shells = read("mesh/shells", torch.long)
    part = read("mesh/part_id", torch.long)
    thickness = read("mesh/thickness", torch.float32)
    node_part = read("mesh/node_part", torch.long)
    pairs = read("connectors/pairs", torch.long)
    parts = read("connectors/parts", torch.long)
    n, e = len(xyz), len(shells)
    if not n or not e or xyz.shape != (n, 3) or shells.shape != (e, 4):
        raise ValueError("expected a nonempty quadrilateral mesh")
    if part.shape != (e,) or thickness.shape != (e,) or node_part.shape != (n,):
        raise ValueError("inconsistent mesh attributes")
    if pairs.shape != (len(pairs), 2) or parts.shape != pairs.shape:
        raise ValueError("connector arrays must both be W x 2")
    if not torch.isfinite(xyz).all() or not torch.isfinite(thickness).all() or (thickness <= 0).any():
        raise ValueError("invalid coordinates or shell thickness")

    # Canonical stores use row offsets. Accept explicitly one-based stores and
    # dense deck numbering where the last node is referenced unambiguously.
    base = group.attrs.get("node_index_base", group["mesh"].attrs.get("index_base"))
    if base is None:
        base = int(shells.min() == 1 and shells.max() == n)
    if base not in (0, 1):
        raise ValueError("unknown connectivity index base")
    shells, pairs = shells - base, pairs - base
    for ids in (shells, pairs):
        if ((ids < 0) | (ids >= n)).any():
            raise ValueError("node index outside mesh")
    if (node_part[shells] != part[:, None]).any() or torch.bincount(
            shells.flatten(), minlength=n).eq(0).any():
        raise ValueError("unassigned or inconsistent shell node part")
    if not torch.equal(node_part[pairs], parts):
        raise ValueError("connector parts disagree with node indices")

    if "mesh/material_id" in group:
        material = read("mesh/material_id", torch.long)
        if material.shape != (e,):
            raise ValueError("material_id must be per shell")
    else:
        # The minimum Step 1 schema has no material array. Model.write assigns
        # part 2 to the rigid tool, and E03 also has two rigid supports.
        material = torch.full_like(part, MATERIALS.get(attrs.get("material"), 0))
        rigid = (2, 3, 4) if example.startswith("E03") else (2,)
        for pid in rigid:
            material[part == pid] = MATERIALS["MAT_RIGID"]
        for entry in group.attrs.get("parts", attrs.get("parts", [])):
            if isinstance(entry, dict):
                material[part == entry["id"]] = MATERIALS.get(entry.get("material"), 0)

    digest = hashlib.blake2b(digest_size=16)
    for item in (xyz, shells, part, node_part, pairs, parts):
        digest.update(str(item.shape).encode())
        digest.update(item.numpy().tobytes())
    return Mesh(xyz, shells, part, thickness, node_part, material, pairs, parts, digest.hexdigest())


def _csv_runs(index, root, split, examples, include_contact_study):
    seen = set()
    with index.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            example, run_id = row["example"], row["run_id"]
            if examples and example not in examples and example.split("_")[0] not in examples:
                continue
            relative = row.get("path") or row.get("zarr_path") or f"{example}/{run_id}.zarr"
            path = root / relative
            if path in seen:
                raise ValueError(f"duplicate run in index: {path}")
            seen.add(path)
            assigned = row["split"]
            if row.get("plan_split") in ("ood", "contact_study"):
                assigned = row["plan_split"]
            if assigned == split or (split == "train" and include_contact_study and assigned == "contact_study"):
                yield Run(example, run_id, path)


class CrashDataset(Dataset):
    """Randomly addressable runs, with single-frame and consecutive-window reads."""

    def __init__(
        self, index: str | Path = 'data/index.csv', split: str = 'train', examples: list[str] | None = None,
        limit: int | None = None, seed: int = 42, run_names: list[str] | None = None,
        *, data_root: str | Path | None = None, include_contact_study: bool = False,
    ) -> None:
        self.split = split
        index = Path(index)
        root = Path(data_root) if data_root is not None else index.parent
        self.static = index.is_dir() or index.suffix == ".json"
        if self.static:
            self.runs = static_runs(index, split, examples)
        elif index.name == "index.csv" and not index.is_file() and (
                (root / "index.json").is_file() or any(root.glob("*/index.json"))):
            self.static = True
            self.runs = static_runs(root, split, examples)
        else:
            self.runs = list(_csv_runs(index, root, split, examples, include_contact_study))
        self.runs.sort(key=lambda r: (r.example, r.run_id))
        if run_names is not None:
            # A paired transfer run may have started before new FE runs arrived.
            available = {r.name: r for r in self.runs}
            missing = set(run_names) - available.keys()
            if missing:
                raise ValueError(f"paired runs missing from {split} split: {sorted(missing)}")
            self.runs = [available[name] for name in run_names]
        elif limit is not None:
            if split != "train" or not 0 < limit <= len(self.runs):
                raise ValueError(f"requested {limit} training runs, available {len(self.runs)}")
            random.Random(seed).shuffle(self.runs)
            self.runs = self.runs[:limit]
        self._cache = OrderedDict()
        self.cache_ram = False

    def __getstate__(self):
        # Workers reopen handles locally. Decoded RAM tensors are safe to share.
        return dict(vars(self), _cache=self._cache if self.cache_ram else OrderedDict())

    def __len__(self):
        return len(self.runs)

    def _open(self, i):
        run = self.runs[i]
        if run in self._cache:
            self._cache.move_to_end(run)
            return self._cache[run]
        from .zarr_io import open_run
        group = open_run(run.path)
        time = torch.as_tensor(group["time"][:], dtype=torch.float32)
        if self.static:
            if time.shape != (1,) or time[0] != 0:
                raise ValueError(f"expected a single static frame at time zero in {run.path}")
            mesh, params = static_mesh(group)
            fields = {"displacement": group["fields/displacement"]}
        else:
            if time.ndim != 1 or len(time) < 2 or not time.isfinite().all() or (time.diff() <= 0).any():
                raise ValueError(f"invalid frame times in {run.path}")
            params, attrs = _params(group, run.example)
            mesh = _mesh(group, attrs, run.example)
            fields = {name: group[f"fields/{name}"] for name in FIELDS}
        for name, array in fields.items():
            dims = mesh.coords.shape if name == "displacement" else mesh.part_id.shape
            if array.shape != (len(time), *dims):
                raise ValueError(f"invalid {name} shape in {run.path}")
        if self.cache_ram:
            fields = {k: torch.as_tensor(a[:], dtype=torch.float32) for k, a in fields.items()}
        self._cache[run] = mesh, params, time, fields
        if not self.cache_ram and len(self._cache) > 8:
            self._cache.popitem(last=False)
        return self._cache[run]

    def times(self, i: int) -> torch.Tensor:
        """Read the stored animation clock, including any stop-window truncation."""
        return self._open(i)[2]

    def sample(self, i: int, frame: int | slice | list[int]) -> Sample:
        """Read a frame or slice without materializing the rest of the trajectory."""
        mesh, params, time, fields = self._open(i)
        targets = {}
        for k, array in fields.items():
            if isinstance(frame, list) and not isinstance(array, torch.Tensor):
                array = array.oindex
            targets[k] = torch.as_tensor(array[frame], dtype=torch.float32)
        if not all(v.isfinite().all() for v in targets.values()):
            raise ValueError(f"nonfinite targets in {self.runs[i].path}")
        return Sample(mesh, params, time[frame], targets)

    def __getitem__(self, i):
        return self.sample(i, -1)


