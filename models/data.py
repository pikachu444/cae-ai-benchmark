"""Step 1 run stores. Mesh lengths are mm, time is ms, stress is GPa.

Samples expose physical targets and fixed-scale global inputs. Only the selected
training runs contribute to field statistics. Loading a frame never reads history.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import zarr
from torch import Tensor
from torch.utils.data import Dataset

zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1})

FIELDS = ("displacement", "von_mises", "plastic_strain")
# Fixed physical scales keep the input basis identical across transfer domains.
# Gauges are already spatial features. Never include solver outcomes or wall time.
PARAM_SCALES = {
    "velocity": 10, "mass": 100, "angle": 30, "offset": 50, "friction": 0.2,
    "barrier_distance": 10, "wall_friction": 0.2, "span": 400, "diameter": 60,
    "taper_ratio": 1, "groove_depth": 3, "groove_position": 30, "weld_pitch": 40,
    "pole_x": 45, "panel_gap": 20, "impact_x": 15, "module_gap": 0.3,
    "overlap": 1, "assembly_gap": 0.1,
}
PARAM_DIM = len(PARAM_SCALES)
MATERIALS = {"DP590": 1, "Al6061-T6": 2, "MAT_RIGID": 3}


@dataclass(frozen=True)
class Mesh:
    coords: Tensor
    shells: Tensor
    part_id: Tensor
    thickness: Tensor
    node_part: Tensor
    material_id: Tensor
    pairs: Tensor
    parts: Tensor
    key: str

    def to(self, device):
        return Mesh(**{k: v.to(device) if isinstance(v, Tensor) else v
                       for k, v in vars(self).items()})


@dataclass(frozen=True)
class Sample:
    mesh: Mesh
    params: Tensor
    time: Tensor
    targets: dict[str, Tensor]

    def to(self, device):
        return Sample(self.mesh.to(device), self.params.to(device), self.time.to(device),
                      {k: v.to(device) for k, v in self.targets.items()})


@dataclass(frozen=True)
class Run:
    example: str
    run_id: str
    path: Path

    @property
    def name(self):
        return f"{self.example}/{self.run_id}"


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


class CrashDataset(Dataset):
    """Randomly addressable runs, with single-frame and consecutive-window reads."""

    def __init__(self, index="data/index.csv", split="train", examples=None, limit=None,
                 seed=42, run_names=None):
        self.split = split
        index = Path(index)
        self.runs = []
        seen = set()
        with index.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                example, run_id = row["example"], row["run_id"]
                if examples and example not in examples and example.split("_")[0] not in examples:
                    continue
                path = index.parent / example / f"{run_id}.zarr"
                if path in seen:
                    raise ValueError(f"duplicate run in index: {path}")
                seen.add(path)
                if row["split"] == split:
                    self.runs.append(Run(example, run_id, path))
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

    def __len__(self):
        return len(self.runs)

    def _open(self, i):
        run = self.runs[i]
        if run in self._cache:
            self._cache.move_to_end(run)
            return self._cache[run]
        group = zarr.open_group(str(run.path), mode="r")
        params, attrs = _params(group, run.example)
        mesh = _mesh(group, attrs, run.example)
        time = torch.as_tensor(group["time"][:], dtype=torch.float32)
        if time.ndim != 1 or len(time) < 2 or not time.isfinite().all() or (time.diff() <= 0).any():
            raise ValueError(f"invalid frame times in {run.path}")
        fields = {name: group[f"fields/{name}"] for name in FIELDS}
        for name, array in fields.items():
            dims = mesh.coords.shape if name == "displacement" else mesh.part_id.shape
            if array.shape != (len(time), *dims):
                raise ValueError(f"invalid {name} shape in {run.path}")
        self._cache[run] = mesh, params, time, fields
        if len(self._cache) > 8:
            self._cache.popitem(last=False)
        return self._cache[run]

    def times(self, i):
        return self._open(i)[2]

    def sample(self, i, frame: int | slice):
        mesh, params, time, fields = self._open(i)
        targets = {k: torch.as_tensor(a[frame], dtype=torch.float32) for k, a in fields.items()}
        if not all(v.isfinite().all() for v in targets.values()):
            raise ValueError(f"nonfinite targets in {self.runs[i].path}")
        return Sample(mesh, params, time[frame], targets)

    def __getitem__(self, i):
        return self.sample(i, -1)


@dataclass
class FieldStats:
    mean: dict[str, Tensor]
    std: dict[str, Tensor]

    @classmethod
    def fit(cls, data: CrashDataset):
        """Population moments across all nodes/shells and times, bounded read size."""
        if data.split != "train" or not data.runs:
            raise ValueError("statistics require a nonempty train split")
        first, second, count = ({k: 0 for k in FIELDS} for _ in range(3))
        for i in range(len(data)):
            for start in range(0, len(data.times(i)), 8):
                window = data.sample(i, slice(start, start + 8))
                for k, x in window.targets.items():
                    x = x.double().flatten(0, 1)
                    first[k] += x.sum(0)
                    second[k] += x.square().sum(0)
                    count[k] += len(x)
        mean = {k: first[k] / count[k] for k in FIELDS}
        std = {}
        for k in FIELDS:
            scale = (second[k] / count[k] - mean[k].square()).clamp_min(0).sqrt()
            std[k] = torch.where(scale > 1e-8, scale, 1.0).float()
        return cls({k: v.float() for k, v in mean.items()}, std)

    def to(self, device):
        return FieldStats(*({k: v.to(device) for k, v in x.items()} for x in (self.mean, self.std)))

    def normalize(self, targets):
        return {k: (targets[k] - self.mean[k]) / self.std[k] for k in FIELDS}

    def physical(self, outputs):
        return {k: outputs[k].float() * self.std[k] + self.mean[k] for k in FIELDS}
