"""Add stress and plastic strain to the packed study 2 cases (01, 02) that the 24,000-update runs used.

    python pack_stress42.py EX BUNDLE.tar OLD_CASES NEW_CASES       EX is 01 or 02, BUNDLE comes from study2/stress/reduce.py
    python pack_stress42.py application OLD.json NEW_CASES NEW.json  the same jobs, pointing at the new case files

Displacement, geometry, statistics and the split stay those of the displacement runs, so errors before and after can
be compared. Only the two shell fields and their training statistics are added. Training and validation designs only.
"""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

FIELDS = ("von_mises", "plastic_strain")
HORIZON, STEP = 120, 0.5
RIGID, EPS_SCALE = 3, 0.001  # material id of the impactor; asinh scale of Crashtral


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save(path, value):
    temp = path.with_suffix(".partial")
    torch.save(value, temp)
    temp.replace(path)


def add(case, data):
    """The case with both fields at 0, 0.5, ... 60 ms, zero on the rigid impactor."""
    if case["source"] != str(data["deck"]):
        raise ValueError("another deck")
    grid = np.arange(HORIZON + 1) * STEP
    pick = np.abs(data["time"][:, None] - grid).argmin(0)
    if np.abs(data["time"][pick] - grid).max() > 0.01 or len(case["time"]) != len(grid):
        raise ValueError("frames are not on the 0.5 ms grid")
    old, new = case["targets"]["displacement"], torch.from_numpy(data["displacement"][pick])
    if old.shape != new.shape:
        raise ValueError("another mesh")
    gap = 100 * float((new.double() - old.double()).norm() / old.double().norm())
    if gap > 1.5:
        raise ValueError(f"displacement of the two solves differs by {gap:.2f} %")
    body = case["mesh"]["material_id"] != RIGID
    targets = dict(displacement=old)
    for name in FIELDS:
        x = torch.from_numpy(np.ascontiguousarray(data[name][pick], "f4")).clone()
        if x.shape != (len(grid), len(body)) or not x[:, body].isfinite().all() or x[:, body].min() < 0:
            raise ValueError(name)
        x[:, ~body] = 0
        targets[name] = x
    if not targets["von_mises"][1:, body].any():
        raise ValueError("no stress")
    return dict(case, targets=targets, stress_source=str(data["source"])), gap


class Moments:
    """Statistics of Crashtral's Norm.fit: all deformable shells and all frames after 0 ms, pooled over designs."""

    def __init__(self):
        self.sums = torch.zeros(2, 3, dtype=torch.double)

    def add(self, case):
        body = case["mesh"]["material_id"] != RIGID
        for row, name in enumerate(FIELDS):
            x = case["targets"][name][1:, body].double()
            x = torch.asinh(x / EPS_SCALE) if row else x
            self.sums[row] += torch.stack((x.new_tensor(x.numel()), x.sum(), x.square().sum()))

    def result(self):
        mean = self.sums[:, 1] / self.sums[:, 0]
        std = (self.sums[:, 2] / self.sums[:, 0] - mean.square()).clamp_min(1e-16).sqrt()
        return [x.float().clone() for x in torch.stack([mean, std], 1)]


def pack(ex, bundle, old, new):
    meta = load(old / (ex + ".pt"))
    if meta["fields"] != ["displacement"] or meta["horizon"] != HORIZON or set(meta["train"]) & set(meta["val"]):
        raise ValueError("unexpected cases")
    new.mkdir(parents=True, exist_ok=True)
    moments, gaps = Moments(), {}
    with tarfile.open(bundle) as tar:
        for split in ("train", "val"):
            for rid in meta[split]:
                with np.load(io.BytesIO(tar.extractfile(rid + ".npz").read())) as data:
                    case, gaps[rid] = add(load(old / (rid + ".pt")), data)
                if split == "train":
                    moments.add(case)
                save(new / (rid + ".pt"), case)
    vm, eps = moments.result()
    # "fields" stays ["displacement"]: the frozen trainer checks it. Stress runs look at norm and targets.
    save(new / (ex + ".pt"), dict(meta, norm=dict(meta["norm"], vm=vm, eps=eps), stress_from=digest(old / (ex + ".pt"))))
    print(ex, len(gaps), "designs, stress", vm.tolist(), "strain", eps.tolist(), "largest displacement difference %.2f %%" % max(gaps.values()))


def repoint(value, change):
    """Replace file hashes wherever the application names them."""
    if isinstance(value, dict):
        return {k: repoint(v, change) for k, v in value.items()}
    if isinstance(value, list):
        return [repoint(v, change) for v in value]
    return change.get(value, value) if isinstance(value, str) else value


def application(old, cases, new):
    app = json.loads(old.read_text())
    change = {}
    for ex in ("01", "02"):
        if not (cases / (ex + ".pt")).exists():
            continue
        names = app["examples"][ex]["files"]
        if load(cases / (ex + ".pt"))["stress_from"] != names[ex + ".pt"]:
            raise ValueError("cases were made from other data")
        change |= {names[n]: digest(cases / n) for n in names}
    if not change:
        raise ValueError("no stress cases")
    with new.open("x") as f:
        json.dump(repoint(app, change) | dict(stress_from=digest(old)), f)
    print(new, len(change), "files")


if __name__ == "__main__":
    what, *paths = sys.argv[1:]
    if what == "application":
        application(*map(Path, paths))
    elif what in ("01", "02"):
        pack(what, *map(Path, paths))
    else:
        raise SystemExit(__doc__)
