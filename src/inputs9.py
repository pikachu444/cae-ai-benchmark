"""Check whether the fixed NVIDIA input recipes can distinguish validation designs, at any common frame."""

import collections
import hashlib
import json

import torch

from context import V, rd, rows
from nemo8.reference import standard

ROOT = V / "out/review9/prepared"


def fingerprint(*tensors):
    digest = hashlib.sha256()
    for x in tensors:
        array = x.contiguous().numpy()
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def audit(example):
    d = torch.load(ROOT / (example + ".pt"), weights_only=True, map_location="cpu")
    stats = d["stats"]
    params = {
        r["run_id"]: json.loads(r["params"])
        for r in rows(V / "conf/index.csv")
        if r["split"] in ("train", "val") and r["run_id"].startswith(example + "_")
    }
    assert len(params) == len(d["train"]) + len(d["val"])
    print(example)
    groups = {k: collections.defaultdict(list) for k in ("geo", "point", "mesh")}
    for split in ("train", "val"):
        assert d[split] == rd(ROOT / (example + ".json"))[split]
        for rid in d[split]:
            # mmap avoids loading target fields; only time-zero features enter the hash.
            case = torch.load(
                ROOT / (rid + ".pt"), weights_only=True, mmap=True, map_location="cpu"
            )
            xyz = standard(case["mesh"]["coords"], stats["position"])
            thickness = standard(case["thickness"], stats["thickness"])
            # Equal xyz and edge_index imply the same relative vectors and lengths.
            for key, fields in (
                ("geo", (xyz,)),
                ("point", (xyz, thickness)),
                ("mesh", (xyz, thickness, case["adj"])),
            ):
                groups[key][fingerprint(*fields)].append(rid)
    train = set(d["train"])
    val = set(d["val"])
    for key, group in groups.items():
        train_sets = [set(g) & train for g in group.values()]
        val_sets = [set(g) & val for g in group.values()]
        overlap = sum(len(v) for t, v in zip(train_sets, val_sets) if t)
        ambiguous = sum(len(v) for v in val_sets if len(v) > 1)
        differences = collections.Counter()
        for g in group.values():
            if not val.intersection(g):
                continue
            for field in ("velocity", "mass", "friction"):
                if len({params[r][field] for r in g}) > 1:
                    differences[field] += len(val.intersection(g))
        print(
            key,
            "unique train/val",
            sum(map(bool, train_sets)),
            sum(map(bool, val_sets)),
            "val duplicated in train/val",
            overlap,
            ambiguous,
            "val in groups with different parameters",
            dict(differences),
        )


if __name__ == "__main__":
    for name in ("E03", "E07", "E10"):
        audit(name)
