"""E02 pack with the extra small-angle training designs. The frozen pack is read, never changed.

    python pack38.py RAW EXTRA OUTPUT

RAW     raw/ of review 10 (index.csv and the E02 zarr stores)
EXTRA   folder with the zarr stores of fe/study1/extra_e02_index.csv
OUTPUT  new folder. Normalisation, output unit and MGN-AR statistics are refitted on its training
        designs, the validation designs stay the same six.
"""

import csv
import sys
from pathlib import Path

import torch

from context import V, dump, rows, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fe"))
from gate import require

EXTRA_INDEX = V / "fe/study1/extra_e02_index.csv"


def merge(raw, extra, folder):
    """Index of the old E02 rows plus the extra ones, with absolute store paths."""
    old = [r for r in rows(raw / "index.csv") if r["example"].startswith("E02")]
    new = rows(EXTRA_INDEX)
    if {r["run_id"] for r in old} & {r["run_id"] for r in new}:
        raise ValueError("run IDs overlap")
    if any(r["split"] != "train" for r in new):
        raise ValueError("extra designs are for training only")
    require([r["run_id"] for r in old + new if r["split"] in ("train", "val")])
    result = []
    for r, root in [(r, raw) for r in old] + [(r, extra) for r in new]:
        place = r.get("path") or f"{r['example']}/{r['run_id']}.zarr"
        store = root / place
        if root is extra and not store.exists():
            store = root / (r["run_id"] + ".zarr")
        if r["split"] in ("train", "val") and not store.exists():
            raise FileNotFoundError(store)
        result.append(dict(r, path=str(store.resolve())))
    names = list(dict.fromkeys(k for r in result for k in r))
    folder.mkdir(parents=True)
    with (folder / "index.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, names, restval="")
        writer.writeheader()
        writer.writerows(result)
    return [r["run_id"] for r in new]


def unit(folder, meta):
    """RMS of the direct models' regression target over deformable nodes, as in review 36."""
    from trainunits36 import target

    from dynamic10 import load_case

    total, count = 0.0, 0
    for rid in meta["train"]:
        field = target(load_case(folder, rid), meta["stats"], False)
        total += field.square().sum().item()
        count += field.numel()
    return dict(
        ex="E02", solid=False, train_ids=meta["train"], n=count, scale=(total / count) ** 0.5
    )


def build(raw, extra, output):
    from profile29 import fit
    from shared16 import attach, vector_names
    from statistics38 import record

    import pack10
    from dynamic10 import load_case

    index = output / "index"
    added = merge(raw, extra, index)
    cases = output / "cases"
    cases.mkdir()
    pack10.RAW, pack10.DATA = index, cases
    pack10.preprocess("E02")
    meta = torch.load(cases / "E02.pt", weights_only=True)
    assert set(added) <= set(meta["train"]) and not set(added) & set(meta["val"])
    digest = sha(cases / "E02.pt")
    designs = [attach(load_case(cases, rid), "E02", None)["params"] for rid in meta["train"]]
    dump(
        output / "training.json",
        dict(
            added=added,
            train=meta["train"],
            val=meta["val"],
            unit=dict(unit(cases, meta), data=digest),
            design=dict(columns=list(vector_names("E02")), train_digest=digest, **fit(designs)),
            statistics=record(cases, "E02"),
            files={p.name: sha(p) for p in sorted(cases.glob("*.pt"))},
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    build(*(Path(p).resolve() for p in sys.argv[1:]))
