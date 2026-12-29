"""E05 packs of the two thickness conditions. The frozen pack and raw data are read, never changed.

    python pack05.py A|B RAW EXTRA RESULTS OUTPUT

Like pack38.py for E02: every statistic is refitted on the condition's own training designs. The
thirteen validation designs stay the same, test designs are left out of the index altogether.
"""

import csv
import json
import sys
from pathlib import Path

import torch

from context import dump, rows, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "fe"))
from gate import require


def merge(which, raw, extra, results, folder):
    wanted = json.loads((HERE / "conditions.json").read_text())[which]
    base = {r["run_id"]: r for r in rows(raw / "index.csv") if r["example"].startswith("E05")}
    out = []
    for r in rows(HERE / "extra_e05_index.csv"):
        done = json.loads((results / (r["run_id"] + ".json")).read_text())
        assert done["qc"]["passed"] and done["qc"]["rule_version"] == "contact-ke-v2"
        store = extra / (r["run_id"] + ".zarr")
        assert (store / ".verified").exists() and r["run_id"] not in base
        base[r["run_id"]] = dict(r, tags="", qc="full_v2", path=str(store.resolve()))
    for rid, r in base.items():
        if rid in wanted or r["split"] == "val":
            place = r.get("path") or f"{r['example']}/{rid}.zarr"
            store = (raw / place).resolve()
            assert store.exists() and r["split"] in ("train", "val")
            out.append(dict(r, path=str(store)))
    got = [r["run_id"] for r in out if r["split"] == "train"]
    assert sorted(got) == sorted(wanted) and len(out) == len(wanted) + 13
    require([r["run_id"] for r in out])
    names = list(dict.fromkeys(k for r in out for k in r))
    folder.mkdir(parents=True)
    with (folder / "index.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, names, restval="")
        writer.writeheader()
        writer.writerows(out)


def build(which, raw, extra, results, output):
    from pack38 import unit
    from profile29 import fit
    from shared16 import attach, vector_names

    import pack10
    from dynamic10 import load_case

    merge(which, raw, extra, results, output / "index")
    cases = output / "cases"
    cases.mkdir()
    pack10.RAW, pack10.DATA = output / "index", cases
    pack10.preprocess("E05")
    meta = torch.load(cases / "E05.pt", weights_only=True)
    old = torch.load(raw.parent / "dynamic/E05.pt", weights_only=True)
    assert meta["val"] == old["val"] and meta["horizon"] == old["horizon"]
    digest = sha(cases / "E05.pt")
    designs = [attach(load_case(cases, rid), "E05", None)["params"] for rid in meta["train"]]
    dump(
        output / "training.json",
        dict(
            condition=which,
            train=meta["train"],
            val=meta["val"],
            unit=dict(unit(cases, meta), ex="E05", data=digest),
            design=dict(columns=list(vector_names("E05")), train_digest=digest, **fit(designs)),
            files={p.name: sha(p) for p in sorted(cases.glob("*.pt"))},
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    build(sys.argv[1], *(Path(p).resolve() for p in sys.argv[2:]))
