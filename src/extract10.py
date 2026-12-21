"""Extract train/validation only. Original tar files remain immutable."""

from context import *
import tarfile
from collections import Counter

r = V / "out/review10/raw"
if __name__ == "__main__":
    idx = V / "conf/index.csv"
    pairs = ["E01","E02","E04","E05","E06","E08","E09"]
    cfg = dict(
        index=sha(idx),
        splits=["train", "val"],
        source={e: sha(C / f"data_v1/raw/{e}.tar") for e in pairs},
    )
    record(r, cfg)
    selected = []
    for e in pairs:
        f = C / f"data_v1/raw/{e}.tar"
        group = [
            a
            for a in rows(idx)
            if a["run_id"].startswith(e + "_") and a["split"] in cfg["splits"]
        ]
        keys = {a["example"] + "/" + a["run_id"] + ".zarr" for a in group}
        with tarfile.open(f) as tf:
            for m in tf:
                if "/".join(P(m.name).parts[:2]) not in keys:
                    continue
                assert m.isfile() or m.isdir()
                tf.extract(m, r, filter="data")
        assert {a.relative_to(r).as_posix() for a in r.glob(e + "*/*.zarr")} == keys
        print(e, Counter(a["split"] for a in group), flush=True)
        selected.extend(group)
    table(r / "index.csv", selected)
    dump(
        r / "ready.json",
        dict(
            index=sha(r / "index.csv"),
            selection="train and val only",
            count=len(selected),
        ),
    )
