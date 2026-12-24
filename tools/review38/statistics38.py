"""MGN-AR statistics with training noise for the 12 dynamic examples, from training designs only.

python statistics38.py --train-only
"""

import sys

import torch
from local16 import data
from policy38 import ORDER, STREAMS

from context import V, commit, dump, now, rd, sha
from dynamic10 import load_case

sys.path.insert(0, str(V / "tools/scale_audit"))
from recalibrate import SEED, calibrate

OUT = V / "out/review38"
TABLE = OUT / "statistics.json"


def record(root, ex, digests=None):
    """One example. `digests` are the published hashes of the pack, checked if given."""

    def load(name):
        if digests is not None:
            assert sha(root / name) == digests[name], name
        return root / name

    meta = torch.load(load(ex + ".pt"), map_location="cpu", weights_only=True)
    assert not set(meta["train"]) & set(meta["val"])

    def cases():
        for rid in meta["train"]:
            load(rid + ".pt")
            a = load_case(root, rid)
            length = meta.get("lengths", {}).get(rid, meta["horizon"])
            yield a["ar"], a["targets"]["displacement"], length // 4

    new = calibrate(cases())
    assert set(new) == set(STREAMS) == set(meta["calibration"])
    before, after = meta["calibration"]["output"][1], new["output"][1]
    assert (after >= before * 0.99).all(), "noise cannot reduce the target deviation"
    return dict(
        ex=ex,
        seed=SEED,
        train_ids=meta["train"],
        data=sha(root / (ex + ".pt")),
        previous=before.tolist(),
        streams={k: [x.tolist() for x in new[k]] for k in STREAMS},
    )


def build():
    torch.set_num_threads(1)
    table = rd(TABLE) if TABLE.exists() else {}
    for ex in ORDER:
        if ex not in table:
            root = data(ex)
            table[ex] = record(root, ex, rd(root / "ready.json"))
            dump(TABLE, table)
            print(now(), ex, table[ex]["previous"], table[ex]["streams"]["output"][1], flush=True)
    dump(
        OUT / "statistics.run.json",
        dict(at=now(), code=commit(), source=sha(__file__), table=sha(TABLE)),
    )


if __name__ == "__main__":
    assert sys.argv[1:] == ["--train-only"]
    build()
