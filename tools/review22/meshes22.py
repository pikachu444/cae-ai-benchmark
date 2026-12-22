"""Count input nodes, elements and supervised times on training designs only."""

from context import rd, sha, dump, record
from assign22 import Y, ORDER
from local16 import data
import torch, statistics


def summary(series):
    return dict(
        min=min(series),
        max=max(series),
        median=statistics.median(series),
        mean=statistics.mean(series),
    )


def measure(e):
    root = data(e)
    meta = rd(root / (e + ".json"))
    nodes, els, ticks = [], [], []
    for rid in meta["train"]:
        assert rid not in meta["val"]
        item = torch.load(
            root / (rid + ".pt"), map_location="cpu", mmap=True, weights_only=True
        )
        nodes.append(len(item["mesh"]["coords"]))
        els.append(len(item["mesh"]["shells"]))
        ticks.append(len(item["time"]) - 1 if "time" in item else 1)
    return dict(
        n=len(nodes),
        nodes=summary(nodes),
        elements=summary(els),
        ticks=summary(ticks),
        data=sha(root / "ready.json"),
    )


if __name__ == "__main__":
    examples = [*ORDER, "E08", "E09"]
    record(Y / "mesh", dict(examples=examples, split="train"))
    output = {e: measure(e) for e in examples}
    dump(Y / "mesh/sizes.json", output)
    for e, s in output.items():
        print(e, s["n"], s["nodes"]["min"], s["nodes"]["max"], s["ticks"]["median"])
