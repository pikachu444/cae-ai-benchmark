"""Notebook side of review 38. Runs once, before the first update of a new or restored trial."""

import torch


def apply(trial, spec, package, meta):
    assert spec["id"].startswith("eq38-") and spec["track"] in ("p1_dynamic", "p2_collision")
    name = "statistics38" if spec["model"] == "meshgraphnet_ar" else "output_units38"
    given = package[name][spec["ex"]]
    assert given["train_ids"] == meta["train"]
    assert given["data"] == meta["files"][spec["ex"] + ".pt"]
    if name == "output_units38":
        from unit37 import install

        install(trial.model, given["scale"])
        print("output scale", spec["id"], given["scale"], flush=True)
        return
    old = trial.cal
    new = {
        k: tuple(torch.tensor(v, dtype=torch.float32, device=old[k][0].device) for v in pair)
        for k, pair in given["streams"].items()
    }
    assert set(new) == set(old)
    assert all(a.shape == b.shape for k in old for a, b in zip(old[k], new[k]))
    trial.cal = new
    print("noisy statistics", spec["id"], new["output"][1].tolist(), flush=True)
