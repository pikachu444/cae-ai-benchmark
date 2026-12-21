"""Training examples only, same 3 first designs as v8. No FE test access."""

from context import V, record, dump, sha, rd
from crashbench.data import CrashDataset
import torch
from ar9 import geometry, pair
from nemo8.autoregressive import fit_statistics, contact_edges, preset


def prepare():
    root = V / "out/review9"
    raw = root / "raw"
    folder = root / "ar"
    info = rd(V / "out/review8/input/inputs.json")
    record(
        folder,
        dict(
            names=info,
            index=sha(raw / "index.csv"),
            clock_ms=2.0,
            split="train",
            policy=sha(V / "conf/decision_v9.json"),
        ),
    )
    out = {}
    for e in info:
        ds = CrashDataset(raw / "index.csv", "train", [e], data_root=raw)
        assert info[e]["sample"] == ds.runs[0].run_id
        states = []
        for i in range(4):
            q = ds.sample(i, list(range(9)))
            assert torch.allclose(q.time, torch.arange(9) * 0.5, atol=0.01)
            g = geometry(q.mesh, q.params, e)
            states.append(pair(g, q.targets["displacement"], 1))
        stats = fit_statistics(states, preset("meshgraphnet_ar"), "train")
        r = states[0]
        p = folder / (e + ".pt")
        torch.save(dict(pair=r, stats=stats), p)
        out[e] = dict(
            design=ds.runs[0].run_id,
            mesh=r["structural"].size(1),
            world=contact_edges(r["current"], r["structural"], 0.05).size(1),
            sha=sha(p),
            unit_mm=float(r["scale"]),
        )
        print(e, out[e], flush=True)
    dump(folder / "inputs.json", out)


if __name__ == "__main__":
    prepare()
