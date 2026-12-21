"""Negative control for the FE clock. Query only nominal, known-in-advance 2 ms times."""
import torch
from statistics import mean
from replay import EX, DATA, OUT, Dynamic, load_case, receipts
from context import commit, dump, now, rd, sha, table
from score import metric
from inputs import mask_of


@torch.inference_mode()
def compare(ex, source, result, manifest):
    spec = result["spec"]
    weights = source.with_suffix(".pt")
    assert sha(weights) == result["checkpoint_sha256"]
    assert manifest[ex + ".pt"] == sha(DATA / (ex + ".pt"))
    archive = torch.load(weights, weights_only=True, mmap=True, map_location="cpu")
    assert archive["spec"] == spec and archive["updates"] == 8000
    assert archive["config_sha256"] == result["config_sha256"]
    run = Dynamic(DATA, spec, "cpu")
    run.model.load_state_dict(archive["state"], strict=True)
    assert run.lite
    folder = OUT / "fields" / spec["id"]
    checked = rd(folder / "receipt.json")["files"]
    evidence = []
    for rid in run.meta["val"]:
        assert sha(DATA / (rid + ".pt")) == manifest[rid + ".pt"]
        path = folder / (rid + ".pt")
        assert sha(path) == checked[rid]
        native = torch.load(path, weights_only=True, map_location="cpu")
        assert native["checkpoint"] == result["checkpoint_sha256"]
        a = load_case(DATA, rid)
        labels = a.pop("targets")
        # No measured solve time or results. No per-case truncation from future data.
        initial_only = {
            "mesh": a["mesh"], "params": a["params"], "route": a["route"],
            "time": 2.0 * torch.arange(run.horizon // 4 + 1), "targets": {},
        }
        assert torch.equal(a["time"][::4].mul(2).round(), initial_only["time"] * 2)
        nominal = run.prediction(initial_only, lambda: None)
        observed = native["displacement_mm"][3::4]
        truth = labels["displacement"][4::4]
        mask = mask_of(a["mesh"], ex)
        fresh = metric(nominal, truth, mask)
        old = metric(observed, truth, mask)
        evidence.append(dict(
            ex=ex, model=spec["model"], id=rid,
            checkpoint=native["checkpoint"], observed_pct=old["relative_pct"],
            nominal_pct=fresh["relative_pct"], nominal_mm=fresh["rmse_mm"],
            difference_pp=fresh["relative_pct"] - old["relative_pct"],
            max_change_mm=float((observed - nominal)[:, mask].abs().max()),
        ))
    print(now(), spec["id"], len(evidence), mean(r["difference_pp"] for r in evidence),
          max(abs(r["difference_pp"]) for r in evidence), flush=True)
    return evidence


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs = receipts()
    manifest = rd(DATA / "ready.json")
    evidence = []
    for model in ("lite-5M", "lite-29M"):
        for ex in EX:
            evidence += compare(ex, *jobs[ex, model], manifest)
    assert len(evidence) == 68
    path = OUT / "nominal_clock.csv"
    table(path, evidence)
    dump(OUT / "nominal_clock.json", dict(
        count=len(evidence), commit=commit(), code=sha(__file__), details=sha(path),
        checked=now(), config=sha(DATA / "ready.json"), split="val", step_ms=2,
    ))
