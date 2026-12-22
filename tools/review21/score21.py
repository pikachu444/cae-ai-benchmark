"""CPU-only replay of the common validation scorer on returned Windows fields."""

import math, sys, torch
from pathlib import Path
from context import rd, dump, sha, now
from protocol7 import Progress
from score16 import rescore


def verify(work, app, session):
    cfg = rd(work / "run.json")
    r = rd(work / "result.json")
    state = rd(work / "state.json")
    p = rd(app)
    spec = p["jobs"][work.name]
    assert cfg["session"] == session == r["session"]
    assert r["run_id"] == cfg["run_id"] == state["run_id"]
    assert r["spec"] == cfg["spec"] == spec
    assert r["commit"] == p["commit"] == cfg["commit"]
    assert cfg["manifest"] == sha(app) and cfg["peak"] == p["peak"][spec["model"]]
    assert cfg["margin"] == cfg["available"] - cfg["peak"] >= 500_000_000
    assert state["stage"] == "complete" and state["result_sha256"] == sha(
        work / "result.json"
    )
    assert sha(work / "run.json") == r["config_sha256"] == state["config"]
    cp = work / "checkpoint.pt"
    assert (
        sha(cp) == r["checkpoint_sha256"]
        and sha(work / "fields.pt") == r["fields_sha256"]
    )
    bundle = torch.load(cp, weights_only=True, map_location="cpu", mmap=True)
    assert all(
        bundle[k] == r[k]
        for k in (
            "updates",
            "samples",
            "supervised_times",
            "session",
            "run_id",
            "spec",
            "config_sha256",
            "commit",
            "trace",
        )
    )
    assert bundle["state"] and all(
        torch.isfinite(x).all() for x in bundle["state"].values() if torch.is_tensor(x)
    )
    assert (
        r["updates"] == r["samples"] == state["step"] == 8000
        and r["stopped"] == "fixed_N"
    )
    assert r["trace"] == state["trace"] and len(r["trace"]) == 40
    meter = Progress(
        **{k: p["patience"][k] for k in ("warmup", "window", "threshold_fraction")}
    )
    for i, v in enumerate(r["trace"], 1):
        assert i * 200 == v["step"] == v["samples"] <= v["supervised_times"]
        assert math.isfinite(v["objective"]) and math.isfinite(v["relative_pct"])
        meter.observe(v["step"], v["relative_pct"])
        assert meter.stale == v["stale"]
    assert meter.best_step == r["best_step"] and meter.status() == r["convergence"]
    assert r["supervised_times"] == v["supervised_times"]
    score = rescore(spec["ex"], r, work / "fields.pt", False)
    for a, b in [
        ("case_mm", "rmse_mm"),
        ("case_pct", "relative_pct"),
        ("pooled_mm", "node_rmse_mm"),
    ]:
        assert math.isclose(score[a], r[b], rel_tol=1e-8, abs_tol=1e-12)
    dump(
        work / "verified.json",
        dict(
            at=now(),
            session=session,
            config=sha(work / "run.json"),
            result=sha(work / "result.json"),
            scored=score,
        ),
    )


if __name__ == "__main__":
    assert __debug__ and not torch.cuda.is_available()
    verify(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
