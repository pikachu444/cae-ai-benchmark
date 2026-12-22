"""Frozen E02 training/validation inference on a single CPU thread. No optimizer steps."""

import hashlib
import sys
from pathlib import Path
import torch
from context import V, sha, now, rd, rows, record, dump, table
from guard34 import PC, D
from local16 import data
from method29 import bind
from shell16 import Shell16
from heldout_check34 import means, read
from independent34 import metric

OUT = V / "out/review35"
C = D / "continuation"
ROOT = data("E02")
MODELS = ("transolver", "meshgraphnet")
BASE = ("zero", "train_mean", "matched_mean")


def evidence():
    assert sha(C / "application.json") == rd(C / "contract.json")["application"]
    app = rd(C / "application.json")
    meta = app["examples"]["E02"]
    ids = meta["train"] + meta["val"]
    assert len(set(ids)) == len(ids) == 46 and len(meta["train"]) == 40
    assert set(meta["files"]) == {i + ".pt" for i in ["E02", *ids]}
    for file, digest in meta["files"].items():
        assert sha(ROOT / file) == digest
    for f in ["shell16.py", "shared16.py", "runner16.py", "dynamic10.py"]:
        path = V / ("src" if f == "dynamic10.py" else "tools/review16") / f
        assert sha(path) == app["files"]["package/src/" + f]
    for f in ["injection29.py", "method29.py"]:
        assert sha(V / "tools/review29" / f) == app["files"][f]
    return app, meta


def captured(k, job):
    path = V / "out/review21" / k
    result = rd(path / "result.json")
    v = rd(path / "verified.json")
    assert sha(path / "verified.json") == job["score"]["verified"]
    assert sha(path / "result.json") == v["result"]
    assert sha(path / "run.json") == result["config_sha256"] == v["config"]
    assert sha(path / "fields.scored.csv") == v["scored"]["detail"]
    assert result["spec"] == job["spec"] and result["run_id"] == job["run_id"]
    assert result["updates"] == 8000 and v["scored"]["split"] == "validation"
    return path, result


def active_jobs():
    book = rd(PC / "owners.json")
    for k, s in rd(C / "roster.json").items():
        if s["ex"] != "E02":
            continue
        j = book["jobs"][k]
        assert j["spec"] == s
        if j["stage"] in ("verified", "investigate") and j.get("score"):
            yield k, j


def field_diff(a, b, mask):
    return float((a[:, mask] - b[:, mask]).abs().max())


def measurements(u, y, mask):
    m = metric(u, y, mask)
    m["frames"] = len(y)
    for step in (1, 2, 3):
        if len(y) >= step:
            m[f"err_{2 * step}ms"] = metric(
                u[step - 1 : step], y[step - 1 : step], mask
            )["relative_pct"]
    m["ref_rms"] = float(y[:, mask].double().square().mean().sqrt())
    return m


@torch.inference_mode()
def run(k, job, app, meta):
    spec = job["spec"]
    dest = OUT / "replay" / k
    p, r = captured(k, job)
    if (dest / "confirmed.json").exists():
        assert rd(dest / "confirmed.json")["result"] == sha(p / "result.json")
        return
    for key in ("fields", "checkpoint"):
        assert sha(p / (key + ".pt")) == r[key + "_sha256"]
    cpu = dict(map_location="cpu", weights_only=True, mmap=True)
    cp = torch.load(p / "checkpoint.pt", **cpu)
    for key in ("config_sha256", "updates", "trace", "spec", "run_id"):
        assert cp[key] == r[key]
    fields = torch.load(p / "fields.pt", **cpu)
    assert list(fields) == meta["val"]
    saved = {
        a["id"]: a for a in rows(p / "fields.scored.csv") if a["model"] == spec["model"]
    }
    assert list(saved) == meta["val"]
    run = record(
        dest,
        dict(
            spec=spec,
            run_id=r["run_id"],
            checkpoint=r["checkpoint_sha256"],
            app=sha(C / "application.json"),
            data=meta["files"]["E02.pt"],
            partition=["train", "val"],
            threads=1,
            normalization="global_z",
        ),
    )
    model = Shell16(ROOT, spec, "cpu", {})
    bind(model, spec, app, meta)
    assert model.meta["train"] == meta["train"] and model.meta["val"] == meta["val"]
    model.model.load_state_dict(cp["state"], strict=True)
    model.model.eval()
    result = []
    for split in ("val", "train"):
        for rid in meta[split]:
            yhat, y, mask = model.field(rid, lambda: None)
            assert torch.isfinite(yhat).all() and len(y) == model.lengths[rid] // 4
            delta = None
            if split == "val":
                held = fields[rid]
                assert (
                    held["config"] == r["config_sha256"]
                    and held["mask"]
                    == hashlib.sha256(mask.numpy().tobytes()).hexdigest()
                )
                assert held["ticks"] == list(range(2, len(y) * 2 + 1, 2))
                delta = field_diff(yhat, held["u_mm"], mask)
                assert delta < 0.005, (rid, delta)
                yhat = held["u_mm"]
            line = measurements(yhat, y, mask)
            if split == "val":
                assert (
                    abs(float(saved[rid]["relative_pct"]) - line["relative_pct"]) < 1e-8
                )
            result.append(
                dict(
                    id=rid, split=split, model=spec["model"], cpu_delta_mm=delta, **line
                )
            )
            print(now(), spec["model"], rid, len(result), flush=True)
    assert model.samples == 0
    table(dest / "cases.csv", result)
    dump(
        dest / "confirmed.json",
        dict(
            at=now(),
            n=len(result),
            run=run["config_sha256"],
            result=sha(p / "result.json"),
            cases=sha(dest / "cases.csv"),
            max_abs_mm=max(v["cpu_delta_mm"] or 0 for v in result),
        ),
    )


def baselines(meta):
    cases = {rid: read("E02", rid)[1:] for rid in meta["train"] + meta["val"]}
    train = []
    for rid in meta["train"]:
        y, mask, x, part, top = cases[rid]
        train.append((y[:, mask].clone(), x.numpy(), part.numpy(), top))
    lines = []
    for rid, (y, mask, x, part, top) in cases.items():
        fields = means(train, len(y), mask, x.numpy(), part.numpy(), top)
        for label, u in dict(zero=torch.zeros_like(y), **fields).items():
            lines.append(
                dict(
                    id=rid,
                    split="train" if rid in meta["train"] else "val",
                    model=label,
                    **measurements(u, y, mask),
                )
            )
    previous = {
        (v["id"], v["model"]): float(v["relative_pct"])
        for v in rows(V / "out/review16/baselines/E02/cases.csv")
    }
    assert len(previous) == 18 and all(
        abs(previous[a["id"], a["model"]] - a["relative_pct"]) < 1e-7
        for a in lines
        if a["split"] == "val"
    )
    root = OUT / "baselines"
    record(
        root,
        dict(
            training=meta["train"], validation=meta["val"], data=meta["files"]["E02.pt"]
        ),
    )
    table(root / "cases.csv", lines)
    dump(
        root / "confirmed.json",
        dict(at=now(), n=len(lines), cases=sha(root / "cases.csv")),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--development-only"]
    torch.set_num_threads(1)
    app, meta = evidence()
    for k, j in active_jobs():
        if j["spec"]["model"] in MODELS:
            run(k, j, app, meta)
    if not (OUT / "baselines/confirmed.json").exists():
        baselines(meta)
