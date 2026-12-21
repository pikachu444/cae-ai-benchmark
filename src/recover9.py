"""Check the five completed validation files, recover one interrupted validation without retraining."""

from context import V, rd, sha, dump, record, commit
from protocol7 import json_sha
from pilot9 import Trial
import torch, statistics, time, math

root = V / "out/review9"
old = root / "cae-p1-search-shared-v9"
dest = root / "carry"


def recover():
    f = old / "received"
    launch = rd(old / "run.json")
    plan = launch["config"]["plan"]
    history = []
    assert (
        rd(old / "closed.json")["restored"]
        and rd(old / "terminal.json")["state"] == "complete"
    )
    for gpu, queue in enumerate(plan["slots"]):
        for spec in queue[:3]:
            p = f / (spec["id"] + ".json")
            if spec["id"] == "meshgraphnet_ar-E10-2":
                assert not p.exists()
                continue
            row = rd(p)
            assert (
                row["spec"] == spec
                and row["updates"] == 800
                and row["config_sha256"] == json_sha([plan, spec])
            )
            assert (
                row["commit"] == launch["code"]
                and row["run_id"] == plan["run_id"]
                and row["slot"] == gpu
            )
            assert [x["id"] for x in row["validation"]] == rd(
                root / "prepared/E10.json"
            )["val"]
            assert math.isclose(
                row["relative_pct"],
                statistics.mean(x["rel_pct"] for x in row["validation"]),
            )
            history.append(row)
    assert len(history) == 5 and len(list(f.glob("*-E*.json"))) == 5
    chk = f / "gpu0/last.pt"
    saved = torch.load(chk, weights_only=True, map_location="cpu")
    spec = saved["spec"]
    assert spec == plan["slots"][0][2] and spec["id"] == "meshgraphnet_ar-E10-2"
    assert saved["updates"] == len(saved["losses"]) == 800 and saved[
        "config_sha256"
    ] == json_sha([plan, spec])
    assert (
        saved["session"] == rd(f / "identity.json")["session"]
        and saved["commit"] == launch["code"]
    )
    assert not (dest / "verified.json").exists()
    record(
        dest / "by_case",
        dict(
            source=sha(chk),
            policy=sha(V / "conf/decision_v9.json"),
            spec=spec,
            device="cpu",
            updates=0,
        ),
    )
    t = Trial(root / "prepared", spec, "cpu")
    t.model.load_state_dict(saved["state"], strict=True)
    start = time.monotonic()
    result = []
    for rid in list(t.meta["val"]):
        # The model and validation objective are unchanged. Keep each finished case
        # durable across host disconnects and validate only one design at a time.
        t.meta = dict(t.meta, val=[rid])
        (metrics,) = t.validation(lambda: None)
        assert metrics["id"] == rid
        dump(dest / "by_case" / (rid + ".json"), metrics)
        result.append(metrics)
        print("verified", rid, metrics["rel_pct"], flush=True)
    logs = list(
        map(
            __import__("json").loads, (f / "gpu0/events.jsonl").read_text().splitlines()
        )
    )
    first = min(
        x["unix"] for x in logs if x["event"] == "continue" and x["step"] >= 1600
    )
    end = max(x["unix"] for x in logs if x["event"] == "continue" and x["step"] == 2400)
    row = dict(
        **rd(f / "gpu0/runtime.json"),
        spec=spec,
        updates=800,
        samples=800,
        supervised_times=800,
        validation=result,
        validation_s=time.monotonic() - start,
        validation_device="oracle_cpu",
        validation_commit=commit(),
        validation_checkpoint_sha=sha(chk),
        validation_updates=0,
        seconds=None,
        peak_mib=None,
        started=first,
        ended=end,
        timing_note="bounded by controller timestamps only",
        config_sha256=saved["config_sha256"],
        relative_pct=statistics.mean(x["rel_pct"] for x in result),
        rmse_mm=statistics.mean(x["rmse_mm"] for x in result),
    )
    dump(dest / (spec["id"] + ".json"), row)
    history.append(row)
    dump(dest / "verified.json", history)
    for r in history:
        print(r["spec"]["id"], r["relative_pct"], r["rmse_mm"], flush=True)


if __name__ == "__main__":
    recover()
