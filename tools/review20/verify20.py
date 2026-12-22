"""Read-only provenance and compatibility check. No SSH, submissions or updates."""

import hashlib, math, statistics, subprocess
from pathlib import Path
from context import V, rd, sha

D = V / "out/review20"
R = V / "out/review10"
RULE = Path(__file__).with_name("policy.json")
POLICY = rd(RULE)


def decide(rss, objective, reference):
    assert all(math.isfinite(x) and x > 0 for x in (rss, objective, reference))
    delta = abs(objective - reference)
    frac = delta / max(abs(reference), POLICY["absolute_floor"])
    matched = delta <= max(
        POLICY["absolute_floor"],
        POLICY["mean_objective_relative_tolerance"] * abs(reference),
    )
    return dict(
        relative_difference_pct=frac * 100,
        compatible=matched,
        eligible=matched and rss <= POLICY["resident_limit_bytes"],
    )


def checkval(rows, ids):
    assert len(rows) == len(ids) == 14 and [r["id"] for r in rows] == ids
    for r in rows:
        assert r["frames"] == 4 and r["sse_mm2"] >= 0
        assert math.isclose(100 * math.sqrt(r["sse_mm2"] / r["ref_mm2"]), r["rel_pct"])
        assert math.isclose(math.sqrt(r["sse_mm2"] / r["components"]), r["rmse_mm"])
    return statistics.mean(v["rel_pct"] for v in rows)


def source(rev, name):
    text = subprocess.check_output(
        ["git", "-C", str(V), "show", f"{rev}:tools/review20/{name}.py"]
    )
    return hashlib.sha256(text).hexdigest()


def verify(m, i):
    root = D / m
    stamps = rd(root / "verified.json")
    for k, n in (("config", "run"), ("result", "result"), ("attempts", "attempts")):
        assert sha(root / (n + ".json")) == stamps[k]
    cfg = rd(root / "run.json")
    result = rd(root / "result.json")
    assert (
        cfg["index"] == i
        and cfg["run_id"] == result["run_id"]
        and result["config"] == stamps["config"]
    )
    assert (
        cfg["purpose"] == "resource_probe_only"
        and cfg["commit"] == POLICY["training_commit"]
    )
    assert cfg["prepared"] == sha(D / "E08.ready.json") and cfg["policy"] == sha(RULE)
    for name, key in [
        ("worker20", "worker"),
        ("probe20", "controller"),
        ("lazy20", "lazy"),
    ]:
        assert source(cfg["launcher"], name) == cfg[key]
    assert (
        result["step"]
        == result["samples"]
        == cfg["limit"]
        == len(result["values"])
        == 200
    )
    assert math.isclose(result["objective"], statistics.mean(result["values"]))
    assert math.isclose(result["updates_per_second"], 200 / result["seconds"])
    assert result["supervised_times"] == (200 if m == "lite-5M" else 3200)
    assert 0 < result["peak_allocated"] <= result["peak_reserved"]
    ids = rd(R / "dynamic/E08.json")["val"]
    assert math.isclose(result["relative_pct"], checkval(result["validation"], ids))
    spec = cfg["spec"]
    assert (
        spec["model"] == m and spec["rate"] == POLICY["rates"][i] and spec["batch"] == 1
    )
    assert spec["seed"] == 41 and spec["updates"] == 8000 and spec["ex"] == "E08"
    if m == "lite-5M":
        oracle = rd(D / "oracle/run.json")
        assert oracle["config"]["spec"] == spec and oracle["config"]["policy"] == POLICY
        assert oracle["source"] == source(oracle["code"], "reference20")
        ref = rd(D / "oracle/reference.json")
        assert math.isclose(ref["objective"], statistics.mean(ref["values"]))
    else:
        f = R / "cae-v16-nemo-impact"
        path = f / "received" / (spec["id"] + ".json")
        assert rd(D / "oracle/kaggle.json")[i]["source"] == sha(path)
        assert rd(path)["spec"] == spec and (f / "verified.json").exists()
        ref = rd(path)["trace"][0]
    assert (
        ref["step"] == 200
        and ref["samples"] == 200
        and ref["supervised_times"] == result["supervised_times"]
    )
    rows = rd(root / "attempts.json")
    assert rows[-1]["returncode"] == 0 and all(s["returncode"] == 75 for s in rows[:-1])
    rss = max(x["peak_working_set"] for x in rows)
    paged = max(x["peak_pagefile"] for x in rows)
    assert (
        rss >= result["peak_working_set"] > 0 and paged >= result["peak_pagefile"] > 0
    )
    return dict(
        model=m,
        rss=rss,
        paged=paged,
        gpu=result["peak_allocated"],
        rate=result["updates_per_second"],
        seconds=result["seconds"],
        free_min=result["min_available"],
        cpu_or_kaggle=ref["objective"],
        loss=result["objective"],
        val=result["relative_pct"],
        reference_val=ref["relative_pct"],
        start=result["started"],
        end=result["ended"],
        **decide(rss, result["objective"], ref["objective"]),
    )


def all_results():
    check = rd(D / "E08.ready.json")
    assert check["package"] == sha(D / "kaggle.zip") == POLICY["application_sha256"]
    assert (
        check["dataset"]
        == rd(R / "datasets/dynamic/receipt.json")["sha256"]
        == POLICY["data_sha256"]
    )
    assert sha(R / "dynamic/ready.json") == POLICY["manifest_sha256"]
    assert check["train"] == 112 and check["validation"] == 14 and check["files"] == 127
    results = [verify(m, i) for i, m in enumerate(POLICY["ordered_models"])]
    assert all(x["end"] < y["start"] for x, y in zip(results, results[1:]))
    return results


if __name__ == "__main__":
    assert __debug__
    for result in all_results():
        print(result)
