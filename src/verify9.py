"""Read-only cross-check for the leader. Never contacts Kaggle, reads independent labels or dispatches."""

from context import V, rows, rd, sha
import json, math, statistics, argparse, hashlib
from plan9 import choose, control
from protocol7 import json_sha

ROOT = V / "out/review9"
SLOT = ROOT / "cae-p1-search-rest-v9"


def receipt(p):
    r = rd(p / "run.json")
    assert (
        r["config_sha256"]
        == hashlib.sha256(
            json.dumps(r["config"], sort_keys=True, default=str).encode()
        ).hexdigest()
    )
    return r


def verify(complete=False):
    proof = ROOT / "cae-p1-ar-clock-v9"
    config = receipt(proof)
    measure = rd(proof / "received/timing.json")
    assert (
        measure["run_id"] == config["config"]["plan"]["run_id"]
        and measure["commit"] == config["code"]
    )
    assert (
        measure["steps"] == 60
        and not measure["failures"]
        and measure["reason"] == "measured"
    )
    avg = statistics.mean(
        statistics.median(r["seconds"][4:]) for r in measure["results"]
    )
    p = rd(proof / "priority.json")
    others = [
        float(row["median_s"])
        for f in (V / "out/review8").glob("cae-p1-*-clock-v8/timing.csv")
        for row in rows(f)
    ]
    assert (
        len(others) == 18
        and math.isclose(avg, p["ar_s"])
        and math.isclose(p["others_s"], statistics.mean(others))
    )
    assert (avg > 3 * statistics.mean(others)) == p["last"] and 0 < p["delta_s"] <= 1080
    policy = rd(V / "conf/decision_v9.json")
    runs = receipt(SLOT)
    plan = runs["config"]["plan"]
    assert (
        runs["config"]["policy"] == policy and not policy["approval"]["full_training"]
    )
    assert plan["stage"] == "lr" and plan["policy_sha"] == sha(
        V / "conf/decision_v9.json"
    )
    assert plan["stop_every"] == 10 and len(plan["slots"]) == 2 and plan["n"] == 800
    for folder in [proof, SLOT, ROOT / "cae-p1-search-v9"]:
        assert sha(folder / "private/probe.py") == rd(folder / "attempt.json")["source"]
        assert rd(folder / "private/kernel-metadata.json")["is_private"]
    prior = ROOT / "cae-p1-search-v9"
    events = list(
        map(json.loads, (prior / "received/events.jsonl").read_text().splitlines())
    )
    assert (
        events[-1]["event"] == "stopped"
        and events[-1]["step"] == 0
        and len(events) == 2
    )
    assert rd(prior / "run.json")["config"]["plan"]["slots"] == plan["slots"]
    assert plan["data"] == rd(ROOT / "bundle/receipt.json")
    assert sha(ROOT / "prepared/ready.json") == plan["data"]["manifest"]
    registered = {
        r["run_id"]: r["split"]
        for r in rows(V / "conf/index.csv")
        if r["run_id"][:3] in policy["lr"]["examples"]
        and r["split"] in ["train", "val"]
    }
    assert len(registered) == 299
    found = {}
    for ex in policy["lr"]["examples"]:
        for split in ("train", "val"):
            a = rd(ROOT / "prepared" / (ex + ".json"))[split]
            for k in a:
                assert k not in found
                found[k] = split
            assert rd(ROOT / "coverage.json")[ex][split]["counts"][2] == 0
    assert registered == found and list(found.values()).count("train") == 265
    slots = plan["slots"]
    jobs = [r for q in slots for r in q]
    expected = {
        (n, e, a * m)
        for n, a in policy["lr"]["anchors"].items()
        for e in policy["lr"]["examples"]
        for m in policy["lr"]["multipliers"]
    }
    assert len(jobs) == len(expected) == len({r["id"] for r in jobs}) == 63
    assert {(r["model"], r["ex"], r["rate"]) for r in jobs} == expected
    assert all(
        r["role"] == "lr"
        and r["updates"] == 800
        and r["seed"] == 41
        and r["batch"] == 1
        for r in jobs
    )
    for ex, tag in [("E8", "c65f83423d"), ("E9", "24cad2ab51")]:
        folder = ROOT / "td" / tag
        assert receipt(folder)["code"].startswith(tag)
        a = rd(folder / (ex + ".json"))
        assert a["material_train"] == 180 and a["max_morph_error_mm"] < 1.0e-5
        assert all(
            x["min_det"] > 0 and "_train_" in x["case"] for x in a["reference_checks"]
        )
        assert (
            a["diagnostic"]["fixed_error_mm"] == 0
            and a["diagnostic"]["min_J"] > 0
            and not a["diagnostic"]["solved"]
        )
    assert all(
        abs(x["pressure_N"] + x["reaction_N"]) < 0.00004 and x["work_ratio"] < 1.0e-6
        for x in rd(folder / "resolution.json")
    )
    print(
        "AR, split, FIG, TD, allocation and stop checks pass",
        list(map(len, slots)),
        runs["code"],
    )
    result = SLOT / "received"
    if not (result / "complete.json").exists():
        print("No certified selection", rd(SLOT / "progress.json"))
        if complete:
            raise RuntimeError("waiting for all 63 plus range control")
        return
    assert (
        rd(SLOT / "closed.json")["restored"] and rd(SLOT / "remote.json")["is_private"]
    )
    summary = rd(result / "complete.json")
    assert summary["run_id"] == plan["run_id"] and summary["commit"] == runs["code"]
    records = rd(ROOT / "carry/verified.json")
    prior = ROOT / "cae-p1-search-shared-v9"
    assert records == rd(ROOT / "carry/verified.json") and len(records) == 6
    for x in records:
        assert x["config_sha256"] == json_sha(
            [rd(prior / "run.json")["config"]["plan"], x["spec"]]
        )
        assert x["updates"] == 800 and x["samples"] == 800
        source = prior / "received" / (x["spec"]["id"] + ".json")
        if not source.exists():
            source = ROOT / "carry" / source.name
            assert x["validation_checkpoint_sha"] == sha(
                prior / "received/gpu0/last.pt"
            )
        assert rd(source) == x

    def verify_trial(spec, gpu):
        entry = rd(result / (spec["id"] + ".json"))
        assert spec == entry["spec"] and entry["samples"] == entry["updates"] == 800
        assert entry["config_sha256"] == json_sha([plan, spec])
        assert (
            entry["slot"] == gpu
            and entry["worker"] == rd(result / f"gpu{gpu}/identity.json")["session"]
        )
        for k in ("run_id", "commit", "session"):
            assert entry[k] == summary[k]
        ids = [v["id"] for v in entry["validation"]]
        assert ids == rd(ROOT / "prepared" / (spec["ex"] + ".json"))["val"]
        assert math.isclose(
            statistics.mean(v["rel_pct"] for v in entry["validation"]),
            entry["relative_pct"],
        )
        return entry

    for i, q in enumerate(slots):
        records.extend(verify_trial(spec, i) for spec in q[3:])
    selection = choose(policy, records)
    assert json.loads(json.dumps({"figconvunet": selection["figconvunet"]})) == rd(
        result / "selection.json"
    )
    original = verify_trial(control(selection), 0)
    assert original["started"] >= max(r["ended"] for r in records)
    print(
        "confirmed 63/63 and original FIG range",
        {k: v["rate"] for k, v in selection.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    verify(parser.parse_args().complete)
