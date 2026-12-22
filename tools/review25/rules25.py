"""Quota and ownership for two GPU sessions. Keep unfinished historical submissions fenced."""

from lane25 import locked, OUT, LEDGER, JOBS, rd, sha, now, dump, baseline
from lane24 import CRASH
from guard24 import K, proof
from gate16 import read_scores
from operator8 import quota
from schedule19 import inventory
from math import floor
from copy import deepcopy
from memory25 import assessment

RESERVE = 3600
ORDER = ("E08", "E07", "E10")
NAME = "cae-v16-r25-secondary"


def room(budget, planned):
    assert all(0 <= float(budget[k]) for k in ("allowed_s", "used_s", "reserved_s"))
    return max(
        0,
        floor(
            budget["allowed_s"]
            - budget["used_s"]
            - budget["reserved_s"]
            - RESERVE
            - sum(planned.values())
        ),
    )


def validate(ids, book, quota_now, plans, seconds, actual_owner, stage):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("missing or duplicate ID")
    if stage not in ("submission", "start"):
        raise ValueError("phase")
    others = {n: v for n, v in plans.items() if n != NAME}
    if len(others) >= 2 or seconds <= 0 or seconds > room(quota_now, others):
        raise ValueError("capacity")
    if stage == "start" and plans.get(NAME) != seconds:
        raise ValueError("reservation")
    if stage == "submission" and NAME in plans:
        raise ValueError("already submitted")
    for key in ids:
        row = book["jobs"][key]
        if (
            row["owner"] != actual_owner
            or row["stage"] not in ("reserved", "next_kaggle", "queued")
            or key in CRASH
        ):
            raise ValueError("assignment")
        if row.get("score") or key in book.get("completed", []):
            raise ValueError("completed")
    return True


def migrate(input_book, previous):
    q = deepcopy(input_book)
    fit = {"transolver", "meshgraphnet", "lite-5M"}
    failed = set()
    for spec in JOBS.values():
        row = q["jobs"][spec["id"]]
        if spec["model"] == "lite-5M":
            continue
        cost = row["cost"]
        decision = assessment(
            cost["pause_s"], cost["wall_s"], cost["ratio"], cost["ratio"] is not None
        )
        assert decision == cost["decision"]
        if decision == "fit":
            fit.add(spec["model"])
        else:
            failed.add(spec["model"])
    for result in previous:
        k = result["id"]
        if k not in q["jobs"]:
            q["jobs"][k] = dict(
                spec=result["spec"],
                owner="kaggle-verified",
                stage="verified",
                score=result["score"],
            )
    gate = baseline()["matched_mean"]
    held = set()
    for r in q["jobs"].values():
        if (
            r["spec"]["ex"] == "E08"
            and "score" in r
            and float(r["score"]["case_pct"]) >= gate
        ):
            held.add(r["spec"]["model"])
    for key, row in q["jobs"].items():
        s = row["spec"]
        m = s["model"]
        if (
            row["stage"] in ("verified", "investigate", "training", "probe")
            or row["owner"] == "k1-stop"
        ):
            continue
        if s["role"] == "main" and m in fit and row["owner"] == "waiting":
            row["owner"] = "pc"
        if m in held and s["ex"] != "E08":
            row["stage"] = "diagnose"
        elif m in failed and s["role"] == "main" and s["ex"] in ORDER:
            if key in CRASH:
                continue
            assert row["owner"] in ("waiting", "pc")
            row["owner"] = "k2"
    q.update(fit=sorted(fit), failed=sorted(failed), held=sorted(held))
    return q


def next_kernel(q):
    tasks = []
    for ex in ORDER:
        for key, r in q["jobs"].items():
            if (
                r["owner"] == "k2"
                and r["spec"]["ex"] == ex
                and r["stage"] in ("reserved", "next_kaggle")
            ):
                assert (
                    r["spec"]["id"] == key
                    and key not in CRASH
                    and r["spec"]["model"] in q["failed"]
                )
                tasks.append(key)
    return tasks


def apply():
    assert (OUT / "measured.json").exists() and not (OUT / "allocation.json").exists()
    full, _ = inventory()
    bykey = {r["id"]: r for r in full}
    history = [
        dict(id=r["id"], spec=bykey[r["id"]], score=r)
        for r in read_scores("cae-v16-nemo-impact")
    ]
    live = proof()
    plans = (
        {} if live["terminal"] else {K.name: rd(K / "run.json")["config"]["seconds"]}
    )
    budget = quota()
    with locked() as book:
        new = migrate(book, history)
        assert {
            k: r["spec"] for k, r in new["jobs"].items() if r["spec"]["role"] == "main"
        } == bykey
        ids = next_kernel(new)
        evidence = dict(
            time=now(),
            source=sha(__file__),
            measured=sha(OUT / "measured.json"),
            kernel1=live,
            plans=plans,
            quota=budget,
            capacity_seconds=room(budget, plans),
            priority=ids,
            fit=new["fit"],
            failed=new["failed"],
            held=new["held"],
        )
        book.update(new)
    dump(OUT / "allocation.json", dict(evidence, owner_sha=sha(LEDGER)))
    print(evidence)


if __name__ == "__main__":
    apply()
