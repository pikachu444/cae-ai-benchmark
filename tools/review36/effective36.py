"""Read the two signed claim books as a single one-slot ETA. Do not write either book."""

from copy import deepcopy
from context import V, rd, sha, dump, now, commit
from forecast34 import envelope, speed
from revision36 import (
    ROOT, BOOK, CONTRACT, MAIN, GEO, PC, D, PLAN, SIGN, CURRENT, SUB, MAP, project, validate
)


def view():
    parent = rd(BOOK)
    assert sha(PLAN) == rd(SIGN)["roster"]
    if "revision36" in parent:
        mark = rd(CONTRACT)
        assert parent["revision36"]["contract"] == sha(CONTRACT)
        assert mark["links"] == sha(MAP) and mark["roster"] == sha(CURRENT)
        assert mark["decision"] == sha(D/"decision.json")
        assert rd(D/"decision.json")["decision"] == "adopt"
        book = project(parent, rd(MAP), rd(SUB))
        plan = rd(CURRENT)
    else:
        book, plan = parent, rd(PLAN)
    assert len(validate(book, plan)) == 102
    return book, plan


def estimate(book, plan, at, weights, sizes, factor, read):
    q = deepcopy(book)
    active = None
    pending = []
    for k, s in plan.items():
        row = q["jobs"][k]
        if row["owner"] != "pc":
            continue
        if row["stage"] in ("measuring", "profiled", "parked"):
            # Count the profile as zero progress until the main resume is confirmed.
            row["stage"] = "reserved"
        elif row["stage"] == "training":
            snapshot, scored = read(k, row)
            assert snapshot["run_id"] == row["run_id"]
            if scored:
                assert snapshot["step"] == s["updates"]
                # This receipt still awaits the parent ledger's close_wave. Give
                # it zero remaining cost; break out this category below.
                row["stage"] = "verified"
                pending.append(k)
            else:
                assert active is None, "two non-terminal claims"
                active = {"key": k, "state": snapshot}
    result = envelope(plan, q, at, weights, sizes, factor, active, fe=0)
    if pending:
        result["counts"]["verified"] -= len(pending)
        result["counts"]["awaiting_ledger"] = len(pending)
    assert sum(result["counts"].values()) == len(plan)
    result.update(pending=pending, current=active and active["key"],
                  step=active and active["state"]["step"],
                  geo_remaining=sum(plan[t["id"]]["model"] == GEO for t in result["tasks"]))
    return result


def state(k, row):
    base = MAIN if k.startswith("rms36-") else ROOT
    snap = rd(base/"current.json")
    r = snap["states"][k]
    assert snap["known"] and r["job"]["run_id"] == row["run_id"]
    receipt = base/"claims"/k/"result.json"
    if receipt.is_file():
        assert not snap["active"] and snap["terminal"]["results"][k]["stage"] == "complete"
        digest = rd(receipt)
        assert digest["verified"] == sha(V/"out/review21"/k/"verified.json")
        assert digest["run_id"] == row["run_id"]
    return r["state"], receipt.is_file()


def snapshot():
    q, plan = view()
    result = estimate(q, plan, now(), rd(PC/"summary.json")["forecast"]["per_update"],
                      rd(V/"out/review22/mesh/sizes.json"), speed(), state)
    result.update(source=sha(__file__), code=commit(),
                  revision=q.get("revision36", {}).get("contract"))
    dump(D/"forecast-effective.json", result)
    return result


if __name__ == "__main__":
    print({k: v for k, v in snapshot().items() if k != "tasks"})
