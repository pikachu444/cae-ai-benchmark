"""Prepare a permanent K2 fence. Importing this module, or a dynamic verdict, cannot stop a kernel."""

from context import V, sha, rd, dump, now, commit
from assign28 import F, NAME, ROSTER, authorize
from lane25 import locked
from operator8 import reads, status
from routing26 import validate
from global29 import D
import time


def applicable(ledger, plan, proof):
    assert (
        proof["wave"] == NAME
        and proof["reservation"] == ledger["secondary28"]["reservation"]
    )
    assert proof["released_code"] and proof["reason"] and proof["affected"]
    assert (
        proof["track"] == "p2_phone"
        and proof["old_manifest"] == plan["data"]["manifest"]
    )
    assert set(proof["affected"]) <= set(ledger["secondary28"]["ids"])
    assert all(ledger["jobs"][k]["spec"]["ex"] == "09" for k in proof["affected"])
    return authorize(ledger, rd(ROSTER), plan)


def stopped(remote, history, local, stop_at):
    assert remote == "queued" and local["state"] == "STOP"
    assert local["issued_unix"] + 3 >= stop_at
    assert all(r["state"] == "STOP" for r in history)
    assert sum(r["issued_unix"] == local["issued_unix"] for r in history) == 1
    return True


def release(ledger, plan, proof):
    applicable(ledger, plan, proof)
    old = ledger.pop("secondary28")
    changes = {}
    for k in old["ids"]:
        row = ledger["jobs"][k]
        assert row.pop("k2_session") == plan["run_id"]
        row.update(
            owner="pc", stage="diagnose" if k in proof["affected"] else "reserved"
        )
        changes[k] = dict(
            stage=row["stage"], next_id="r29-" + k if k in proof["affected"] else k
        )
    old.update(at_recall=now(), replacements=changes, decision=proof)
    ledger["archived_k2"] = old
    validate(ledger, rd(ROSTER))
    return changes


def fence_and_transfer(decision):
    import ast
    from control7 import PrivateFlag

    assert __debug__ and decision == D / "phone-superseded.json"
    proof = rd(decision)
    plan = rd(F / "run.json")["config"]["plan"]
    script = F / "private/probe.py"
    assert sha(script) == rd(F / "attempt.json")["source"]
    with locked() as q:
        applicable(q, plan, proof)
        previous = status(NAME)
        if previous not in ("queued", "pending", "running"):
            raise RuntimeError("unknown or terminal; reconcile remote artifacts first")
        stamp = time.time()
        with (F / "STOP").open("x") as stream:
            stream.write(str(stamp))
        dump(
            D / "stop.json",
            dict(
                at=now(),
                stamp=stamp,
                proof=sha(decision),
                code=commit(),
                state=previous,
            ),
        )
        if previous != "queued" or reads(F):
            return "retain until terminal and collection"
        # Independent local proof only. It is not a read from the queued kernel.
        with script.open() as stream:
            auth = ast.literal_eval(stream.readline().split("=", 1)[1])
        response = PrivateFlag(*auth)._fetch()
        dump(D / "operator-only.json", response)
        assert response["run_id"] == plan["run_id"]
        stopped(status(NAME), reads(F), response, stamp)
        return release(q, plan, proof)
