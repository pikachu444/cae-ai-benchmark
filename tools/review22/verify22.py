"""Read the live register and reproduce the report snapshot without starting a job."""

from pathlib import Path
import sys

tools = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(tools / p)
    for p in ("review21", "review20", "review19", "decision16", "review16", ".")
]
from assign22 import WANTED, HEAVY, Y, active
from owners21 import L, R, PLAN, ALL
from forecast22 import compute
from queue21 import public_name
from register22 import PC, KG, RUNS
from schedule19 import PREVIOUS
from context import rd, rows, sha, V
from collections import Counter


def verify():
    ledger = rd(L)
    split = rd(Y / "split.json")
    assert set(WANTED) == set(split["pc"])
    prior = set(split["protected"])
    later = set(split["kaggle"])
    assert not prior & later and not (prior | later) & set(WANTED)
    assert len(prior | later | set(WANTED)) == 108
    assert all(ALL[k]["model"] in HEAVY for k in later)
    submitted = set()
    for name in [*PREVIOUS, *map(public_name, rd(PLAN))]:
        f = R / name
        if not (f / "attempt.json").exists():
            continue
        for s in sum(rd(f / "run.json")["config"]["plan"]["slots"], []):
            assert s["id"] in prior | later and s["id"] not in submitted
            submitted.add(s["id"])
    assert prior <= submitted
    assert set(WANTED).isdisjoint(sum(ledger["remaining_for_kaggle"].values(), []))
    assert all(ledger["claims"][k]["owner"] in ("pc", "pc-reserved") for k in WANTED)
    records = rows(Y / "validation.csv")
    assert len(records) == len({x["id"] for x in records})
    for row in records:
        path = RUNS / row["id"]
        run = rd(path / "run.json")
        assert run["machine"] == row["machine"] == (PC if row["id"] in WANTED else KG)
        assert sha(V / run["source"]) == run["source_sha256"]
        assert rows(path / "validation.csv")[0]["machine"] == row["machine"]
        assert row["role"] == "main" and int(row["updates"]) == 8000
    results = rd(Y / "tests.json")
    for name, obj in results["tests"].items():
        assert sha(Y / (name + ".log")) == obj["sha"]
    assert compute(rd(Y / "evidence/input.json")) == rd(Y / "evidence/eta.json")
    print(
        "tests",
        results["count"],
        "PC reserved or assigned",
        len(WANTED),
        "Kaggle main",
        102 - len(WANTED),
    )
    print(
        "verified",
        dict(Counter(r["machine"] for r in records)),
        "active laptop",
        active(ledger),
    )
    print("verified distinct IDs, hardware fields and forecast")


if __name__ == "__main__":
    assert __debug__
    verify()
