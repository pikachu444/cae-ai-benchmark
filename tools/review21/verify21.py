"""Read-only check of signed inputs, first laptop launch, live ownership and forecast."""

import sys
from pathlib import Path

base = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(base / x) for x in ("review20", "review19", "decision16", "review16")
]
sys.path.append(str(base))
from context import rd, sha
from owners21 import O, APP, PLAN, ALL, L, FIXED, refresh, R
from extend21 import K, OUT
from queue21 import sources, public_name
from outlook21 import simulate


def main():
    cfg = rd(APP)
    assert cfg["commit"] == FIXED and sha(APP) == rd(O / "release.json")["manifest"]
    test = rd(O / "tests.json")
    assert test["sources"] == sources()
    for k, row in test["proof"].items():
        assert row["sha"] == sha(O / (k + ".log"))
    assert "Ran 2 tests" in (O / "replay.log").read_text() and (
        O / "replay.log"
    ).read_text().strip().endswith("OK")
    print("tests", sum(row["passed"] for row in test["proof"].values()) + 2)
    ledger = rd(L)
    assert (
        sha(PLAN) == ledger["original"] and sha(O / "release.json") == ledger["release"]
    )
    held = ledger["remaining_for_kaggle"]
    refresh(ledger)
    assert held == ledger["remaining_for_kaggle"]
    first = rd(O / "forecast-start.json")
    key = first["claim"]
    job = rd(O / key / "started.json")
    assert job == first["pc"]["job"] and job["manifest"] == sha(APP)
    assert job["spec"] == ALL[key] == cfg["jobs"][key] and job["commit"] == FIXED
    assert job["available"] - job["peak"] == job["margin"] >= 500_000_000
    assert job["peak"] == cfg["peak"]["transolver"] and job["spec"]["ex"] == "E01"
    assert ledger["claims"][key]["session"] == job["session"]
    pc = {k for k, r in ledger["claims"].items() if r["owner"] == "pc"}
    assert key in pc and not pc.intersection(sum(held.values(), []))
    assert sum(not ledger["claims"][k].get("verified") for k in pc) <= 1
    seen = set()
    for name in rd(PLAN):
        w = R / public_name(name)
        if not (w / "attempt.json").exists():
            continue
        for s in sum(rd(w / "run.json")["config"]["plan"]["slots"], []):
            ident = s["id"]
            assert (
                ident not in seen | pc
                and s == ALL[ident]
                and ledger["claims"][ident]["session"] == name
            )
            seen.add(ident)
    print(
        "laptop",
        len(pc),
        "Kaggle follow-up submitted",
        len(seen),
        "remaining",
        sum(map(len, held.values())),
    )
    assert rd(OUT / "run.json")["config"]["previous"] == sha(K / "run.json")
    assert (
        rd(OUT / "confirmed.json")["heartbeat"] == "RUN"
        and not (OUT / "error.json").exists()
    )
    assert not (O / "kg-issue.json").exists()
    results = rd(O / "forecast.json")
    assert (
        sha(O / "forecast-start.json") == results["snapshot"]
        and sha(base / "review21/outlook21.py") == results["source"]
    )
    for x in results["scenarios"]:
        assert x == simulate(
            first, x["continuous"], x["scale"], x["queue_hours"] * 3600
        )
    print("forecast scenarios", len(results["scenarios"]))
    print(rd(O / "pc.json")["message"])


if __name__ == "__main__":
    assert __debug__
    main()
