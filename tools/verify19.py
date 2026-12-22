"""Read-only R19 evidence and launch inventory check. No remote access or writes."""

import sys
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base / f) for f in ("review19", "decision16", "review16")]
from schedule19 import OUT, PREVIOUS, R, CHECK, code, inventory, schedule, evidence
from context import sha, rows, rd
from gate16 import read_scores


def verify():
    assert __debug__
    journal = rd(OUT / "run.json")
    tests = rd(OUT / "tested.json")
    assert tests["pass"] and tests["code"] == code() == journal["config"]["code"]
    assert sha(OUT / "tested.json") == journal["config"]["test"]
    assert sha(OUT / "manifest.json") == tests["spec"] == journal["config"]["schedule"]
    assert rd(OUT / "manifest.json") == {k: [g, j] for k, (g, j) in schedule().items()}
    assert evidence() == tests["trace"]
    for name, t in tests["tests"].items():
        log = OUT / (name + ".log")
        assert t["log"] == sha(log) and f"Ran {t['count']} tests" in log.read_text()
    for r in rows(OUT / "geo/diagnostic.csv"):
        assert all(
            float(r[q]) > 0
            for q in (
                "global_params",
                "global_gauges",
                "node_material",
                "node_thickness",
                "velocity",
                "mass",
                "friction",
                "thickness",
                "material",
            )
        )
        assert float(r["device_pct"]) < 0.25 and float(r["repeat_pct"]) == 0
    ar = rows(OUT / "ar/trace.csv")
    for r in ar:
        assert float(r["design_grad"]) > 0 and float(r["time_grad"]) > 0
        assert 0 < float(r["first"]) < float(r["middle"]) < float(r["last"]) < 1
    assert sum(int(r["steps"]) for r in ar) == 30
    full, kept = inventory()
    wanted = {j["id"] for j in full}
    count = 0
    for n in [*PREVIOUS, *schedule()]:
        f = R / n
        if not (f / "verified.json").exists():
            continue
        for r in read_scores(n):
            if n == CHECK:
                assert int(r["updates"]) == 800
                continue
            assert int(r["updates"]) == 8000
            wanted.remove(r["id"])
            count += 1
    assert len(wanted) + count == 102
    print(
        "OK",
        sum(t["count"] for t in tests["tests"].values()),
        "tests, Geo 3/3, AR 30/30",
    )
    print(
        "prior",
        len(kept),
        "new schedule",
        len(full) - len(kept),
        "diagnostics",
        len(schedule()[CHECK][1]),
        "main verified",
        count,
    )


if __name__ == "__main__":
    verify()
