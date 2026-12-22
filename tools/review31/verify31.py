"""Read-only checks of the notebook and mechanical audit receipts. No independent field access."""

from statistics import median
from context import V, sha, rd, rows
from pathlib import Path
import math, sys

R = V / "out/review30"
S = V / "out/review31"


def artifact(rel, source):
    root = R / rel
    entry = rd(root / "run.json")
    assert entry["code"].startswith(Path(rel).name)
    assert entry["source"] == sha(V / "tools/review30" / source)
    return root


def td():
    folder = artifact("equilibrium/ff87ca57f5", "equilibrium30.py")
    for ex in ("E8", "E9"):
        receipt = rd(folder / (ex + ".json"))
        path = folder / (ex + ".csv")
        assert sha(path) == receipt["evidence"]
        data = rows(path)
        assert len(data) == len({row["key"] for row in data}) == 180
        assert all(row["key"].startswith(ex + "_train_") for row in data)
        assert all(float(x["r_ratio"]) > 0.01 for x in data)
        if ex == "E9":
            assert max(float(x["solver_balance"]) for x in data) < 3.2e-6
        print(
            ex,
            "residual/initial",
            median(float(x["r_ratio"]) for x in data),
            "reference",
            median(float(x["ref_r_ratio"]) for x in data),
        )
        root = next((R / "continuation" / ex).glob("*/run.json")).parent
        artifact(root.relative_to(R), "continue30.py")
        activity = root / ex
        f = activity / "work.csv"
        if not f.exists():
            continue
        points = rows(f)
        for v in points:
            step = v["cycle"]
            d = activity / ("check" + step + ".csv")
            assert (
                sha(d) == v["details"]
                and sha(activity / ("weights" + step + ".pt")) == v["checkpoint"]
            )
            details = rows(d)
            assert len(details) == 180 and float(v["min_J"]) > 0
            assert sum(
                float(q["delta"]) <= 0.001 and float(q["r_ratio"]) <= 0.01
                for q in details
            ) == int(v["passed"])
            assert (
                abs(float(v["median_r"]) - median(float(q["r_ratio"]) for q in details))
                < 1.0e-10
            )
        print(
            ex,
            "extra iterations",
            sum(int(x["iterations"]) for x in points),
            "passed",
            v["passed"],
            "median",
            v["median_r"],
            "change",
            v["median_change"],
        )


def c_solver():
    root = artifact("static/e489083b00", "static30.py")
    manifest = rd(root / "finished.json")
    assert sha(root / "pressure.csv") == manifest["pressure"]
    assert sha(root / "thermal.json") == manifest["thermal"]
    pressure = rows(root / "pressure.csv")
    assert len(pressure) == 180 and all(x["compatible"] == "False" for x in pressure)
    print(
        "C E9 nominal/follower shift",
        median(float(x["relative_shift"]) for x in pressure),
    )
    setup = artifact("applicability/eb354dab1d", "applicability30.py")
    assert sha(setup / "check.csv") == rd(setup / "finished.json")["checks"]
    details = rows(setup / "check.csv")
    assert len(details) == 120 and all(x["split"] in ("train", "val") for x in details)
    for ex, n in zip(["01", "02", "09"], [38, 10, 40], strict=True):
        sample = [d for d in details if d["ex"] == ex]
        assert len(sample) == 40 and len({d["topology"] for d in sample}) == n
    original = artifact("contact/093f07b71f", "failure30.py")
    assert sha(original / "trace.csv") == rd(original / "finished.json")["digest"]
    failures = rows(original / "trace.csv")
    assert len(failures) == 8 and all(
        x["cycles"] == "0" and math.isnan(float(x["energy_ratio"])) for x in failures
    )
    build = artifact("hinges/d112431f1e", "hinge30.py")
    assert sha(build / "trace.csv") == rd(build / "finished.json")["sha"]
    assert not rd(build / "finished.json")["adopted"]
    results = rows(build / "trace.csv")
    passed = [v for v in results if v["trigger"] == "short_pass" and v["rc"] == "0"]
    assert len(results) == 80 and len(passed) == 4
    assert all(int(r["zero_hinges"]) == {"01": 9, "02": 1}[r["ex"]] for r in results)
    assert {s["key"] for s in passed} == {f["key"] for f in failures}
    print("C diagnostic only", len(passed), "of", len(failures) // 2)


def notebook():
    flight = rd(R / "preflight.json")
    assert flight["source"] == sha(V / "tools/review30/transition30.py")
    assert flight["cases"] == 64 and flight["roles"] == 102
    assert sha(R / "power.csv") == rd(R / "power.json")["audit"]
    data = rows(R / "power.csv")
    assert all(
        r["time_comparable"] == "False"
        for r in data
        if float(r["overlap_s"]) > 0 or r["solo"] == "False"
    )
    assert all(r["score_reproduced"] == "True" for r in data if int(r["n"]) >= 800)
    times = rd(S / "dispatch.json")
    assert times["measurements"] == sha(S / "updates.csv")
    assert (
        times["default"] == "limited"
        and times["exchange_gain_s"] == 0
        and times["changes"] == 0
    )
    print(
        "PC",
        times["counts"],
        "time mask",
        len(data),
        "transition",
        rd(R / "transition.json")["action"],
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--check"]
    td()
    c_solver()
    notebook()
