"""Final cross-check. Failures remain failures and never receive whole-history metrics."""

import time, sys, fcntl
import numpy as np
from body32 import score, OUT
from check32 import D, checked, td, validation, progress
from context import record, sha, rows, rd, dump, now, table

ROOT = D / "acceptance"


def dynamic(ex):
    folder = D / "impact/contact" / ex
    if not (folder / "finished.json").exists():
        return False
    results = checked(folder, "results.csv")
    assert len(results) == len(set(r["key"] for r in results)) == 2
    score(ex)
    values = {r["key"]: r for r in rows(OUT / ex / "scores.csv")}
    for row in results:
        k = row["key"]
        assert (
            row["state"]
            in ("energy", "self", "platen", "complete", "exception_before_drift")
            or "+" in row["state"]
        )
        path = folder / (k + ".npz")
        assert sha(path) == row["result"]
        with np.load(path) as z:
            times = z["times"]
            diag = z["diagnostics"]
            assert np.isfinite(z["u"]).all() and len(times) == len(z["u"])
            assert times[-1] == float(row["last_valid_ms"])
            if row["state"] == "complete":
                assert times[-1] == 60.05 and diag.shape == (122, 10)
                assert (
                    np.isfinite(diag).all()
                    and diag[1:, 8].max() <= 1.25
                    and diag[-1, 6] <= 2
                    and diag[-1, 9] < 0.98
                )
                assert np.all(np.diff(diag[:, 0]) > 0)
                assert values[k]["whole"] == "True" and int(values[k]["frames"]) == 120
                assert float(row["ratio"]) == diag[-1, 8]
            elif k in values:
                assert values[k]["whole"] == "False"
            if k in values:
                assert abs(float(values[k]["zero_rel_pct"]) - 100) < 1e-8
    dump(
        ROOT / (ex + ".json"),
        dict(
            at=now(),
            completed=sum(r["state"] == "complete" for r in results),
            input=sha(folder / "results.csv"),
            scores=sha(OUT / ex / "scores.csv"),
        ),
    )
    return True


def statics(ex):
    value = validation(ex)
    if not value or not value["complete"]:
        return False
    folder = D / "validation" / ex
    for r in rows(folder / "metrics.csv"):
        if r["status"] == "ok":
            assert sha(folder / r["key"] / "prediction.npz") == r["pred"]
    dump(
        ROOT / (ex + ".json"),
        dict(at=now(), **value, source=sha(folder / "metrics.csv")),
    )
    return True


def close_td(ex):
    result = td(ex)
    if result["status"] == "계산 중":
        return False
    data = checked(D / "td" / ex, "summary.csv", "summary")
    assert len(data) == 15 and sum(int(v["iterations"]) for v in data) <= 80
    dump(ROOT / ("td" + ex + ".json"), dict(at=now(), **result))
    return True


def check():
    done = []
    for k, fn in [
        ("01", dynamic),
        ("02", dynamic),
        ("E8", statics),
        ("E9", statics),
        ("tdE8", close_td),
        ("tdE9", close_td),
    ]:
        if (ROOT / (k + ".json")).exists() or fn(k[-2:]):
            done.append(k)
    return done


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--verify"]
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (ROOT / "run.json").exists():
            record(ROOT, dict(checks=6, period=45))
        last = []
        while not (D / "STOP").exists():
            done = check()
            if last != done:
                print(now(), done, flush=True)
            last = done
            if len(done) == 6:
                dump(
                    ROOT / "finished.json",
                    dict(
                        at=now(), confirmed={k: sha(ROOT / (k + ".json")) for k in done}
                    ),
                )
                break
            time.sleep(45)
