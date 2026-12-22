"""One exploratory, unpooled 01-B replay; only stabilization changes from contact32."""

import sys, time, subprocess
from impact32 import (
    record,
    HA,
    D,
    DEST,
    SOL,
    BASE,
    rd,
    rows,
    table,
    commit,
    sha,
    run,
    now,
    dump,
    np,
)
from body32 import field, OUT, measure
from trace32 import instrumentation
from response32 import peak

KEY = "G01a0182bb"
OLD = D / "contact/01"
ROOT = D / "objective/01B"


def gates(old, new):
    return dict(
        reached_end=new["state"] == "complete" and new["last_valid_ms"] == 60.05,
        old_relative=float(old["history_l2_pct"]),
        eligible=False,
    )


def main():
    assert not ROOT.exists()
    key = KEY
    row = next(r for r in rows(BASE / "out/verified.csv") if r["key"] == key)
    assert row["split"] == "train"
    prior = rd(OLD / "run.json")["config"]
    old = next(r for r in rows(OLD / "results.csv") if r["key"] == key)
    assert old["state"] == "complete" and sha(OLD / (key + ".npz")) == old["result"]
    options = ["-DHIDENN_OBJECTIVE_HOURGLASS"]
    src = {
        k: sha(SOL / k)
        for k in ("impact_shell.cpp", "impact_assembly.cpp", "objective_hourglass.hpp")
    }
    assert src["impact_assembly.cpp"] == prior["files"]["impact_assembly.cpp"]
    step = prior["pinned"]["step"]
    record(
        ROOT,
        dict(
            arm="corotating",
            only=key,
            paired=old["result"],
            previous=sha(OLD / "run.json"),
            variant=options,
            source=src,
            solver=commit(HA),
            duration=60.05,
            step=step,
            exploratory=True,
        ),
    )
    traced = ROOT / "instrumented.cpp"
    assert sha(OLD / traced.name) == rd(OLD / "build.json")["trace"]
    traced.write_bytes((OLD / traced.name).read_bytes())
    lib = ROOT / "assembly.so"
    flags = rd(DEST / "lock.json")["settings"]["compiler"]
    subprocess.run(
        [*flags, *options, "-I", str(SOL), str(traced), "-o", str(lib)], check=True
    )
    dump(ROOT / "build.json", dict(sha=sha(lib)))
    new = run(row, ROOT, lib, step)
    table(ROOT / "results.csv", [new])
    verdict = gates(old, new)
    if verdict["reached_end"]:
        mask, _, y = field(row)
        base = OUT / "01" / (key + ".npz")
        assert sha(base) == rd(base.with_suffix(".json"))["sha"]
        with np.load(base) as b, np.load(ROOT / (key + ".npz")) as out:
            pred = out["u"][1:121, mask]
            assert np.array_equal(b["mask"], mask)
            for k, u in [
                ("new", pred),
                ("zero", 0),
                ("train", b["mean"]),
                ("matched", b["matched"]),
            ]:
                verdict[k] = measure(y, u)["rel_pct"]
            verdict["peak_mm"], verdict["peak_ms"] = peak(
                out["u"][:121, ~mask, 2].mean(1)
            )
        assert abs(verdict["new"] - new["history_l2_pct"]) < 1e-8
        verdict["beats_matched"] = verdict["new"] < verdict["matched"]
    dump(
        ROOT / "finished.json",
        dict(at=now(), result=sha(ROOT / "results.csv"), **verdict),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--after-01"]
    while not (OLD / "finished.json").exists():
        if (D.parent / "STOP").exists():
            raise InterruptedError
        time.sleep(30)
    main()
