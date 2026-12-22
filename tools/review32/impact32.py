"""Full-duration train-only replay, with a separate failed-prefix record."""

import os, subprocess, time, sys
from pathlib import Path
import numpy as np
from context import V, rd, sha, rows, record, commit, now, dump, table
from applicability30 import BASE, LIB, DEST, pin, dynamic, multi
from failure30 import INPUT, decode

D = V / "out/review32/impact"
HA = Path.home() / "projects/repos/hidenn-ai"
SOL = HA / "src/hidennbench/solvers"


def build(lib):
    flags = rd(DEST / "lock.json")["settings"]["compiler"]
    subprocess.run(
        [*flags, str(SOL / "impact_assembly.cpp"), "-o", str(lib)], check=True
    )


def failure_ms(times, step, diag, i):
    # Check runs after the drift but before incrementing the global cycle count.
    count = 1 + int(diag[i, 0] - diag[i - 1, 0])
    span = times[i] - times[i - 1]
    steps = int(np.ceil(span / step))
    assert 1 <= count <= steps
    return float(times[i - 1] + span * count / steps)


def errors(pred, ref, mask):
    delta = (pred - ref)[:, mask]
    y = ref[:, mask]
    return dict(
        rmse_mm=float(np.sqrt(np.mean(delta**2))),
        l2_pct=float(100 * np.linalg.norm(delta) / np.linalg.norm(y)),
        peak_diff_mm=float(np.linalg.norm(delta, axis=2).max()),
    )


def run(row, folder, lib, step):
    a, profile = dynamic(row)
    key = row["key"]
    assert row["split"] == "train"
    ref = BASE / "out/field10" / (key + ".npz")
    with np.load(ref) as data:
        assert str(data["deck"]) == row["artifact_sha"]
        ts = data["ts"]
        assert np.array_equal(ts, np.arange(121) * 0.5)
        truth = data["displacement"]
    a["time"] = np.r_[ts, 60.05]
    t0 = time.monotonic()
    print(now(), key, "start", flush=True)
    try:
        pred, diag = multi.compute(a, lib, step)
    except ArithmeticError as exc:
        tb = exc.__traceback__
        while tb and tb.tb_frame.f_code != multi.compute.__code__:
            tb = tb.tb_next
        if tb is None:
            raise
        state = tb.tb_frame.f_locals
        diag, pred = state["diag"], state["pred"]
        if state["rc"] < -1000:
            n = -1000 - state["rc"]
            assert 0 < n < len(diag)
            stop_time = diag[n, 1]
            reason = "exception_before_drift"
        else:
            info = decode(state["rc"], diag)
            n = info["frame"]
            stop_time = failure_ms(a["time"], step, diag, n)
            reason = info["trigger"]
    else:
        n = len(a["time"])
        stop_time = 60.05
        reason = "complete"
    out = dict(
        key=key,
        layout=row["layout"],
        state=reason,
        stop_ms=stop_time,
        last_valid_ms=float(a["time"][n - 1]),
        seconds=time.monotonic() - t0,
        ref=sha(ref),
        **profile,
    )
    last = min(n, len(diag) - 1)
    out.update(
        cycles=int(diag[last, 0])
        + (n < len(diag) and reason != "exception_before_drift"),
        ratio=diag[last, 8],
        platen_mm=diag[last, 6],
        self_fraction=diag[last, 9],
    )
    if n > 1:
        out.update(min_ratio=diag[1:n, 8].min(), max_ratio=diag[1:n, 8].max())
        m = min(len(ts), n)
        body = ~np.isin(a["node_part"], [p["id"] for p in a["parts"] if p["rigid"]])
        prefix = "history_" if reason == "complete" else "prefix_"
        out.update(
            {prefix + k: v for k, v in errors(pred[1:m], truth[1:m], body).items()}
        )
        out.update(frames=m - 1, body_nodes=int(body.sum()))
    path = folder / (key + ".npz")
    with path.open("xb") as f:
        np.savez_compressed(
            f, u=pred[:n], times=a["time"][:n], diagnostics=diag[: last + 1]
        )
    out.update(result=sha(path), finished=now())
    print(key, reason, stop_time, out["ratio"], flush=True)
    return out


def main(ex):
    assert ex in ("01", "02")
    rows0 = {r["key"]: r for r in rows(BASE / "out/verified.csv")}
    train = [
        rows0[r["key"]]
        for r in rows(INPUT / "check.csv")
        if r["ex"] == ex and r["check"] == "failed"
    ]
    assert len(train) == 2 and all(r["split"] == "train" for r in train)
    src = {
        name: sha(SOL / name) for name in ("impact_shell.cpp", "impact_assembly.cpp")
    }
    frozen = pin()
    folder = D / "contact" / ex
    record(
        folder,
        dict(
            pinned=frozen,
            solver=commit(HA),
            files=src,
            keys=[(r["key"], r["artifact_sha"]) for r in train],
            end_ms=60.05,
        ),
    )
    lib = folder / "assembly.so"
    from trace32 import instrumentation

    traced = instrumentation((SOL / "impact_assembly.cpp").read_text())
    traced = traced.replace(
        "t=times[frame];",
        't=times[frame]; if(frame%10==0)fprintf(stderr,"time_ms=%g cycles=%d\\n",t,cycles);',
    )
    logsrc = folder / "instrumented.cpp"
    logsrc.write_text(traced)
    subprocess.run(
        [
            *rd(DEST / "lock.json")["settings"]["compiler"],
            "-I",
            str(SOL),
            str(logsrc),
            "-o",
            str(lib),
        ],
        check=True,
    )
    assert src == {k: sha(SOL / k) for k in src}
    dump(folder / "build.json", dict(library=sha(lib), trace=sha(logsrc)))
    results = []
    for row in train:
        if (D.parent / "STOP").exists():
            raise InterruptedError
        results.append(run(row, folder, lib, frozen["step"]))
        table(folder / "results.csv", results)
    dump(folder / "finished.json", dict(at=now(), sha=sha(folder / "results.csv")))


if __name__ == "__main__":
    assert __debug__
    main(sys.argv[1])
