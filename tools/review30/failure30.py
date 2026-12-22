"""Decode the failed v6 frame without changing pinned binaries, sources, or tolerances."""

import sys, time
from context import V, rd, rows, sha, now, commit, record, table, dump
from applicability30 import LIB, pin, OUT, BASE, dynamic, np, multi

INPUT = OUT / "eb354dab1d"
OUTPUT = V / "out/review30/contact"


def decode(rc, diag):
    i = -100 - rc
    if not 1 <= i < len(diag):
        raise ValueError("not a v6 termination frame")
    entry = diag[i]
    triggers = []
    if not np.isfinite(entry[8]) or entry[8] > 1.25:
        triggers.append("energy")
    if entry[6] > 2:
        triggers.append("platen")
    if entry[9] >= 0.98:
        triggers.append("self")
    assert triggers
    return dict(
        rc=rc,
        frame=i,
        cycles=int(entry[0]),
        energy_ratio=float(entry[8]),
        platen=float(entry[6]),
        penetration=float(entry[9]),
        trigger="+".join(triggers),
    )


def probe(data, step):
    data["time"] = np.arange(5, dtype=float) * 0.13
    try:
        _, diag = multi.compute(data, LIB, step)
    except ArithmeticError as error:
        # v6 writes the diagnostics in frame -100-rc even when cycle zero fails.
        stack = error.__traceback__
        while stack and stack.tb_frame.f_code != multi.compute.__code__:
            stack = stack.tb_next
        if not stack:
            raise
        values = stack.tb_frame.f_locals
        return decode(values["rc"], values["diag"])
    return dict(
        rc=0,
        trigger="short_only",
        cycles=int(diag[-1, 0]),
        energy_ratio=float(diag[-1, 8]),
        platen=float(diag[-1, 6]),
        penetration=float(diag[-1, 9]),
    )


def run(folder, step):
    source = {v["key"]: v for v in rows(BASE / "out/verified.csv")}
    report = []
    for row in rows(INPUT / "check.csv"):
        if row["check"] != "failed":
            continue
        key = row["key"]
        assert row["split"] == source[key]["split"] == "train"
        data, confirmation = dynamic(source[key])
        assert confirmation["topology"] == row["topology"]
        for h in [step, step / 2]:
            started = time.monotonic()
            info = probe(data, h)
            report.append(
                dict(
                    key=key,
                    layout=row["layout"],
                    step_ms=h,
                    **info,
                    seconds=time.monotonic() - started,
                )
            )
            table(folder / "trace.csv", report)
            print(now(), report[-1], flush=True)
    assert len(report) == 8
    dump(folder / "finished.json", dict(at=now(), digest=sha(folder / "trace.csv")))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--train"]
    assert not list(OUTPUT.glob("*/run.json"))
    assert rd(INPUT / "finished.json")["checks"] == sha(INPUT / "check.csv")
    root = OUTPUT / commit()[:10]
    cfg = pin()
    record(
        root,
        dict(
            split="train",
            pinned=cfg,
            versions=[1, 0.5],
            input=sha(INPUT / "check.csv"),
            loader=sha(V / "tools/review30/applicability30.py"),
        ),
    )
    run(root, cfg["step"])
