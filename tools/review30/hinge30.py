"""One-factor diagnostic only. Do not modify or promote the pinned v6 comparison solver."""

import sys, subprocess, time
from context import rd, rows, V, table, sha, record, commit, now, dump
from applicability30 import SRC, UPSTREAM, DEST, pin, BASE, dynamic, multi, np
from failure30 import INPUT, decode

OUT = V / "out/review30/hinges"


def patch(source):
    key = "auto key=minmax(i,j);"
    assert source.count(key) == 1
    assert source.index("mass[i]+=") < source.index(key)
    return source.replace(key, "if(i==j)continue; " + key)


def hinges(q, bc):
    # Reproduce the edge pairing in impact_shell.cpp:75-100 including clamped boundaries.
    repeated = q == np.roll(q, -1, axis=1)
    if np.any(repeated.sum(1) > 1):
        raise ValueError("invalid triangle")
    ids, freq = np.unique(q[repeated], return_counts=True)
    return int(freq.sum()), int((freq // 2).sum() + ((freq % 2) * bc[ids]).sum())


def compare(row, path, step):
    a, profile = dynamic(row)
    q, _, _, _, fixed, _, _ = multi.geometry(a)
    tri, bad = hinges(q, fixed)
    if path is None:
        return tri, bad
    a["time"] = np.arange(5, dtype=float) * 0.13
    try:
        _, diag = multi.compute(a, path, step)
    except ArithmeticError as error:
        stack = error.__traceback__
        while stack and stack.tb_frame.f_code != multi.compute.__code__:
            stack = stack.tb_next
        if stack is None:
            raise
        v = stack.tb_frame.f_locals
        return decode(v["rc"], v["diag"])
    return dict(
        rc=0,
        cycles=int(diag[-1, 0]),
        energy_ratio=float(diag[-1, 8]),
        platen=float(diag[-1, 6]),
        penetration=float(diag[-1, 9]),
        trigger="short_pass",
    )


def main():
    pinning = pin()
    settings = rd(DEST / "lock.json")["settings"]
    flags = settings["compiler"]
    assert (
        subprocess.check_output([flags[0], "--version"], text=True).splitlines()[0]
        == settings["compiler_version"]
    )
    assert not list(OUT.glob("*/run.json"))
    root = OUT / commit()[:10]
    record(
        root,
        dict(
            pinned=pinning,
            change="exclude only zero-length hinge candidates",
            first=sha(INPUT / "check.csv"),
            step=pinning["step"],
            loads="train only",
            duration_ms=0.52,
        ),
    )
    (root / "impact_shell.cpp").write_text(
        patch((UPSTREAM / "impact_shell.cpp").read_text())
    )
    assembly = root / "impact_assembly.cpp"
    assembly.write_bytes((SRC / assembly.name).read_bytes())
    target = root / "isolated.so"
    subprocess.run([*flags, str(assembly), "-o", str(target)], check=True)
    dump(
        root / "build.json",
        dict(
            lib=sha(target),
            shell=sha(root / "impact_shell.cpp"),
            assembly=sha(assembly),
        ),
    )
    source = {x["key"]: x for x in rows(BASE / "out/verified.csv")}
    results = []
    for s in rows(INPUT / "check.csv"):
        if s["ex"] == "09":
            continue
        row = source[s["key"]]
        assert row["split"] == s["split"] and row["split"] in ("train", "val")
        tri, bad = compare(row, None, pinning["step"])
        extra = {}
        if s["check"] == "failed":
            assert row["split"] == "train"
            start = time.monotonic()
            extra = compare(row, target, pinning["step"])
            print(now(), s["key"], tri, bad, extra, flush=True)
            extra.update(seconds=time.monotonic() - start)
        results.append(
            dict(
                key=s["key"],
                ex=s["ex"],
                layout=s["layout"],
                triangles=tri,
                zero_hinges=bad,
                **extra,
            )
        )
        if extra or len(results) % 10 == 0:
            table(root / "trace.csv", results)
    assert len(results) == 80 and pinning == pin()
    dump(
        root / "finished.json",
        dict(at=now(), sha=sha(root / "trace.csv"), adopted=False),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--diagnose"]
    main()
