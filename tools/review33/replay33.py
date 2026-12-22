"""Single-shot bounded training replay. This process never dispatches a GPU or opens a test case."""

import sys, os, time, resource, subprocess, concurrent.futures
from pathlib import Path
import numpy as np
from context import V, record, commit, rd, sha, rows, table, now, dump
from flux33 import APPROVED, edge_gradient, D as FLUX
from impact32 import pin, run, multi, HA, SOL, BASE, DEST, D as OLD
from trace32 import instrumentation

D = V / "out/review33/replay"
TARGET = "93947ce"
LIMIT = 3600


def roster():
    source = {
        r["key"]: r
        for r in rows(BASE / "out/verified.csv")
        if r["case"] in ("01", "02") and r["split"] == "train"
    }
    groups = []
    for ex in ("01", "02"):
        previous = OLD / "contact" / ex
        assert rd(previous / "finished.json")["sha"] == sha(previous / "results.csv")
        group = []
        for key, digest in rd(previous / "run.json")["config"]["keys"]:
            r = source[key]
            assert (
                r["artifact_sha"] == digest
                and r["case"] == ex
                and r["split"] == "train"
            )
            group.append(key)
        assert len(group) == 2
        groups.append(group)
    keys = [key for pair in zip(*groups) for key in pair]
    assert len(set(keys)) == 4
    return {k: source[k] for k in keys}


def qualify():
    spec = rd(FLUX / "run.json")["config"]
    assert spec["solver"] == commit(HA) and commit(HA).startswith(TARGET)
    assert list(APPROVED) == spec["options"] and spec["gradient"] == sha(
        edge_gradient.__file__
    )
    assert rd(FLUX / "finished.json")["after"] < 1e-8
    assert not any("WELD" in flag for flag in APPROVED)
    assert pin()["step"] == 0.00013
    return dict(
        components=sha(FLUX / "finished.json"),
        solver=commit(HA),
        gradient=sha(edge_gradient.__file__),
        shell={p.name: sha(p) for p in SOL.iterdir() if p.suffix in (".cpp", ".hpp")},
        adapter=sha(multi.__file__),
        driver=sha(Path(run.__code__.co_filename)),
        options=list(APPROVED),
        seconds=LIMIT,
        step=0.00013,
        end=60.05,
    )


def instrument():
    src = instrumentation((SOL / "impact_assembly.cpp").read_text())
    assert src.count("t=times[frame];") == 1
    return src.replace(
        "t=times[frame];",
        't=times[frame]; fprintf(stderr,"ms=%.8g cycles=%d cpu=%.4f\\n",t,cycles,double(clock())/CLOCKS_PER_SEC);',
    )


def child(key):
    resource.setrlimit(resource.RLIMIT_CPU, (LIMIT, LIMIT))
    jobs = roster()
    cfg = qualify()
    assert cfg == rd(D / "run.json")["config"]["frozen"]
    lib = D / "solver.so"
    assert sha(lib) == rd(D / "build.json")["library"]
    r = jobs[key]
    folder = D / key
    record(
        folder,
        dict(
            key=key,
            lock=sha(D / "run.json"),
            deck=r["artifact_sha"],
            lib=sha(lib),
            **cfg,
        ),
    )
    # Process-local use of the conservative gradient. Do not edit the historical adapter.
    multi.derivatives = edge_gradient.derivatives
    item = run(r, folder, lib, cfg["step"])
    item.update(cpu=time.process_time(), commit=commit(HA))
    dump(folder / "item.json", item)


def worker(key):
    if (D.parent / "STOP").exists():
        return dict(key=key, state="stopped")
    with (D / (key + ".log")).open("x") as log:
        code = subprocess.call(
            [sys.executable, "-Bu", __file__, "--one", key],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if code != 0:
        lines = (D / (key + ".log")).read_text().splitlines()
        state = (
            "cpu_limit"
            if code == -9
            and lines
            and "cpu=" in lines[-1]
            and float(lines[-1].split("cpu=")[-1]) > 3500
            else "process_error"
        )
        outcome = dict(key=key, state=state, returncode=code, last=lines[-3:], at=now())
        dump(D / (key + "-failure.json"), outcome)
        return outcome
    return rd(D / key / "item.json")


def main():
    keys = list(roster())
    assert not D.exists()
    config = qualify()
    flags = (
        rd(DEST / "lock.json")["settings"]["compiler"]
        + list(APPROVED)
        + ["-include", "ctime"]
    )
    record(
        D,
        dict(
            keys=keys,
            frozen=config,
            compiler=flags,
            attempts=1,
            source32=sha(Path(instrumentation.__code__.co_filename)),
        ),
    )
    source = D / "assembled.cpp"
    source.write_text(instrument())
    lib = D / "solver.so"
    subprocess.run([*flags, "-I", str(SOL), str(source), "-o", str(lib)], check=True)
    dump(D / "build.json", dict(source=sha(source), library=sha(lib), at=now()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(worker, k) for k in keys]
        items = []
        for task in concurrent.futures.as_completed(pending):
            result = task.result()
            print(now(), result["key"], result["state"], flush=True)
            items.append(result)
            table(D / "results.csv", items)
    dump(
        D / "finished.json",
        dict(at=now(), count=len(items), sha=sha(D / "results.csv")),
    )


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--start"]:
        main()
    elif len(sys.argv) == 3 and sys.argv[1] == "--one":
        child(sys.argv[2])
    else:
        raise SystemExit("pass --start once")
