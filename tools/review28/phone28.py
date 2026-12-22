"""Separate, sealed CalculiX reference production. No response parsing or model inputs."""

import os, sys, shutil, time, fcntl, types, traceback
from context import V, rd, rows, commit, dump, record, sha, now
from pathlib import Path
import psutil

BASE = V.parents[1] / "Phase02/geometry_v2"
ROOT = BASE / "out/blind28/phone"
SPLIT = BASE / "conf/split.csv"
LOCK = "e32db8b808596dd8db08dfbc5789b9b8c6022767fa5942cb934fe69c88f34526"
TYPES = {"interp": 8, "extra": 8, "structure": 4}
SOURCE = BASE / "src/panel10.py"


def inputs():
    assert sha(SPLIT) == LOCK
    cases = rows(SPLIT)
    checked = {r["key"]: r for r in rows(BASE / "out/verified.csv")}
    assert len(checked) == len(cases) == 180
    chosen = [a for a in cases if a["case"] == "09" and a["split"] in TYPES]
    assert {t: sum(r["split"] == t for r in chosen) for t in TYPES} == TYPES
    assert len({a["key"] for a in chosen}) == 20
    used = {r["key"] for r in rows(BASE / "out/phone10/checked.csv")}
    assert len(used) == 40 and not used & {a["key"] for a in chosen}
    for a in chosen:
        k = a["key"]
        assert (
            checked[k]["geom_hash"] == a["geom_hash"]
            and checked[k]["split"] == a["split"]
        )
        assert checked[k]["artifact_sha"] == sha(
            BASE / "out/phone/step" / (k + ".step")
        )
        assert rd(BASE / "out/meta" / (k + ".json"))["layout"] == a["layout"]
        assert not list((BASE / "out/phone10").glob(k + "*"))
        assert not list((BASE / "out/sensitivity").glob(k + "*"))
    return chosen


def configure(selected, tag):
    key = tag.split("_")[0]
    assert tag in (key + "_L4_H30", key + "_L4_H30_Q1")
    row = next(a for a in selected if a["key"] == key)
    assert row["case"] == "09" and row["split"] in TYPES
    return (
        key,
        4,
        0.30,
        2.8,
        float(row["x"]) / 2,
        float(row["y"]),
        float(row["t_mm"]),
        ROOT / tag,
    )


def factory(selected):
    sys.path.insert(0, str(BASE / "src"))
    import quality09

    quality09.root = ROOT
    assert (
        sha(SOURCE)
        == "04db8ab43ca4878fc6590a36216dfac51eb368f02b30b78e2ea142eae07f1ff4"
    )
    assert (
        sha(quality09.__file__)
        == "b7dd6f6aff4eff7d341c0a0c92b38ad0f8da0f7115eaa7614c1d65bea2ddab0e"
    )
    # Preserve the signed development recipe, including the quality correction. C has
    # a single 10 mm crossbar instead of two 5 mm ones (handset.py:27–28).
    code = SOURCE.read_text()
    a = code.index("def config(")
    b = code.index("def make(")
    code = code[:a] + code[b:]
    spot = "    else:\n        corners = ["
    assert code.count(spot) == 1
    code = code.replace(
        spot,
        """    elif json.loads((base / "out/meta" / (lab + ".json")).read_text())["layout"] == "C":
        corners = [(x, -10+s*5) for x in (25-w/2,14) for s in (-1,1)]
"""
        + spot,
    )
    panel = types.ModuleType("frozen_panel28")
    panel.__file__ = str(SOURCE)
    panel.config = lambda tag: configure(selected, tag)
    cwd = Path.cwd()
    try:
        exec(compile(code, str(SOURCE), "exec"), panel.__dict__)
    finally:
        os.chdir(cwd)
    return panel, quality09


def policy():
    binary = sha(shutil.which("ccx"))
    assert binary == rd(BASE / "out/phone10/run.json")["config"]["solver"]
    return dict(
        source=sha(__file__),
        split=LOCK,
        solver=binary,
        study2=commit(BASE),
        recipe=sha(SOURCE),
        quality=sha(BASE / "src/quality09.py"),
        threads=1,
        linear=True,
        layers=4,
        local_mm=0.30,
        global_mm=2.8,
        minimum=0.03,
        score=False,
    )


def run():
    assert __debug__
    os.umask(0o077)
    selected = inputs()
    cfg = policy()
    panel, q = factory(selected)
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "one.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not (ROOT / "run.json").exists():
        record(ROOT, cfg)
    assert rd(ROOT / "run.json")["config"] == cfg
    done = []
    for a in selected:
        k = a["key"]
        receipt = ROOT / (k + ".sealed.json")
        if receipt.exists():
            assert rd(receipt)["key"] == k
            done.append(k)
            continue
        while (
            psutil.virtual_memory().available < 4900 * 1024**2
            or shutil.disk_usage(ROOT).free < 18 * 2**30
        ):
            if (ROOT / "STOP").exists():
                return
            time.sleep(15)
        if (ROOT / "STOP").exists():
            return
        assert cfg == policy()
        tag = k + "_L4_H30"
        dest = ROOT / tag
        if not dest.exists():
            panel.make(tag)
        if rd(dest / "mesh.json")["minSICN"]["PANEL"] < 0.03:
            q.stage(a)
            dest = ROOT / (tag + "_Q1")
        mesh = rd(dest / "mesh.json")
        assert (
            mesh["minSICN"]["PANEL"] >= 0.03
            and mesh["layers"] == 4
            and mesh["local"] == 0.3
        )
        assert mesh["inp"] == sha(dest / "fe.inp")
        assert not (dest / "run.log").exists()
        record(
            dest / "sealed",
            dict(
                **cfg, deck=mesh["inp"], mesh=sha(dest / "mesh.npz"), group=a["group"]
            ),
        )
        print(now(), "solve", k, flush=True)
        panel.solve(dest.name)
        # Check files and record byte digests only. No field, QoI, or accuracy extraction.
        output = [dest / ("fe." + ext) for ext in ("dat", "frd", "sta")]
        assert all(p.stat().st_size > 0 for p in output)
        dump(
            receipt,
            dict(
                key=k,
                completed=now(),
                path=dest.name,
                solver=cfg["solver"],
                deck=mesh["inp"],
                run=sha(dest / "sealed/run.json"),
                hashes={p.name: sha(p) for p in output},
                scored=False,
            ),
        )
        done.append(k)
        dump(ROOT / "progress.json", dict(at=now(), n=len(done), scored=0))
    assert len(set(done)) == 20
    dump(
        ROOT / "complete.json",
        dict(
            at=now(),
            sealed={k: sha(ROOT / (k + ".sealed.json")) for k in done},
            scored=0,
        ),
    )


if __name__ == "__main__":
    assert sys.argv[1:] == ["--sealed"]
    try:
        run()
    except BaseException:
        dump(
            ROOT / ("issue-" + str(time.time_ns()) + ".json"),
            dict(at=now(), trace=traceback.format_exc()),
        )
        raise
