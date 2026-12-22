"""Reconcile registered IDs with solver receipts, field hashes and queue ownership. No test metric reads."""

from collections import Counter
from pathlib import Path
from statistics import mean
from context import V, REP, COMP, rd, rows, sha, dump, now, commit
from routing26 import validate
from assign28 import ROSTER, LEDGER, D

BASE = V.parents[1] / "Phase02/geometry_v2"
LOCK = "e32db8b808596dd8db08dfbc5789b9b8c6022767fa5942cb934fe69c88f34526"
SPLIT = BASE / "conf/split.csv"
from local16 import data


def verify_geometry():
    assert sha(SPLIT) == LOCK
    keys = rows(SPLIT)
    base = BASE / "out"
    signed = {x["key"]: x for x in rows(base / "verified.csv")}
    assert len(signed) == len(keys) == 180
    phone = base / "phone10"
    assert sha(phone / "checked.csv") == rd(phone / "complete.json")["sha"]
    record = {x["key"]: x for x in rows(phone / "checked.csv")}
    assert len(record) == 40
    times = []
    counts = Counter()
    withheld = set()
    for a in keys:
        ex = a["case"]
        k = a["key"]
        s = a["split"]
        b = signed[k]
        assert all(
            a[f] == b[f] for f in ("group", "split", "geom_hash", "case", "layout")
        )
        assert b["artifact_sha"] == sha(BASE / b["file"])
        counts[(ex, s)] += 1
        if s not in ("train", "val"):
            assert k not in record
            assert not any((base / f / k).exists() for f in ("pc_01", "pc_val10"))
            assert not (base / "field10" / (k + ".npz")).exists()
            withheld.add(k)
            continue
        if ex == "09":
            rec = record[k]
            path = BASE / rec["path"]
            assert (
                sha(path / "u.npz") == rec["disp"]
                and sha(path / "fe.inp") == rec["deck"]
            )
            assert rec["split"] == s and abs(float(rec["rf_z_half_N"]) - 2) < 0.001
            times.append(float(rec["seconds"]))
        else:
            path = base / ("pc_01" if s == "train" else "pc_val10") / k
            r = rd(path / "verified.json")
            f = rd(base / "field10" / (k + ".json"))
            assert r["accepted"] and r["completed"] and not r["needs_extension"]
            assert (
                k == r["case"] == f["k"] and sha(path / "history.npz") == r["history"]
            )
            assert f["checksum"] == r["h3d"] and f["sha"] == sha(
                base / "field10" / (k + ".npz")
            )
            assert f["deck"] == b["artifact_sha"] and f["tool_error_mm"] < 0.1
    assert len(withheld) == 60
    for ex in ("01", "02", "09"):
        meta = rd(data(ex) / (ex + ".json"))
        assert [
            counts[ex, s] for s in ("train", "val", "interp", "extra", "structure")
        ] == [32, 8, 8, 8, 4]
        for s in ("train", "val"):
            assert set(meta[s]) == {
                r["key"] for r in keys if r["split"] == s and r["case"] == ex
            }
    return dict(
        development=120,
        phone_sec=mean(times),
        held=len(withheld),
        split=LOCK,
        proof=sha(base / "verified.csv"),
    )


def verify_static():
    nl = V / "out/E9_nlgeom_h160"
    assert sha(nl / "index.csv") == rd(nl / "complete.json")["sha"]
    raw = rows(nl / "index.csv")
    assert len(raw) == len({r["case"] for r in raw}) == 240
    for r in raw:
        p = Path(r["ref_dir"])
        case = nl / r["case"]
        assert sha(case / "u.npz") == r["sha"]
        assert sha(p / "job.inp") == r["deck"] == sha(case / "job.inp")
    result = {}
    for ex, base in [
        ("E8", COMP / "work/stores/E8_chip_package_warpage"),
        ("E9", V / "out/E9_new_reference/stores/E9_housing_press"),
    ]:
        d = rd(base / "index.json")
        split = rd(REP / (ex + ".json"))["split"]
        assert [len(split[k]) for k in ("train", "val", "test")] == [180, 20, 40]
        assert len(set(sum(split.values(), []))) == len(d["runs"]) == 240
        assert set(sum(split.values(), [])) == {x["run_id"] for x in d["runs"]}
        for k in sum(split.values(), []):
            path = base / (k + ".zarr") / "fields/displacement"
            assert (path / "zarr.json").is_file() and any(
                p.stat().st_size for p in (path / "c").rglob("*") if p.is_file()
            )
        pod = V / "out" / ("pod180/E8" if ex == "E8" else "E9_new_reference/pod180")
        assert (pod / "model.npz").stat().st_size and (pod / "test.npz").stat().st_size
        result[ex] = dict(
            available=240, pod=sha(pod / "model.npz"), split=sha(REP / (ex + ".json"))
        )
    return result


def hidenn():
    base = V / "out/review9/td"
    diagnostics = {}
    for p in base.glob("*/E?.json"):
        d = rd(p)
        diagnostics[str(p.relative_to(base))] = dict(
            checked=len(d["reference_checks"]), solved=d["diagnostic"]["solved"]
        )
    unseen = V / "out/unseen"
    assert (
        len(list(unseen.glob("E*/*.k")))
        == len(rd(unseen / "lock.json")["designs"])
        == 14
    )
    return dict(
        diagnostic=diagnostics,
        decks=14,
        local_results=len(list(unseen.glob("E*/result.json"))),
    )


def inventory():
    q = rd(LEDGER)
    jobs = validate(q, rd(ROSTER))
    status = Counter()
    for k, v in jobs.items():
        s = v["spec"]
        bucket = "Crashtral" if s["model"].startswith("lite") else "PhysicsNeMo"
        status[(s["track"], bucket, v["owner"], v["stage"])] += 1
    return [
        dict(track=t, family=f, owner=o, stage=s, n=n)
        for (t, f, o, s), n in sorted(status.items())
    ]


if __name__ == "__main__":
    summary = dict(
        start=now(),
        source=sha(__file__),
        code=commit(),
        geometry=verify_geometry(),
        static=verify_static(),
        hidenn=hidenn(),
        neural=inventory(),
        end=now(),
    )
    dump(D / "inventory.json", summary)
    print(summary["geometry"], summary["hidenn"], summary["neural"])
