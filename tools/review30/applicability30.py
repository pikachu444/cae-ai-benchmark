"""Input and operator audit. Only development decks and training reference loads are used."""

import sys, hashlib, time
import numpy as np
from context import V, H, sha, rd, rows, commit, record, table, now, dump
from hidennbench.impact_data import parse_deck
from hidennbench.products import common_chidenn as ch
import common_assembly as multi
from contact_build import DEST, SRC, UPSTREAM, ORIGINAL

BASE = V.parents[1] / "Phase02/geometry_v2"
LOCK = "e32db8b808596dd8db08dfbc5789b9b8c6022767fa5942cb934fe69c88f34526"
SPLIT = BASE / "conf/split.csv"

OUT = V / "out/review30/applicability"
LIB = DEST / "v6.so"
SYSTEM = ("PANEL", "PAD", "FRAME", "BUSH")


def topology(*values):
    digest = hashlib.sha256()
    for value in values:
        data = np.ascontiguousarray(value, dtype="<i8")
        digest.update(str(data.shape).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def pin():
    lock = rd(DEST / "lock.json")
    assert sha(LIB) == lock["lib"] and sha(ORIGINAL) == lock["original"]
    assert lock["designs"] == rd(ORIGINAL)["designs"]
    for file in [
        V / "src/unseen_eval.py",
        SRC / "impact_assembly.cpp",
        UPSTREAM / "impact_shell.cpp",
        H / "examples/common_impact.py",
        H / "examples/common_assembly.py",
        H / "src/hidennbench/impact_data.py",
        H / "src/hidennbench/shell_patch.py",
    ]:
        assert sha(file) == lock["settings"]["solver_src"][file.name]
    have = 0
    for spec in lock["designs"]:
        key = spec["id"]
        d = V / "out/unseen" / key
        assert (
            sha(d / (key + ".k")) == spec["deck"]
            and sha(d / (key + ".json")) == spec["json"]
        )
        have += int((d / "receipt.json").exists())
    return dict(
        designs=len(lock["designs"]),
        receipts=have,
        lib=sha(LIB),
        step=lock["settings"]["step_ms"],
        lock=sha(DEST / "lock.json"),
    )


def parts(n, q, ids):
    nodes = np.zeros(n, dtype=int)
    nodes[q] = ids[:, None]
    if not np.all(nodes) or not np.all(nodes[q] == ids[:, None]):
        raise ValueError("part ownership ambiguous")
    return nodes


def dynamic(row):
    assert row["split"] in ("train", "val")
    path = BASE / row["file"]
    assert sha(path) == row["artifact_sha"]
    meta = rd(path.with_suffix(".json"))
    a = parse_deck(path.read_bytes(), meta)
    assert meta["nodes"] == int(row["nodes"]) and meta["elements"] == int(row["quads"])
    nodes = parts(len(a["x"]), a["quad"], a["part"])
    a.update(node_part=nodes, params=meta["params"], parts=meta["parts"])
    assert a["params"]["end_time"] == 60.05 and a["params"]["run_id"] == row["key"]
    q, t, tools, plate, bc, moving, welds = multi.geometry(a)
    assert not len(tools) and plate[9] > 0 and plate[10] > 0
    assert len(welds) == int(row["connections"])
    assert np.all(t > 0) and np.any(bc) and np.any(moving)
    return a, dict(
        nodes=len(nodes),
        topology=topology(a["quad"], nodes, welds, bc),
        constraints=int(bc.sum()),
        welds=len(welds),
    )


def cload(text):
    assert "*STEP\n*STATIC" in text and "EDGE,1,3\nSYM,1,1" in text
    forces = np.loadtxt(
        text.split("*CLOAD\n")[1].split("*")[0].splitlines(), delimiter=",", ndmin=2
    )
    assert np.all(forces[:, 1] == 3) and np.all(forces[:, 2] < 0)
    return float(forces[:, 2].sum()), len(forces)


def phone(row, receipt):
    assert row["split"] == receipt["split"] and row["split"] in ("train", "val")
    path = BASE / receipt["path"]
    deck = path / "fe.inp"
    assert sha(deck) == receipt["deck"] == rd(path / "mesh.json")["inp"]
    text = deck.read_text()
    for g in SYSTEM:
        assert (
            f"*ELEMENT,TYPE=C3D10,ELSET={g}" in text and f"*MATERIAL,NAME={g}" in text
        )
    force, count = cload(text)
    assert abs(force + float(receipt["rf_z_half_N"])) < 0.001
    with np.load(path / "mesh.npz") as z:
        assert len(z["xyz"]) == int(receipt["n"])
        parts = [z[x] for x in SYSTEM]
        corners = np.unique(np.concatenate([v[:, :4].ravel() for v in parts]))
        ids = np.union1d(z["edge"], z["sym"])
        return dict(
            nodes=len(z["xyz"]),
            topology=topology(*parts, z["edge"], z["sym"]),
            load_z_N=force,
            loads=count,
            constrained_midpoints=len(np.setdiff1d(ids, corners)),
            reindex=bool(int(corners.max()) != len(corners)),
        )


def run(root, cfg):
    phone_rows = {x["key"]: x for x in rows(BASE / "out/phone10/checked.csv")}
    info = {x["key"]: x for x in rows(BASE / "out/verified.csv")}
    checks = []
    selected = set()
    for design in rows(SPLIT):
        if design["split"] not in ("train", "val"):
            continue
        k = design["key"]
        row = info[k]
        assert all(
            row[a] == design[a] for a in ("split", "case", "layout", "geom_hash")
        )
        prefix = dict(key=k, ex=row["case"], layout=row["layout"], split=row["split"])
        if row["case"] == "09":
            item = phone(row, phone_rows[k])
        else:
            data, item = dynamic(row)
            layout = (row["case"], row["layout"])
            if row["split"] == "train" and layout not in selected:
                selected.add(layout)
                start = time.monotonic()
                data["time"] = np.arange(5, dtype=float) * 0.13
                try:
                    pred, diag = multi.compute(data, LIB, cfg["dynamic"]["step"])
                    item.update(
                        check="short",
                        cycles=int(diag[-1, 0]),
                        duration_ms=float(data["time"][-1]),
                        ratio=float(diag[-1, 8]),
                        secs=time.monotonic() - start,
                        peak_contact=float(diag[-1, 6]),
                    )
                except (ArithmeticError, ValueError, AssertionError) as exc:
                    item.update(check="failed", reason=str(exc)[:300])
                print(now(), k, item, flush=True)
        checks.append(dict(**prefix, **item))
        if len(checks) % 10 == 0:
            table(root / "check.csv", checks)
    assert len(checks) == 120 and len(selected) == 4
    dump(
        root / "finished.json",
        dict(at=now(), checks=sha(root / "check.csv"), independent_scored=0),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--development"]
    assert sha(SPLIT) == LOCK and not list(OUT.glob("*/run.json"))
    cfg = dict(
        dynamic=pin(),
        split=LOCK,
        static=sha(ch.__file__),
        inputs=sha(BASE / "out/verified.csv"),
        handset=sha(BASE / "out/phone10/checked.csv"),
        pilot_ms=0.52,
        roles=["train", "val"],
    )
    root = OUT / commit()[:10]
    record(root, cfg)
    run(root, cfg)
