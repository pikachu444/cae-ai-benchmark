"""Pack designs for the evaluator with the very functions that packed the training data.

    python pack_test42.py try EX [EX ...]     re-pack validation designs, compare every tensor with the cases used so far
    python pack_test42.py test EX [EX ...]    pack the test designs; refuses without approval.json
    python pack_test42.py release APPLICATIONS RUNS...   pin approved rules, code, models and packed cases in release.json

approval.json is written by hand after the owner has confirmed the rules. No function here creates it.
"""

import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = Path(os.environ["CAE_STUDY"]).resolve()  # study 1 version 2, with its out/ folder
sys.path[:0] = [str(V / "src")]
sys.dont_write_bytecode = True

import numpy as np
import torch
from context import C, REP, rd, rows, sha, dump, now

B = V.parents[1] / "Phase02/geometry_v2"
WORK = Path(os.environ["FINAL42_WORK"]).resolve()  # approval.json, packed test designs and release.json; outside the repository
OUT = WORK / "test"
NINE, TEN = ("E03", "E07", "E10"), ("E01", "E02", "E04", "E05", "E06", "E08", "E09")
STATIC, PHONE, IMPACT = ("E8", "E9"), ("09",), ("01", "02")
SEALED = ("interp", "extra", "structure")
COUNT = dict(E01=11, E02=10, E03=14, E04=15, E05=13, E06=12, E07=12, E08=14, E09=16, E10=7, E8=40, E9=40) | {k: 20 for k in ("01", "02", "09")}


def need(ok, why):
    if not ok:
        raise SystemExit("REFUSED " + why)


def approval():
    p = WORK / "approval.json"
    need(p.is_file(), "the owner has not confirmed the rules yet (no approval.json)")
    a = rd(p)
    need(a["approved_by_owner"] is True and a["words"].strip(), "approval text")
    need(all(a["files"][n] == sha(HERE / n) for n in ("RULES.md", "evaluate42.py", "pack_test42.py", "summary42.py")), "rules or code changed after the approval")
    return a


def cases(ex):
    if ex in NINE:
        return V / "out/review9/prepared"
    if ex in IMPACT + PHONE:
        return B / "out/neural10" / {"01": "side", "02": "beam", "09": "phone"}[ex]
    return V / "out/review10" / {"E8": "thermal", "E9": "housing"}.get(ex, "dynamic")


def listed(ex, split):
    """Design ids only; no field is read."""
    if ex in IMPACT + PHONE:
        kinds = SEALED if split == "test" else (split,)
        return [r["key"] for r in rows(B / "conf/split.csv") if r["case"] == ex and r["split"] in kinds]
    if ex in STATIC:
        return rd(REP / (ex + ".json"))["split"][split]
    return [r["run_id"] for r in rows(V / "conf/index.csv") if r["run_id"].startswith(ex + "_") and r["split"] == split]


def dynamic(ex, split, work):
    """Extract one split from the original archive and repeat the per-design part of pack9 / pack10."""
    import pack9
    import pack10
    from ar9 import geometry as nine
    from crashbench.data import CrashDataset

    group = [r for r in rows(V / "conf/index.csv") if r["run_id"].startswith(ex + "_") and r["split"] == split]
    keys = {r["example"] + "/" + r["run_id"] + ".zarr" for r in group}
    with tarfile.open(C / f"data_v1/raw/{ex}.tar") as tf:
        for m in tf:
            if "/".join(Path(m.name).parts[:2]) in keys:
                need(m.isfile() or m.isdir(), "archive member")
                tf.extract(m, work, filter="data")
    for r in group:  # a design solved again after the archive was made has its own archive and receipt
        kept = V / "out/recovery" / (r["run_id"] + ".tar")
        if not (work / r["example"] / (r["run_id"] + ".zarr")).exists():
            need(sha(kept) == rd(kept.with_suffix(".json"))["archive_sha"], "recovered archive")
            with tarfile.open(kept) as tf:
                tf.extractall(work, [m for m in tf if "/".join(Path(m.name).parts[:2]) in keys], filter="data")
    from context import table

    table(work / "index.csv", group)
    ds = CrashDataset(work / "index.csv", split, [ex], data_root=work)
    need(sorted(r.run_id for r in ds.runs) == sorted(r["run_id"] for r in group), "design list")
    horizon = rd(cases(ex) / (ex + ".json"))["horizon"]
    byid = {r["run_id"]: r for r in group}
    p = pack10
    for i, run in enumerate(ds.runs):
        rid = run.run_id
        row = byid[rid]
        params = json.loads(row["params"])
        frames = [0] + torch.where(p.regular_frames(ds.times(i), p.CONFIG))[0].tolist()
        # A model has outputs for the training duration only; a longer record is compared up to there.
        native = len(frames) - 1
        frames = frames[: horizon + 1]
        if ex in NINE:
            assert len(frames) == horizon + 1, (rid, native)
        elif ex == "E02" and row["tags"] == "wall_ke_stop":
            delta = float(row["t_ke_1pct"]) - float(ds.times(i)[frames[-1]]) if native <= horizon else 0
            assert 0 <= float(row["wall_ke_fraction"]) <= 0.01 and 0 <= delta <= 0.51, rid
        else:
            assert native == round(params["end_time"] * 2), (rid, native)
        assert len(frames) >= 5, rid
        q = ds.sample(i, frames)
        assert torch.allclose(q.time, torch.arange(len(frames)) * 0.5, atol=0.01)
        m = q.mesh
        g = nine(m, q.params, ex) if ex in NINE else p.geometry(m, q.params, p.clamped(ex, rid, m, params))
        disp = q.targets["displacement"]
        assert disp[0].abs().max() < 0.0001
        assert not (~g["normal"]).any() or disp[:, ~g["normal"]].abs().max() < 0.001
        yield rid, dict(mesh=vars(m), params=q.params, time=q.time, targets=q.targets, ar=g,
                        adj=p.mesh_edges(m.shells, len(m.coords), welds=m.pairs), thickness=p.nodal(m.shells, m.thickness, len(m.coords)),
                        route=p.deformable_route(m, p.prepare(m, p.CONFIG), p.CONFIG)), native


def static(ex, split, work):
    import zarr
    from packsolid10 import base, make

    p = base[ex]
    meta = rd(p / "index.json")
    if ex == "E8":
        assert rd(REP / "E8.json")["index_sha256"] == sha(p / "index.json")
    else:
        assert meta["version"] == "E9_nlgeom_h160"
    names = [r["name"] for r in meta["params"]]
    for rid in listed(ex, split):
        f = zarr.open_group(str(p / (rid + ".zarr")), mode="r")
        u = f["fields/displacement"][0]
        if ex == "E9":
            q = V / "out/E9_nlgeom_h160" / rid
            assert rd(q / "verified.json")["sha"] == sha(q / "u.npz")
            np.testing.assert_allclose(u, np.load(q / "u.npz")["u"], atol=1e-7)
        yield rid, make(rid, f["mesh/coords"][:], f["mesh/tets"][:], f["mesh/elem_part"][:].astype(int) - 1,
                        [f["params"].attrs[k] for k in names], u, names), None


def solved(d, n):
    """Displacement at full load from the CalculiX result, the same reading as pair09.measure of the training data."""
    import re

    text = (d / "fe.dat").read_text()
    blocks = re.findall(r"displacements .*?time\s+([0-9.E+-]+)\s+((?:[ \t]*\d+[ \t]+[-0-9.E+]+[ \t]+[-0-9.E+]+[ \t]+[-0-9.E+]+[ \t]*\n)+)", text, re.I)
    need(blocks and float(blocks[-1][0]) == 1.0, "full load")
    vals = np.fromstring(blocks[-1][1], sep=" ").reshape(-1, 4)
    need(len(vals) == n, "node count")
    u = np.zeros((n, 3))
    u[vals[:, 0].astype(int) - 1] = vals[:, 1:]
    return u


def phone(ex, split, work):
    from packsolid10 import make

    table = {r["key"]: r for r in rows(B / "conf/split.csv")}
    checked = {r["key"]: r for r in rows(B / "out/phone10/checked.csv")}
    for rid in listed(ex, split):
        r = table[rid]
        if split == "test":
            seal = rd(B / "out/blind28/phone" / (rid + ".sealed.json"))
            p = B / "out/blind28/phone" / seal["path"]
            assert all(sha(p / n) == h for n, h in seal["hashes"].items()) and sha(p / "fe.inp") == seal["deck"], rid
        else:
            p = B / checked[rid]["path"]
            assert checked[rid]["disp"] == sha(p / "u.npz") and checked[rid]["deck"] == sha(p / "fe.inp")
        d = np.load(p / "mesh.npz")
        u = solved(p, len(d["xyz"]))
        if split != "test":
            assert np.array_equal(u, np.load(p / "u.npz")["u"]), rid
        chunks = [d[k] for k in ("PANEL", "PAD", "FRAME", "BUSH")]
        # Layout C is the unseen structure. The models know one layout input, 1 for B and 0 otherwise.
        yield rid, make(rid, d["xyz"], np.concatenate(chunks) - 1, np.concatenate([np.full(len(c), j) for j, c in enumerate(chunks)]),
                        [float(r["x"]), float(r["y"]), float(r["layout"] == "B")], u, ["x", "y", "layout_B"]), None


def impact(ex, split, work):
    from packcollision10 import deck

    fields = WORK / "test_field" if split == "test" else B / "out/field10"
    for rid in listed(ex, split):
        proof = rd(fields / (rid + ".json"))
        assert proof["sha"] == sha(fields / (rid + ".npz")) and proof["k"] == rid
        a = deck(rid, ex)
        assert proof["deck"] == a["source"]
        saved = np.load(fields / (rid + ".npz"))
        u, ts = (torch.tensor(saved[k], dtype=torch.float) for k in ("displacement", "ts"))
        assert u.shape == (121, len(a["mesh"]["coords"]), 3) and u.isfinite().all() and u[:, ~a["ar"]["free"]].abs().max() < 0.001
        assert torch.equal(ts, torch.arange(121) * 0.5)
        yield rid, dict(a, time=ts, targets={"displacement": u}, evidence=proof["sha"]), None


def source(ex):
    return static if ex in STATIC else phone if ex in PHONE else impact if ex in IMPACT else dynamic


def differ(a, b, at=""):
    """Paths whose value is not identical, bit for bit."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [at + "/keys"] * (set(a) != set(b)) + [d for k in set(a) & set(b) for d in differ(a[k], b[k], f"{at}/{k}")]
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        same = a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    elif isinstance(a, (list, tuple)):
        return [at + "/len"] if len(a) != len(b) else [d for i, (x, y) in enumerate(zip(a, b)) for d in differ(x, y, f"{at}/{i}")]
    else:
        same = type(a) is type(b) and a == b
    return [] if same else [at]


def loaded(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def trial(ex):
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        bad = {}
        n = 0
        for rid, case, native in source(ex)(ex, "val", Path(d)):
            torch.save(case, Path(d) / "case.pt")
            w = differ(loaded(Path(d) / "case.pt"), loaded(cases(ex) / (rid + ".pt")))
            n += 1
            if w:
                bad[rid] = w
    assert n == len(rd(cases(ex) / (ex + ".json"))["val"])
    dump(WORK / "validation" / f"pack-{ex}.json", dict(ex=ex, designs=n, different=bad, code=sha(__file__)))
    print(now(), ex, n, "designs", "IDENTICAL" if not bad else ("DIFFERENT", list(bad.items())[:2]), flush=True)


def test(ex):
    approval()
    need(len(listed(ex, "test")) == COUNT[ex], "test count")
    sys.path.insert(0, str(Path(os.environ["CAE_REPO"]) / "fe"))
    import gate

    gate.require(listed(ex, "test"))
    dst = OUT / ex
    need(not dst.exists(), "already packed " + ex)
    part = OUT / (ex + ".partial")
    part.mkdir(parents=True)
    length = {}
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        for rid, case, native in source(ex)(ex, "test", Path(d)):
            torch.save(case, part / (rid + ".pt"))
            if native is not None:
                length[rid] = native
    ids = listed(ex, "test")
    need({p.stem for p in part.glob("*.pt")} == set(ids), "packed list")
    geometry = {}
    if ex in IMPACT:
        for rid in ids:
            spec = rd(B / "out/decks" / rid / (rid + ".json"))["params"]
            geometry[rid] = dict(source=sha(B / "out/decks" / rid / (rid + ".k")), **{k: spec[k] for k in ("layout", "design", "gauge")})
    kind = {r["key"]: r["split"] for r in rows(B / "conf/split.csv")} if ex in IMPACT + PHONE else {}
    dump(part / "group.json", dict(ids=ids, files={i + ".pt": sha(part / (i + ".pt")) for i in ids}, geometry=geometry,
                                   kind={i: kind[i] for i in ids if i in kind}, native_half_ms=length))
    part.rename(dst)
    print(now(), ex, len(ids), "packed", flush=True)


def release(pairs):
    """pairs: APPLICATION=RUN ..."""
    a = approval()
    need(len(pairs) == 102, "102 runs")
    runs = {}
    for pair in pairs:
        app, run = map(Path, pair.split("="))
        r = rd(run / "result.json")
        need(r["updates"] == 24000, r["id"])
        runs[r["id"]] = dict(checkpoint=r["checkpoint_sha256"], application=sha(app))
    need(len(runs) == 102, "repeated run")
    need(not (WORK / "release.json").exists(), "already released")
    dump(WORK / "release.json", dict(split="independent", approved_by_owner=True, words=a["words"], rules=a["files"]["RULES.md"],
                                     evaluate=a["files"]["evaluate42.py"], runs=runs, examples={ex: rd(OUT / ex / "group.json") for ex in COUNT}))


if __name__ == "__main__":
    what, *names = sys.argv[1:]
    if what == "release":
        release(names)
    else:
        for name in names:
            {"try": trial, "test": test}[what](name)
