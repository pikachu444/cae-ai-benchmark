"""Create one independent impact packet, with the exact engine card and solver digests of the 16 validation runs."""

import hashlib
from pathlib import Path
import zipfile
import re
import sys
from context import V, commit, sha, now, dump, rd, rows
from phone28 import BASE, SPLIT, LOCK, TYPES

HERE = Path(__file__).resolve().parent
STAGE = BASE / "out/blind28/impact"
PACK = STAGE / "P2_HOLD28.zip"
SOURCE = BASE / "src/pc_val10.py"
WORKER = HERE / "sealedpc28.py"


def engine(k):
    assert re.fullmatch("G0[12][a-f0-9]{7}", k)
    return f"/H3D/DT\n0 0.05\n/H3D/NODA/DIS\n/H3D/NODA/DIS/TMAX\n/H3D/NODA/CONT/TMAX\n/RUN/{k}/1/\n60.05\n/TFILE/4\n0\n/STOP\n0 0 0 1 1\n/PARITH/OFF\n/TH/TITLE\n".encode()


def reference():
    train, val = [rd(BASE / f"run/dispatch{n}/manifest.json") for n in ("01", "10")]
    assert train["programs"] == val["programs"] and val["worker"] == sha(SOURCE)
    assert train["proof"] == val["proof"] == sha(BASE / "out/verified.csv")
    assert train["split"] == val["split"] == sha(SPLIT) == LOCK
    for r in val["jobs"]:
        assert hashlib.sha256(engine(r["key"])).hexdigest() == r["rad"]
    previous = {r["key"] for r in train["jobs"] + val["jobs"]}
    assert len(previous) == 80
    return previous, val


def choose():
    previous, val = reference()
    split = rows(SPLIT)
    verified = {x["key"]: x for x in rows(BASE / "out/verified.csv")}
    assert len(split) == len(verified) == 180
    cases = [r for r in split if r["case"] in ("01", "02")]
    assert len(cases) == len({r["key"] for r in cases}) == 120
    used = [r for r in cases if r["split"] in ("train", "val")]
    assert previous == {r["key"] for r in used}
    assert all(r["layout"] != "C" for r in used)
    pending = [r for r in cases if r["split"] in TYPES]
    for ex in ("01", "02"):
        assert {
            t: sum(r["case"] == ex and r["split"] == t for r in pending) for t in TYPES
        } == TYPES
    assert not {r["geom_hash"] for r in used}.intersection(
        r["geom_hash"] for r in pending
    )
    for r in pending:
        k = r["key"]
        assert (r["layout"] == "C") == (r["split"] == "structure") and k not in previous
        assert all(
            r[n] == verified[k][n]
            for n in ("layout", "group", "geom_hash", "case", "split")
        )
        path = BASE / verified[k]["file"]
        assert path.name == k + ".k" and sha(path) == verified[k]["artifact_sha"]
        assert rd(path.with_suffix(".json"))["params"]["end_time"] == 60.05
    return [
        (r, BASE / verified[r["key"]]["file"])
        for r in sorted(
            pending, key=lambda x: (x["split"], x["group"][-1], x["layout"], x["case"])
        )
    ]


def helper():
    # Reuse the original binary path, environment and exact arguments. Exclude review and response readers.
    original = SOURCE.read_text()
    routines = original[original.index("oc = ") : original.index("def review(")]
    text = (
        "from pathlib import Path as P\nimport json,os,hashlib,subprocess,time\nbase=P(__file__).resolve().parent.parent\n"
        + routines
    )
    compile(text, "tool28.py", "exec")
    return text.encode()


def prepare():
    assert __debug__
    previous, val = reference()
    tasks = choose()
    worker = WORKER.read_bytes()
    compile(worker, str(WORKER), "exec")
    library = helper()
    STAGE.mkdir(exist_ok=False)
    jobs = []
    with zipfile.ZipFile(PACK, "x", compression=8) as z:
        z.writestr("sealedpc28.py", worker)
        z.writestr("tool28.py", library)
        for r, f in tasks:
            key = r["key"]
            g = f.with_suffix(".json")
            card = engine(key)
            z.write(f, f.name)
            z.write(g, g.name)
            z.writestr(key + ".rad", card)
            jobs.append(
                dict(
                    key=key,
                    case=r["case"],
                    split=r["split"],
                    layout=r["layout"],
                    k=sha(f),
                    json=sha(g),
                    rad=hashlib.sha256(card).hexdigest(),
                )
            )
        manifest = dict(
            commit=commit(),
            study2=commit(BASE),
            worker=sha(WORKER),
            helper=hashlib.sha256(library).hexdigest(),
            programs=val["programs"],
            val_worker=val["worker"],
            split=LOCK,
            proof=val["proof"],
            score=False,
            jobs=jobs,
        )
        dump(STAGE / "manifest.json", manifest)
        z.write(STAGE / "manifest.json", "manifest.json")
    with zipfile.ZipFile(PACK) as z:
        assert len(z.namelist()) == 123 and z.testzip() is None
    dump(
        STAGE / "run.json",
        dict(
            code=commit(),
            source=sha(__file__),
            at=now(),
            config_sha256=sha(STAGE / "manifest.json"),
            packet=sha(PACK),
            inputs=len(tasks),
            previous=len(previous),
            scored=0,
        ),
    )


if __name__ == "__main__":
    assert sys.argv[1:] == ["--prepare"]
    prepare()
