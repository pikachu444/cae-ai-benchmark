"""Isolated OpenCourant reference production on Windows. Read only solver exit markers and checksums."""

import json
import os
import re
import sys
import time
import hashlib
import shutil
from pathlib import Path
import psutil
from tool28 import base, ex, rd, sha, save, tool, status

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"


def validate(expected):
    assert sha(MANIFEST) == expected
    c = rd(MANIFEST)
    assert c["score"] is False and sha(Path(__file__)) == c["worker"]
    assert sha(HERE / "tool28.py") == c["helper"]
    for name, h in c["programs"].items():
        assert sha(ex / (name + "_win64.exe")) == h
    keys = set()
    for item in c["jobs"]:
        k = item["key"]
        assert re.fullmatch("G0[12][a-f0-9]{7}", k) and k not in keys
        assert item["split"] in ("interp", "extra", "structure")
        assert (item["layout"] == "C") == (item["split"] == "structure")
        for n in ("k", "json", "rad"):
            assert sha(HERE / (k + "." + n)) == item[n]
        keys.add(k)
    assert len(keys) == 40
    assert rd(base.parent / "P2_VAL10/live.json")["stage"] == "val_FE_complete"
    assert rd(base.parent / "P2_GEO01/live.json")["stage"] == "train_FE_complete"
    return c


def available():
    busy = False
    for proc in psutil.process_iter(["name"]):
        if (
            (proc.info["name"] or "")
            .lower()
            .startswith(("starter_win64", "engine_win64"))
        ):
            busy = True
            break
    ram = psutil.virtual_memory().available / 2**30
    disk = shutil.disk_usage(base).free / 2**30
    return ram >= 3.75 and disk > 24 and not busy, dict(
        free=ram, disk=disk, other_FE=busy
    )


def case(item, c, expected):
    k = item["key"]
    dest = base / "runs" / k
    assert not dest.exists()
    while True:
        if (base / "STOP").exists():
            raise InterruptedError("STOP before next job")
        ready, meta = available()
        if ready:
            break
        status(k, "wait", **meta)
        time.sleep(45)
    assert sha(MANIFEST) == expected
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("starter", "engine"):
        assert sha(ex / (name + "_win64.exe")) == c["programs"][name]
    for suffix in ("k", "json", "rad"):
        src = HERE / (k + "." + suffix)
        assert sha(src) == item[suffix]
        out = dest / (k + ("_0001.rad" if suffix == "rad" else "." + suffix))
        shutil.copyfile(src, out)
        assert sha(out) == item[suffix]
    cfg = dict(
        input=item,
        programs=c["programs"],
        version=c["commit"],
        threads=2,
        queue=expected,
        score=False,
    )
    save(
        dest / "run.json",
        dict(
            config=cfg,
            config_sha256=hashlib.sha256(
                json.dumps(cfg, sort_keys=True).encode()
            ).hexdigest(),
            commit=c["commit"],
            start=time.time(),
        ),
    )
    status(k, "starter")
    tool(dest, "starter", ["-i", k + ".k", "-np", "1", "-nt", "2"])
    assert (dest / (k + "_0000_0001.rst")).stat().st_size > 0
    deck = dest / (k + "_0001.rad")
    shutil.copyfile(deck, dest / "after_starter.txt")
    shutil.copyfile(HERE / (k + ".rad"), deck)
    assert sha(deck) == item["rad"]
    status(k, "engine")
    tool(dest, "engine", ["-i", deck.name, "-nt", "2"])
    engine = dest / (k + "_0001.out")
    # No time histories, field extrema, displacements or forces enter the controller.
    with engine.open("rb") as stream:
        stream.seek(max(0, engine.stat().st_size - 16384))
        trailer = stream.read()
    assert b"NORMAL TERMINATION" in trailer and b"ERROR TERMINATION" not in trailer
    outputs = [dest / (k + ".h3d"), dest / (k + "T01"), engine]
    assert all(f.stat().st_size > 0 for f in outputs)
    save(
        dest / "seal.json",
        dict(
            key=k,
            run=sha(dest / "run.json"),
            queue=expected,
            hashes={p.name: sha(p) for p in outputs},
            completed=time.time(),
            scored=False,
        ),
    )
    return sha(dest / "seal.json")


def start(expected):
    c = validate(expected)
    request = rd(base / "release.json")
    assert (
        request["digest"] == expected
        and request["after_pair"]
        and not (base / "STOP").exists()
    )
    with (base / "consumer.json").open("x") as file:
        json.dump(
            dict(
                pid=os.getpid(),
                at=time.time(),
                config=expected,
                release=sha(base / "release.json"),
            ),
            file,
        )
    done = {}
    for job in c["jobs"]:
        k = job["key"]
        try:
            done[k] = case(job, c, expected)
        except BaseException as e:
            status(k, "held", reason=type(e).__name__, completed=len(done))
            raise
        save(base / "progress.json", dict(finished=done, scored=0, at=time.time()))
    assert len(done) == 40
    status(k, "sealed", completed=40, scored=0)


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 3
    if sys.argv[1] == "--check":
        print(len(validate(sys.argv[2])["jobs"]))
    else:
        assert sys.argv[1] == "--start"
        start(sys.argv[2])
