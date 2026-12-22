"""Validate immutable artifacts and copy just the new, CPU-only station launchers."""

import subprocess as sp

from build26 import worker
from lane25 import CMD, FIXED, NEW, OUT, PLAN0, SSH, Q, R, send
from local16 import data
from ownership26 import HERE, ROOT, confirm
from pair25 import observer_digest

from context import V, commit, dump, now, rd, sha

ENTRY = CMD.replace(" -Bu node25.py", " -X utf8 -Bu station26.py")
REMOTE = ENTRY.split(" -Bu station26.py")[0]


def cases(ex):
    source = rd(NEW)
    assert (
        source["commit"] == FIXED
        and source["files"]["kaggle.zip"] == PLAN0["zip_sha256"]
    )
    if ex in source["examples"]:
        meta = source["examples"][ex]
    else:
        assert ex == "E09"
        root = data(ex)
        receipt = rd(R / "datasets/dynamic/receipt.json")
        assert (
            sha(root / "ready.json") == receipt["manifest"]
            and receipt["sha256"] == PLAN0["data"]["sha256"]
        )
        names = rd(root / (ex + ".json"))
        files = rd(root / "ready.json")
        meta = dict(
            group="dynamic",
            train=names["train"],
            val=names["val"],
            geometry={},
            files={
                n + ".pt": files[n + ".pt"]
                for n in [ex, *names["train"], *names["val"]]
            },
            data=receipt["sha256"],
        )
    root = data(ex)
    baseline = rd(V / "out/review16/baselines" / ex / "verified.json")
    assert sha(root / "ready.json") == baseline["data"]
    official = rd(root / (ex + ".json"))
    checksums = rd(root / "ready.json")
    for name in ["train", "val"]:
        assert official[name] == meta[name] and len(meta[name]) == baseline[name]
    assert not set(meta["train"]).intersection(meta["val"])
    assert {
        name + ".pt": checksums[name + ".pt"]
        for name in [ex, *meta["train"], *meta["val"]]
    } == meta["files"]
    return meta


def sources():
    installed = rd(OUT / "setup.json")
    assets = [
        HERE / "station26.py",
        HERE / "policy26.py",
        ROOT / "faults26.py",
        ROOT / "node26.py",
    ]
    hashes = {p.name: sha(p) for p in assets}
    hashes.update(
        {
            "memory25.py": installed["meter"],
            "adapt19.py": sha(Q / "adapt19.py"),
            "observe25.py": observer_digest(),
        }
    )
    return assets, hashes


def preflight(hashes):
    python = (
        "import station26 as s, json;print(json.dumps({k:s.sha(s.ROOT/k) for k in "
        + repr(list(hashes))
        + "}))"
    )
    import json

    answer = sp.check_output(SSH + [REMOTE + ' -B -c "' + python + '"'], timeout=45)
    assert json.loads(answer) == hashes


def install():
    target = ROOT / "installed.json"
    assert not target.exists()
    confirm()
    for ex in [
        "E01",
        "E02",
        "E03",
        "E04",
        "E05",
        "E06",
        "E07",
        "E09",
        "E10",
        "01",
        "02",
        "09",
        "E8",
        "E9",
    ]:
        print(ex, cases(ex)["group"])
    (ROOT / "node26.py").write_text(worker())
    (ROOT / "faults26.py").write_bytes(
        (HERE.parent / "review25/pair_policy25.py").read_bytes()
    )
    assets, hashes = sources()
    send(assets)
    preflight(hashes)
    dump(
        target,
        dict(
            time=now(),
            code=commit(),
            application=FIXED,
            files=hashes,
            training_zip=PLAN0["zip_sha256"],
        ),
    )
    print("station verified", commit())


if __name__ == "__main__":
    assert __debug__
    install()
