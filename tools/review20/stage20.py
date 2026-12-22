"""Verify the original private dataset and the v16 archive before expanding only one example."""

import hashlib, json, shutil, zipfile, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def extract(archive, dest, files):
    with zipfile.ZipFile(archive) as z:
        for name in files:
            target = dest / name
            assert target.resolve().is_relative_to(dest.resolve())
            if target.exists():
                continue
            target.parent.mkdir(exist_ok=True, parents=True)
            with z.open(name) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out, 256 * 1024)


def stage(ex):
    rule = read(ROOT / "policy.json")
    assert ex in ("E01", "E02", "E04", "E05", "E06", "E08", "E09")
    receipt = read(ROOT / "receipt.json")
    ready = ROOT / "ready.json"
    assert sha(ready) == rule["manifest_sha256"] == receipt["manifest"]
    assert sha(ROOT / "kaggle.zip") == rule["application_sha256"]
    original = ROOT / receipt["blob"]
    if not original.exists():
        blob = ROOT / "dynamic.part"
        assert blob.stat().st_size == receipt["length"]
        assert sha(blob) == rule["data_sha256"] == receipt["sha256"]
        blob.rename(original)
    else:
        assert sha(original) == rule["data_sha256"]
    allowed = {
        n: h
        for n, h in read(ready).items()
        if n == ex + ".pt" or n.startswith(ex + "_")
    }
    with zipfile.ZipFile(original) as z:
        assert len(z.namelist()) == receipt["members"]
        assert all(n in z.namelist() for n in allowed)
    extract(original, ROOT / "cases", allowed)
    assert all(sha(ROOT / "cases" / n) == h for n, h in allowed.items())
    with zipfile.ZipFile(ROOT / "kaggle.zip") as z:
        files = z.namelist()
        extract(ROOT / "kaggle.zip", ROOT / "package", files)
        assert all(
            sha(ROOT / "package" / n) == hashlib.sha256(z.read(n)).hexdigest()
            for n in files
        )
    split = read(ROOT / (ex + ".json"))
    assert set(split["train"]).isdisjoint(split["val"])
    assert set(allowed) == {ex + ".pt"} | {
        rid + ".pt" for rid in split["train"] + split["val"]
    }
    manifest = dict(
        ex=ex,
        training_commit=rule["training_commit"],
        dataset=rule["data_sha256"],
        package=rule["application_sha256"],
        files=len(allowed),
        train=len(split["train"]),
        validation=len(split["val"]),
        policy=sha(ROOT / "policy.json"),
    )
    (ROOT / (ex + ".ready.json")).write_text(json.dumps(manifest))
    print(json.dumps(manifest))


if __name__ == "__main__":
    stage(sys.argv[1])
