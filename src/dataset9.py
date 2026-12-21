"""Private immutable train + val inputs for the authorized LR trials. No automatic submission retries."""

from context import V, sha, rd, dump, record, now
from pathlib import Path
import subprocess, zipfile, time

ROOT = V / "out/review9"
DATA = ROOT / "prepared"
NAME = "cae-p1-lr-train-val-v9"
REF = "pikachu444/" + NAME
PACK = ROOT / "bundle"


def verify():
    from kaggle import api
    from kaggle.api.kaggle_api_extended import ApiGetDatasetRequest

    req = ApiGetDatasetRequest()
    req.owner_slug, req.dataset_slug = REF.split("/")
    with api.build_kaggle_client() as c:
        ds = c.datasets.dataset_api_client.get_dataset(req)
        if not ds.is_private or ds.current_version_number != 1:
            raise RuntimeError("require private v1")
    return rd(PACK / "receipt.json")


def package():
    files = rd(DATA / "ready.json")
    ids = set()
    for ex in ["E03", "E07", "E10"]:
        meta = rd(DATA / (ex + ".json"))
        ids.update(meta["train"] + meta["val"] + [ex])
    assert set(files) == {x + ".pt" for x in ids} and len(files) == 302
    assert not (ROOT / "STOP").exists()
    folder = PACK / "files"
    folder.mkdir(parents=True, exist_ok=False)
    record(
        PACK,
        dict(
            private=True,
            ref=REF,
            manifest=sha(DATA / "ready.json"),
            splits=["train", "val"],
        ),
    )
    blob = folder / "cae9_lr.bin"
    with zipfile.ZipFile(blob, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, digest in files.items():
            assert sha(DATA / name) == digest
            z.write(DATA / name, name)
    dump(
        folder / "dataset-metadata.json",
        dict(id=REF, title=NAME, licenses=[dict(name="other")]),
    )
    dump(
        PACK / "receipt.json",
        dict(
            sha256=sha(blob),
            ref=REF,
            length=blob.stat().st_size,
            manifest=sha(DATA / "ready.json"),
        ),
    )
    print(now(), rd(PACK / "receipt.json"), flush=True)
    with (PACK / "attempt.json").open("x") as f:
        print(now(), file=f)
    subprocess.run(
        ["kaggle", "datasets", "create", "--path", str(folder), "--quiet"],
        check=True,
        timeout=1800,
    )
    for i in range(100):
        result = subprocess.run(
            ["kaggle", "datasets", "status", REF],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode == 0 and "ready" in result.stdout.lower():
            print(now(), "private verified", verify(), flush=True)
            dump(
                PACK / "confirmed.json",
                dict(at=now(), receipt=sha(PACK / "receipt.json")),
            )
            return
        time.sleep(12)
    raise RuntimeError("private data not confirmed")


if __name__ == "__main__":
    package()
