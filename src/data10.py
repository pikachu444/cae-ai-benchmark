"""Content-addressed private train/validation bundles. Do not create new versions on retry."""

from context import V, sha, rd, dump, record, now
from roster10 import R
import time, subprocess, zipfile, sys
import dataset9
from operator8 import OWNER


def ref(group):
    return OWNER + "/cae-" + group + "-v10"


def root(group):
    return R / "datasets" / group


def local(group):
    if group == "pilots":
        return V / "out/review9/prepared"
    if group in ("side", "beam", "phone"):
        return V.parents[1] / "Phase02/geometry_v2/out/neural10" / group
    return R / group


def verify(group):
    if group == "pilots":
        return dataset9.verify(), "cae9_lr.bin", 302
    from kaggle import api
    from kaggle.api.kaggle_api_extended import ApiGetDatasetRequest

    dst = root(group)
    spec = rd(dst / "receipt.json")
    assert spec["ref"] == ref(group) and spec["manifest"] == sha(
        local(group) / "ready.json"
    )
    q = ApiGetDatasetRequest()
    q.owner_slug, q.dataset_slug = spec["ref"].split("/")
    with api.build_kaggle_client() as c:
        ds = c.datasets.dataset_api_client.get_dataset(q)
        assert ds.is_private is True and ds.current_version_number == 1
    return spec, spec["blob"], spec["members"]


def package(group):
    assert group in ("dynamic", "thermal", "housing", "side", "beam", "phone")
    dst = root(group)
    if (dst / "confirmed.json").exists():
        return verify(group)
    src = local(group)
    files = rd(src / "ready.json")
    assert files and all(name.endswith(".pt") and "/" not in name for name in files)
    if group == "dynamic":
        assert len(files) == 775
    assert not (R / "STOP").exists()
    if not (dst / "receipt.json").exists():
        record(
            dst,
            dict(
                group=group,
                private=True,
                manifest=sha(src / "ready.json"),
                splits=["train", "val"],
            ),
        )
        folder = dst / "files"
        folder.mkdir()
        blob = folder / ("cae10_" + group + ".bin")
        with zipfile.ZipFile(blob, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for name, h in sorted(files.items()):
                assert sha(src / name) == h
                z.write(src / name, name)
        dump(
            folder / "dataset-metadata.json",
            dict(
                id=ref(group),
                title=ref(group).split("/")[1],
                licenses=[dict(name="other")],
            ),
        )
        dump(
            dst / "receipt.json",
            dict(
                ref=ref(group),
                manifest=sha(src / "ready.json"),
                length=blob.stat().st_size,
                blob=blob.name,
                members=len(files),
                sha256=sha(blob),
            ),
        )
    if not (dst / "attempt.json").exists():
        assert not (R / "STOP").exists()
        with (dst / "attempt.json").open("x") as f:
            print(now(), file=f)
        subprocess.run(
            ["kaggle", "datasets", "create", "--path", str(dst / "files"), "--quiet"],
            check=True,
            timeout=2400,
        )
    for _ in range(120):
        status = subprocess.run(
            ["kaggle", "datasets", "status", ref(group)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if status.returncode == 0 and "ready" in status.stdout.lower():
            result = verify(group)
            dump(
                dst / "confirmed.json",
                dict(receipt=sha(dst / "receipt.json"), at=now()),
            )
            print(now(), result, flush=True)
            return result
        time.sleep(10)
    raise RuntimeError("not confirmed, do not resubmit")


if __name__ == "__main__":
    package(sys.argv[1])
