import csv
from pathlib import Path

import pytest
from pack38 import EXTRA_INDEX, merge

from context import rows, table


def raw(folder, ids):
    source = [r for r in rows(Path(__file__).resolve().parents[2] / "conf/index.csv")]
    chosen = [r for r in source if r["run_id"] in ids]
    folder.mkdir()
    table(folder / "index.csv", chosen)
    for r in chosen:
        if r["split"] != "test":
            (folder / r["example"] / (r["run_id"] + ".zarr")).mkdir(parents=True)
    return chosen


def test_extra_designs_are_training_only_and_new():
    source = rows(Path(__file__).resolve().parents[2] / "conf/index.csv")
    extra = rows(EXTRA_INDEX)
    assert len(extra) == 12 and {r["split"] for r in extra} == {"train"}
    assert all(r["qc"] == "full_v2" and r["termination"] == "normal" for r in extra)
    assert not {r["run_id"] for r in source} & {r["run_id"] for r in extra}
    kept = [r["split"] for r in source if r["example"].startswith("E02")]
    assert (kept.count("train"), kept.count("val"), kept.count("test")) == (40, 6, 10)


def test_merge_keeps_old_rows_and_finds_every_store(tmp_path):
    source = [r for r in rows(Path(__file__).resolve().parents[2] / "conf/index.csv")]
    ids = [
        next(r["run_id"] for r in source if r["example"][:3] == "E02" and r["split"] == s)
        for s in ("train", "val", "test")
    ]
    old = raw(tmp_path / "raw", ids)
    for r in rows(EXTRA_INDEX):
        (tmp_path / "extra" / (r["run_id"] + ".zarr")).mkdir(parents=True)
    added = merge(tmp_path / "raw", tmp_path / "extra", tmp_path / "new")
    with (tmp_path / "new/index.csv").open() as f:
        result = list(csv.DictReader(f))
    assert len(added) == 12 and len(result) == 15
    for r in old:
        assert dict(r, path="") == dict(
            next(x for x in result if x["run_id"] == r["run_id"]), path=""
        )
    assert all(Path(r["path"]).exists() for r in result if r["split"] != "test")


def test_missing_store_is_refused(tmp_path):
    raw(tmp_path / "raw", [])
    (tmp_path / "extra").mkdir()
    with pytest.raises(FileNotFoundError):
        merge(tmp_path / "raw", tmp_path / "extra", tmp_path / "new")
