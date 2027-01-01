import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from summary42 import table


def run(model, ex, errors):
    return dict(spec=dict(model=model, ex=ex), designs=[dict(id=i, rel_pct=p, rmse_mm=p / 10) for i, p in errors.items()])


def test_e10_is_shown_with_and_without_the_scattered_design():
    r = table([run("a", "E10", {"E10_0001": 1.0, "E10_0069": 9.0}), run("b", "E10", {"E10_0001": 2.0, "E10_0069": 3.0})])["E10"]
    assert r["all"]["lowest"] == "b" and r["all"]["models"]["a"]["pct"] == 5
    assert r["without E10_0069"]["lowest"] == "a" and r["without E10_0069"]["models"]["a"]["designs"] == 1


def test_clear_difference_and_groups():
    ids = [f"G{i}" for i in range(8)]
    r = table([run("a", "01", dict.fromkeys(ids, 1.0)), run("b", "01", dict.fromkeys(ids, 2.0)), run("c", "01", {i: 1.1 + (-1) ** n for n, i in enumerate(ids)})],
              {i: "interp" if n < 4 else "extra" for n, i in enumerate(ids)})["01"]
    assert r["all"]["models"]["b"]["against_lowest"]["clear"] and not r["all"]["models"]["c"]["against_lowest"]["clear"]
    assert r["interp"]["models"]["a"]["designs"] == r["extra"]["models"]["a"]["designs"] == 4


def test_models_must_share_the_designs():
    with pytest.raises(ValueError):
        table([run("a", "E01", {"x": 1.0}), run("b", "E01", {"y": 1.0})])


def test_nothing_of_the_test_split_runs_without_approval(tmp_path, monkeypatch):
    monkeypatch.setenv("CAE_STUDY", str(Path(__file__).resolve().parents[2]))
    monkeypatch.setenv("FINAL42_WORK", str(tmp_path))
    import pack_test42 as p

    monkeypatch.setattr(p, "listed", lambda *a: pytest.fail("looked at the designs first"))
    for start in (lambda: p.test("E8"), lambda: p.release([])):
        with pytest.raises(SystemExit, match="not confirmed"):
            start()
    assert not list(tmp_path.iterdir())
