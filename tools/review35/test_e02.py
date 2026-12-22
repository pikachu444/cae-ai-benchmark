import numpy as np
import torch
import pytest
from inputs35 import coverage
from table35 import group, cohorts
from replay35 import field_diff, evidence


def test_inside_range_outside_hull():
    train = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    result = coverage(train, np.asarray([0.8, 0.8, 0.8]))
    assert not result["outside"] and not result["inside_hull"]
    assert coverage(train, np.asarray([0.1, 0.1, 0.1]))["inside_hull"]
    assert coverage(train, np.asarray([1.1, 0.4, 0.4]))["outside"] == ["angle"]


def test_case_mean_distinct_from_pooled():
    rec = [
        dict(relative_pct=100, rmse_mm=1, sse_mm2=1, ref_mm2=1),
        dict(relative_pct=0, rmse_mm=0, sse_mm2=0, ref_mm2=99),
    ]
    assert group(rec)["relative_pct"] == 50 and group(rec)["pooled_pct"] == 10


def test_rigid_removed():
    a = torch.zeros(2, 2, 3)
    other = a.clone()
    other[:, 1, :] = 100
    assert field_diff(a, other, torch.tensor([True, False])) == 0


def test_exact_ids():
    _, m = evidence()
    assert (len(m["train"]), len(m["val"])) == (40, 6)
    assert not set(m["train"]) & set(m["val"])


def test_all_cases_retained():
    c = cohorts(["a", "b"], dict(a=dict(angle=4), b=dict(angle=3)))
    assert c["all"] == ["a", "b"] and c["below4"] == ["b"] and c["from4"] == ["a"]


def test_validation_is_joined_by_model_and_id():
    from replay35 import rows, V, active_jobs, captured
    from table35 import fields, inspect_fields, load_case, ROOT

    _, m = evidence()
    k, j = next(
        (k, j) for k, j in active_jobs() if j["spec"]["model"] == "meshgraphnet"
    )
    folder, result = captured(k, j)
    bundle = fields(folder, m, result)
    rid = "E02_0074"
    sample = load_case(ROOT, rid)
    answer = inspect_fields(sample, bundle[rid], result["config_sha256"])
    old = {
        (v["id"], v["model"]): float(v["relative_pct"])
        for v in rows(folder / "fields.scored.csv")
    }
    assert answer["relative_pct"] == pytest.approx(old[rid, "meshgraphnet"])
    assert answer["relative_pct"] != pytest.approx(old[rid, "matched_mean"])
    assert answer["ref_x6_z120"] > 20 and answer["pred_x6_z120"] < 2
    with pytest.raises(AssertionError):
        inspect_fields(sample, dict(bundle[rid], ticks=[6]), result["config_sha256"])


def test_observer_refuses_unsigned_change(tmp_path, monkeypatch):
    import watch35 as w

    monkeypatch.setattr(w, "V", tmp_path)
    roster = {str(k): {"ex": "E02"} for k in range(7)}
    jobs = {k: {"stage": "reserved", "spec": s} for k, s in roster.items()}
    assert not w.ready(jobs, roster)
    jobs["0"]["spec"] = {"ex": "E10"}
    with pytest.raises(AssertionError):
        w.ready(jobs, roster)
