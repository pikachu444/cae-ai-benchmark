import pytest
from forecast34 import envelope


def example():
    stages = ["verified", "investigate", "training", "fit", "reserved", "queued"]
    jobs = {}
    specs = {}
    weights = {}
    for i, stage in enumerate(stages):
        name = str(i)
        weights[name] = 0.45
        specs[name] = {
            "track": "p1_dynamic",
            "ex": "E08",
            "model": name,
            "updates": 8000,
        }
        jobs[name] = {
            "owner": "k2" if stage == "queued" else "pc",
            "stage": stage,
            "spec": specs[name],
            "run_id": name,
        }
    return [
        specs,
        {"jobs": jobs, "model_hold": {"4": {}}},
        "2026-12-22T15:00:00+00:00",
        weights,
        {"E08": {"elements": {"mean": 250}}},
        1.5,
        {"key": "2", "state": {"step": 4000, "run_id": "2"}},
    ]


def test_no_double_count_of_closed_or_external():
    data = envelope(*example())
    assert data["counts"] == {
        "ready": 2,
        "held": 1,
        "verified": 1,
        "investigate": 1,
        "k2": 1,
    }
    assert (
        data["runnable"]["regular_hours"] == 1.5
        and data["conditional"]["regular_hours"] == 2.5
    )
    assert data["conditional"]["limited_end"] == "2026-12-23T06:15+09:00"


def test_stale_progress_does_not_deduct():
    args = example()
    args[-1]["state"]["run_id"] = "old"
    with pytest.raises(AssertionError):
        envelope(*args)
