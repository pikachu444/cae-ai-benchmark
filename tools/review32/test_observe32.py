from observe32 import evidence, KEY
import pytest


def test_manifest_run_and_first_update():
    spec = dict(id=KEY, rate=5e-5)
    job = dict(
        run_id="new",
        manifest="sha",
        session="session",
        spec=spec,
        owner="pc",
        design_scaling="global_z",
    )
    started = dict(job, commit="abc", machine="RTX3060")
    live = dict(
        at="now",
        key=KEY,
        job=started,
        state=dict(step=0, stage="training", run_id="new"),
    )
    assert evidence(live, job, started, spec) is None
    live["state"]["step"] = 10
    assert evidence(live, job, started, spec)["step"] == 10
    for bad in [
        dict(job, owner="kaggle"),
        dict(job, session="stale"),
        dict(job, manifest="old"),
    ]:
        with pytest.raises(ValueError):
            evidence(live, bad, started, spec)
    live["state"]["run_id"] = "old"
    with pytest.raises(ValueError):
        evidence(live, job, started, spec)
