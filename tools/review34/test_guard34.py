from guard34 import require_live, planned, GEO, AR, TRANS, PIN, sha, RULE
import pytest


def test_transition():
    q = dict(
        jobs={
            GEO: dict(owner="pc", stage="training", run_id="A"),
            AR: dict(owner="pc", stage="fit"),
            TRANS: dict(owner="pc", stage="fit"),
        }
    )
    x = dict(key=GEO, state=dict(run_id="A", step=1), stop=False)
    require_live(q, x)
    for change in [
        dict(key=AR),
        dict(stop=True),
        dict(state=dict(run_id="B", step=33)),
        dict(state=dict(run_id="A", step=8000)),
    ]:
        with pytest.raises(AssertionError):
            require_live(q, dict(x, **change))
    q["jobs"][AR]["session"] = "prior"
    with pytest.raises(AssertionError):
        require_live(q, x)


def test_planned_stop_only():
    ok = dict(trace="resume29.py in forbid\nRuntimeError: STOP\n")
    assert planned(ok, "resume29")
    assert not planned(dict(trace=ok["trace"] + "AssertionError"), "resume29")
    assert not planned(ok, "transition30")
    assert sha(RULE) == PIN
