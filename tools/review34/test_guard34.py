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


def test_closed_trace_inside_json_only(tmp_path, monkeypatch):
    import guard34 as g

    monkeypatch.setattr(g, "P", tmp_path)
    monkeypatch.setattr(g, "GATE", tmp_path)
    path = tmp_path / "issue-resume-handoff.json"
    trace = "resume29.py in main_e08\nresume29.py in signed\nresume29.py in forbid\nRuntimeError: STOP\n"
    g.dump(path, dict(trace=trace))
    g.dump(
        tmp_path / "transition.json",
        dict(action="blocked", trace="transition30.py in bridge\n" + trace),
    )
    assert g.await_exit() == path
    g.dump(path, dict(trace=trace.replace("in main_e08", "in other")))
    with pytest.raises(AssertionError):
        g.await_exit()
