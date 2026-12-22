from freeze34 import *
import pytest


def source():
    q = rd(C / "previous.json")
    app = rd(C / "application.json")
    # Use archived settings, never a live queue mutation.
    q["jobs"] = {
        k: dict(
            owner="pc",
            spec=s,
            stage="fit" if s["ex"] == "E08" else "reserved",
            design_scaling="global_z"
            if k in app["selection29"]["scaled"]
            else "control",
        )
        for k, s in app["jobs"].items()
    }
    for k in q["secondary28"]["ids"]:
        q["jobs"][k].update(owner="k2", stage="queued")
    for k in (AR, GEO):
        q["jobs"][k].update(
            stage="verified",
            run_id="old-" + k,
            score={"verified": "x"},
            cost=dict(peak=1200),
        )
    q["scale29"]["scaled"] = app["selection29"]["scaled"]
    q["lr34"] = dict(stage="validated")
    return q, app


def options(bits):
    return {
        m: dict(
            factor=x, rate=RATES[m] * x, reason="confirmed" if x != 1 else "retained"
        )
        for i, m in enumerate(MODELS)
        for x in (2 if bits & (1 << i) else 1,)
    }


def test_all_selections():
    raw, app = source()
    for bits in range(64):
        q, a, changes = revise(raw, app, options(bits))
        assert len(changes) == bits.bit_count() * 12
        assert (GEO in q["prior34"]) == bool(bits & 1)
        if not bits:
            assert app == a
        for k in raw["secondary28"]["ids"]:
            assert q["jobs"][k] == raw["jobs"][k]
        assert q["jobs"][AR] == raw["jobs"][AR]


def test_no_update_to_running_or_unconfirmed():
    q, app = source()
    opt = options(1)
    opt["geotransolver"]["reason"] = "not_replicated"
    with pytest.raises(AssertionError):
        revise(q, app, opt)
    q["jobs"][GEO].update(stage="training", score=None)
    with pytest.raises(AssertionError):
        revise(q, app, options(1))


def test_keep_hold_on_unchanged():
    q, app = source()
    q["jobs"][GEO]["stage"] = "investigate"
    q["model_hold"] = {"geotransolver": dict(id=GEO)}
    a, _, _ = revise(q, app, options(0))
    assert a["model_hold"] == q["model_hold"]
    b, _, _ = revise(q, app, options(1))
    assert (
        not b["model_hold"]
        and b["prior34"][GEO]["hold"] == q["model_hold"]["geotransolver"]
    )
