from trace32 import instrumentation, SOL


def test_observe_no_limits_changed():
    raw = (SOL / "impact_assembly.cpp").read_text()
    trace = instrumentation(raw)
    for token in (
        "energy>1.25*initial",
        "self_peak>=.98",
        "peak>2.",
        "dt=(times[frame]-t)/steps",
        "return -100-frame;",
    ):
        assert token in raw and token in trace
    assert "return -1000-frame;" in trace
