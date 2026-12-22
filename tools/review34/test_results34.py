import pytest
from results34 import D, compare, rows


def test_paired_reference():
    controls = rows(D / "reference.csv")
    summary, base = compare(controls)
    assert len(summary) == 12 and set(base) == {"E03", "E10"}
    assert all(r["no_worse"] and r["reduction"] == 0 for r in summary)
    for altered in [
        controls[:-1],
        controls + controls[:1],
        [dict(controls[0], matched_mean=0)] + controls[1:],
    ]:
        with pytest.raises(AssertionError):
            compare(altered)


def test_direction_uses_each_example():
    original = [
        r
        for r in rows(D / "reference.csv")
        if r["model"] == "geotransolver" and r["seed"] == "41"
    ]
    changes = [
        dict(
            r,
            multiplier=2,
            rate=0.0001,
            case_pct=float(r["case_pct"]) * f,
            run_id=r["run_id"] + "b",
        )
        for r, f in zip(original, (1.01, 0.80))
    ]
    both, _ = compare(original + changes)
    assert both[-1]["reduction"] > 5 and not both[-1]["no_worse"]


def test_separate_legacy_pilots_but_detect_any_change():
    from results34 import inspect_previous

    previous = {
        "m": {"spec": {"role": "main"}},
        "p": {"spec": {"role": "pilot"}, "owner": "waiting"},
    }
    plan = {"m": previous["m"]["spec"]}
    assert set(inspect_previous(previous, previous, plan)) == {"m"}
    with pytest.raises(AssertionError):
        inspect_previous(previous, dict(previous, p={"owner": "pc"}), plan)
    with pytest.raises(AssertionError):
        inspect_previous(previous, previous, {})
