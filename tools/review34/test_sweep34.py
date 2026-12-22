import pytest
from sweep34 import pair_checks, original, INITIAL


def test_reject_changed_pair():
    _, a, _ = original(*INITIAL[0][:3])
    b = dict(a, rate=a["rate"] * 0.5, config="new", session="next", run_id="new")
    pair_checks(a, b, 0.5)
    for name in (
        "cases",
        "order",
        "initial",
        "machine",
        "arm",
        "seed",
        "zero",
        "train_mean",
        "matched_mean",
        "rate",
    ):
        with pytest.raises(AssertionError):
            pair_checks(a, dict(b, **{name: None}), 0.5)
    with pytest.raises(AssertionError):
        pair_checks(a, dict(b, case_pct=float("nan")), 0.5)
