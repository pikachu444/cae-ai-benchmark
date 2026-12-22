from check33 import finish, interval


def test_never_use_short_history():
    assert finish(False, 0.0, 5.0) == "incomplete"
    assert finish(True, 5.0, 5.0) == "insufficient"
    assert finish(True, 4.0, 5.0) == "passes"


def test_bootstrap_cases():
    assert interval([2.0] * 8) == [2.0] * 3
    assert interval([0.0, 2.0]) == [1.0, 0.0, 2.0]


def test_disjoint_intervals():
    from check33 import windows, np
    import pytest

    y = np.zeros((120, 3, 3))
    x = np.zeros((120, 1, 3))
    x[19] = 1
    x[20] = x[59] = 2
    x[60] = 3
    score = windows(dict(mean=x), y)
    assert score == pytest.approx(
        dict(
            mean_0_10_mm=(1 / 20) ** 0.5,
            mean_10_30_mm=(8 / 40) ** 0.5,
            mean_30_60_mm=(9 / 60) ** 0.5,
        )
    )
    with pytest.raises(AssertionError):
        windows(dict(mean=x[:-1]), y)
