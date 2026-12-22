from check33 import finish, interval


def test_never_use_short_history():
    assert finish(False, 0.0, 5.0) == "incomplete"
    assert finish(True, 5.0, 5.0) == "insufficient"
    assert finish(True, 4.0, 5.0) == "passes"


def test_bootstrap_cases():
    assert interval([2.0] * 8) == [2.0] * 3
    assert interval([0.0, 2.0]) == [1.0, 0.0, 2.0]
