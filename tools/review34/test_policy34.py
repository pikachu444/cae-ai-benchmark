import pytest
from policy34 import choose, same_direction, EXAMPLES, INITIAL, MODELS, schedule, key


def test_equal_example_weight_not_mean_gain():
    assert choose({1: [10, 90], 2: [5, 90]}) == 2
    assert choose({1: [10, 90], 2: [6, 90]}) == 1
    assert choose({1: [10, 90], 0.5: [11, 39]}) == 1
    assert choose({1: [10, 90], 0.5: [10, 85], 2: [5, 90], 4: [6, 89]}) == 0.5
    assert not same_direction([7, 3], [6, 3.01])
    assert same_direction([7, 3], [6.99, 3])
    assert not same_direction([7, 3], [7, 3])


def test_failure_cannot_qualify():
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            choose({1: [3, 5], 2: [1, value]})


def test_no_ar_no_repeat():
    assert len(INITIAL) == len({key(*i) for i in INITIAL}) == 24
    assert all(t[0] != "meshgraphnet_ar" and t[3] != 1 and t[2] == 41 for t in INITIAL)


def test_extend_once_then_verify():
    base = {(m, e, s): 10 for e in EXAMPLES for s in (41, 42) for m in MODELS}
    done = {i: 10 for i in INITIAL}
    assert schedule(base, done)[0] == []
    left, right = MODELS[:2]
    for e in EXAMPLES:
        done[left, e, 41, 0.5] = done[right, e, 41, 2] = 8
    extra, _ = schedule(base, done)
    assert extra == [
        (m, e, 41, x) for m, x in ((left, 0.25), (right, 4)) for e in EXAMPLES
    ]
    for k in extra:
        done[k] = 7 if k[0] == left else 9
    repeat, _ = schedule(base, done)
    assert repeat == [
        (m, e, 42, x) for m, x in ((left, 0.25), (right, 2)) for e in EXAMPLES
    ]
    for k in repeat:
        done[k] = 9.9 if k[0] == left else 11
    todo, results = schedule(base, done)
    assert (
        not todo and results[left]["factor"] == 0.25 and results[right]["factor"] == 1
    )
    with pytest.raises(ValueError):
        schedule(base, {**done, (right, "E10", 42, 4): 2})
