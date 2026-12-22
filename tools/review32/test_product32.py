from product32 import metrics, np
import pytest


def test_constrained_input_rejection():
    x = np.array([[0.0, 1.0, 2.0]])
    mask = x > 0
    y = x.copy()
    y[~mask] = 0.2
    with pytest.raises(AssertionError):
        metrics(y, x, mask)
    assert metrics(2 * x, x, mask)["free_relative_pct"] == 100
