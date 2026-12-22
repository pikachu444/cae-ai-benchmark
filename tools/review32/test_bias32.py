from bias32 import split_error, np
import pytest


def test_direction_and_scale():
    result = split_error(np.array([0.6, 0.3]), np.array([1.0, 0.0]))
    np.testing.assert_allclose(result, [0.6, 0.3, 0.5])
    with pytest.raises(ValueError):
        split_error(np.ones(2), np.zeros(2))
