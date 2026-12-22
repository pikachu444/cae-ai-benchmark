import pytest
import numpy as np
from scipy.sparse import csc_matrix
from phone33 import roster, deploy, cholesky, LIB


def test_validation_only():
    assert all(x["split"] == "val" for x in roster())
    with pytest.raises(ValueError):
        deploy(dict(split="test"))


@pytest.mark.skipif(not LIB.exists(), reason="optional sparse backend not built")
def test_positive_factor():
    mat = csc_matrix([[5.0, 2.0], [2.0, 3.0]])
    f = np.array([-3.0, 1.0])
    np.testing.assert_allclose(mat @ cholesky(mat, f), f, atol=1.0e-13)
    with pytest.raises(ArithmeticError):
        cholesky(csc_matrix([[0.0, 0.0], [0.0, 0.0]]), f)
