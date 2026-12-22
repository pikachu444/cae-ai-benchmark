from residual32 import np, decompose
from subspace32 import basis


def test_constrained_component_excluded():
    B = basis(np.linspace(0, 1, 5)[:, None], [np.array([0.0, 1.0])])
    R = np.zeros((2, 5, 3))
    R[:, :, 1] = 1.0e9
    R[0, :, 0] = 1.0
    R[1, :, 0] = [0.0, 1.0, -2.0, 1.0, 0.0]
    free = np.ones((5, 3), bool)
    free[:, 1] = False
    a, b = decompose(B, free, R)
    np.testing.assert_allclose(a, np.sqrt([5.0, 6.0]))
    np.testing.assert_allclose(b, [0.0, 1.0], atol=1e-12)
