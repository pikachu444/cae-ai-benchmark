from subspace32 import np, basis, outside


def test_projection():
    B = basis(np.linspace(0, 1, 5)[:, None], [np.array([0.0, 1.0])])
    data = np.column_stack([np.arange(5), [0, 1, -2, 1, 0]])
    err, rank = outside(B, data)
    assert rank == 2
    np.testing.assert_allclose(err, [0, 6], atol=1e-13)
