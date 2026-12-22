from components33 import domain, summarize, np


def test_geometry():
    for name in ["tri", "bend", "stretch", "tube", "free", "weld"]:
        x, q, p, i, bc, g, A, h, m = domain(name)
        J = np.add.reduceat(x[i, :, None] * g[:, None, :], p[:-1], axis=0)
        np.testing.assert_allclose(
            J.transpose(0, 2, 1) @ J,
            np.broadcast_to(np.eye(2), (len(q), 2, 2)),
            atol=1e-9,
        )
        assert A.min() > 0


def test_no_out_of_plane_index_mixup():
    x = np.zeros((1, 114))
    x[0, 113] = 5
    assert summarize("bounce", x, x)[1][0] == 1


def test_locality_does_not_change_elements():
    from strip33 import individual

    local = individual("tube")
    for i in (0, 1, 4, 6, 7, 8):
        np.testing.assert_array_equal(local[i], domain("tube")[i])
    assert np.all(np.diff(local[2]) == 4)
