from response32 import stabilization, np, peak


def test_rigid_motion_exposes_stabilization_limit():
    q = np.array([[0, 1, 2, 2], [0, 1, 2, 3]])
    u = np.ones((1, 4, 3))
    assert stabilization(u, q, np.ones(2), 1.0)[0] == 0.0
    x = np.array([[0.0, 0.0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    R = np.array([[0.0, -1, 0], [1.0, 0, 0], [0.0, 0, 1]])
    du = (x @ R.T - x)[None]
    assert np.isclose(stabilization(du, q[:1], np.ones(1), 1.0)[0], 0.006)
    assert stabilization(du, q[1:], np.ones(1), 1.0)[0] == 0.0
    assert peak([0, -2, -1]) == (2.0, 0.5)
