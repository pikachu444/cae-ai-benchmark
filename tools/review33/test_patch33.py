from patch33 import beam, tip, lagrange, lt, LinearFEM, QuadraticFEM, simplex_rule, np


def test_orientation_and_tip():
    m = beam()
    q = QuadraticFEM(m)
    assert (m.signed_volumes() > 0).all()
    assert abs(m.signed_volumes().sum() - 32) < 1e-10
    np.testing.assert_array_equal(tip(q.nodes)[: m.n_nodes], tip(m.nodes))


def test_lagrange_rule_equality():
    m = beam()
    for it in [LinearFEM(m), QuadraticFEM(m)]:
        K = lagrange(it, 2200.0, 0.35, lt.tetra_four())
        L = lagrange(it, 2200.0, 0.35, simplex_rule(3, 2))
        assert np.max(abs((K - L).data)) < 1e-8
