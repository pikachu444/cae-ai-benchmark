from space33 import np, decompose, QuadraticFEM, ch, crossing
from patch33 import beam, on_free
from scipy.sparse.linalg import spsolve


def test_material_interface():
    m = beam()
    a = np.zeros(m.n_elems, int)
    assert not crossing(m.elems, a, m.n_nodes).any()
    a[0] = 1
    flag = crossing(m.elems, a, m.n_nodes)
    assert flag[0] and not flag[-1]


def test_orthogonality():
    m = beam()
    it = QuadraticFEM(m)
    x, c = it.nodes, it.conn_q
    free = on_free(x)
    a = np.ones(m.n_elems)
    y = np.random.default_rng(31).normal(0, 0.001, x.shape) * free
    for nl in (False, True):
        results = decompose(x, c, free, a, a, y, y * 0, a, nl, spsolve)
        assert 0 < results["orthogonal_pct"] < 100 and results["closure"] < 1.0e-10


def test_point_error_signed_and_split():
    m = beam()
    it = QuadraticFEM(m)
    x, c = it.nodes, it.conn_q
    free = on_free(x)
    a = np.ones(m.n_elems)
    y = np.zeros_like(x)
    i = np.argmax(x[:, 0])
    for sign in [1, -1]:
        y[:, 2] = sign * x[:, 0] / 100
        r = decompose(x, c, free, a, a, y, y * 0, a, False, spsolve, point=i)
        np.testing.assert_allclose(
            [r["shortfall_mm"], r["inside_mm"], r["outside_mm"]],
            [0.08, 0.08, 0],
            atol=1e-10,
        )


def test_point_direction_not_clamped():
    from point33 import report

    r = dict(
        shortfall_mm=1.0,
        outside_mm=1.5,
        inside_mm=-0.5,
        orthogonal_pct=88.0,
        interface_volume_pct=0.0,
        interface_error_pct=0.0,
        closure=1e-13,
        solve_residual=1e-12,
    )
    stats = report([r])
    assert stats["mean_mm"] == [1.0, 1.5, -0.5] and stats["inside_positive"] == 0
