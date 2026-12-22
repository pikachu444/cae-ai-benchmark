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
