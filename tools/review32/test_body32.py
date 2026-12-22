from body32 import measure, identity, np


def test_drop_rigid_plate():
    a = dict(
        parts=[dict(id=2, rigid=True)],
        node_part=np.array([2, 1, 1, 1]),
        quad=np.array([[1, 2, 3, 3], [0, 0, 0, 0]]),
        part=np.array([1, 2]),
    )
    m, key = identity(a)
    a["quad"][1] = 1
    assert m.tolist() == [False, True, True, True] and identity(a)[1] == key


def test_history_scale():
    assert measure(np.ones((2, 3, 3)), 0) == dict(rel_pct=100.0, rmse_mm=1.0)
