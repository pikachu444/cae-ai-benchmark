from impact32 import failure_ms, errors, build, multi, LIB, np
import pytest


def test_drift_clock():
    diag = np.zeros((3, 10))
    diag[:, 0] = [0, 10, 12]
    assert failure_ms([0, 1, 2], 0.1, diag, 2) == pytest.approx(1.3)


def test_rigid_mask():
    a = np.ones((1, 2, 3))
    b = a.copy()
    b[:, 1] = 4
    assert errors(a, b, [True, False])["l2_pct"] == 0


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    path = tmp_path_factory.mktemp("shell") / "new.so"
    build(path)
    return path


@pytest.mark.parametrize("tri", [False, True])
def test_same_history(lib, tri):
    # Plate impact over a free repeated corner or a regular quadrilateral.
    q = [0, 1, 2, 2 if tri else 3]
    x = np.array(
        [
            [0.0, 0, 0],
            [4, 0, 0],
            [4, 4, 0],
            [0, 4, 0],
            [-1, -1, 1.101],
            [5, -1, 1.101],
            [5, 5, 1.101],
            [-1, 5, 1.101],
        ]
    )
    a = dict(
        params=dict(run_id="G01", mass=0.02, velocity=2.0, friction=0.1),
        x=x,
        quad=np.array([q, [4, 5, 6, 7]]),
        material=np.r_[
            7.85e-6,
            210.0,
            0.3,
            0.0,
            0.01,
            0.03,
            0.06,
            0.1,
            0.16,
            0.3,
            0.6,
            0.365,
            0.43,
            0.495,
            0.55,
            0.60,
            0.665,
            0.735,
            0.82,
        ],
        fixed=np.array([0, 1]),
        node_part=np.r_[1, 1, 1, 1, 2, 2, 2, 2],
        parts=[dict(id=2, rigid=True)],
        pairs=np.empty((0, 2), int),
        thick=np.r_[1.2, 1.0],
        part=np.r_[1, 2],
        time=np.linspace(0, 0.006, 7),
    )
    old = multi.compute(a, LIB, 0.00013)
    new = multi.compute(a, lib, 0.00013)
    assert np.abs(old[0][:, 2, :]).max() > 0
    for left, right in zip(old, new):
        np.testing.assert_array_equal(left, right)
