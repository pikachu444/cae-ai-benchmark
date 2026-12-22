import numpy as np
from coupon33 import problem, tube, CASES
import pytest


def test_case_limits():
    assert len(CASES) <= 16
    for case in CASES:
        s = problem(case)
        assert s.endswith("*END\n") and s.count("*MAT_PIECEWISE") == 1
    with pytest.raises(ValueError):
        problem("test")


def test_tube():
    x, c = tube()
    p = x[c]
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])
    assert (normals * p.mean(1)).sum(1).min() > 0
    assert len(c) == 96 and c.max() == len(x) - 1


def test_weld_control():
    w = problem("weld").split("*NODE\n")[1].split("*SET_NODE_LIST")[0]
    assert w == problem("free").split("*NODE\n")[1].split("*SET_NODE_LIST")[0]


def test_initial_velocities_and_chord_refinement():
    for i in (1, 2, 3):
        x = problem(f"mass{i}")
        assert f"        17\n{i:10d}\n*INITIAL_VELOCITY" in x
    assert len(problem("spin2")) > len(problem("spin"))


def test_rotating_skew_quad():
    deck = problem("spin4")
    assert deck.count("*BOUNDARY_PRESCRIBED_MOTION_SET") == 8
    assert "7.0000000000" in deck
