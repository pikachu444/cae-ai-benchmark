from flux33 import APPROVED, constant, edge_gradient, derivatives


def test_no_locked_joint():
    assert all("WELD" not in opt for opt in APPROVED)


def test_stress_patch():
    assert constant(edge_gradient.derivatives) < 1e-8 < constant(derivatives)
