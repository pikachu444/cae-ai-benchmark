"""Candidate profile from component-level mechanics. The 32nd review controls stay separate."""

FLAGS = (
    "-DHIDENN_OBJECTIVE_HOURGLASS",
    "-DHIDENN_TRIANGLE_INERTIA",
    "-DHIDENN_LAYER_SECTION",
    "-DHIDENN_WELD_SPIN",
    "-DHIDENN_PLATE_VISCOSITY",
)
if __name__ == "__main__":
    from components33 import run

    assert __debug__
    run("skew", [])
    run("after", list(FLAGS))
