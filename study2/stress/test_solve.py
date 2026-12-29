import runpy
from pathlib import Path

import numpy as np
import pytest

import solve
from compare import difference

ORIGINAL = "/H3D/DT\n0 0.05\n/H3D/NODA/DIS\n/H3D/NODA/DIS/TMAX\n/H3D/NODA/CONT/TMAX\n/RUN/G01/1/\n60.05\n"


def test_engine_file_keeps_every_original_request():
    text = solve.engine_file(ORIGINAL)
    assert text.startswith("/H3D/DT\n0 0.5\n")
    assert text[len("/H3D/DT\n0 0.5\n") :].startswith(ORIGINAL[len("/H3D/DT\n0 0.05\n") :])
    assert "/H3D/SHELL/VONM/TMAX\n" in text and "/H3D/SHELL/EPSP/NPT=ALL\n" in text
    with pytest.raises(ValueError):
        solve.engine_file(ORIGINAL.replace("/H3D/NODA/DIS/TMAX\n", ""))


def test_flow_curve_matches_the_deck_material():
    materials = Path(solve.__file__).parents[1] / "src/mesher/materials.py"
    space = runpy.run_path(str(materials), run_name="materials")
    assert tuple(solve.STRAIN) == space["STRAIN"]
    assert tuple(solve.FLOW) == space["MATERIALS"]["DP590"].stress
    assert solve.flow_stress(np.array(0.9)) == pytest.approx(0.82 + 0.085)


def test_von_mises_of_uniaxial_and_shear():
    s = np.array([[0.5, 0, 0], [0, 0, 0.1], [0.2, 0.2, 0]])
    assert solve.von_mises(s) == pytest.approx([0.5, 0.1 * 3**0.5, 0.2])


def test_rounding_error():
    x = np.random.default_rng(0).uniform(-1, 1, 1000).astype("f4")
    assert (abs(solve.rounded(x) / x - 1) < 3e-4).all()


def test_difference_interpolates_saved_frames():
    t = np.array([0.0, 4.0, 6.0, *range(10, 65, 5)])
    u = np.repeat(t[:, None], 6, 1).reshape(-1, 2, 3)
    old = np.repeat(np.arange(0, 65, 5.0)[:, None], 6, 1).reshape(-1, 2, 3)
    assert max(difference(dict(time=t, displacement=u), dict(displacement_mm=old))) < 1e-9
