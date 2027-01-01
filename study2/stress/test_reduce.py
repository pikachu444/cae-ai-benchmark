import numpy as np
import pytest

import reduce as r


def test_study_1_definition():
    stress = np.array([[[3.0, 9.0, 9.0, 9.0, 2.0], [1.0, 9.0, 9.0, 9.0, 4.0]]], "f4")
    strain = np.array([[[0.5, 0.4, 0.1, 0.4, 0.6], [0.0, 0.0, 0.2, 0.0, 0.0]]], "f4")
    x = np.array([[[1.23456789, -200.000123, 0.0]]], "f4")
    out = r.reduce(dict(time=np.zeros(1), displacement=x, von_mises=stress, plastic_strain=strain))
    assert out["von_mises"].tolist() == [[3.0, 4.0]]
    np.testing.assert_array_equal(out["plastic_strain"], strain[..., 2])
    np.testing.assert_allclose(out["displacement"], x, rtol=2e-5)
    with pytest.raises(ValueError):
        r.reduce(dict(time=0, displacement=x, von_mises=stress[..., :3], plastic_strain=strain[..., :3]))


def test_only_training_and_validation_designs():
    rows = r.chosen()
    assert len(rows) == 80 and {x["split"] for x in rows} == {"train", "val"}
