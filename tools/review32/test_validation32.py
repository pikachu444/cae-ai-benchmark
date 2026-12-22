from validation32 import compare, np, truth
import pytest


def test_three_masks_and_qoi():
    y = np.arange(9, dtype=float).reshape(3, 3)
    y[0] = 0
    out = compare(y, y, y != 0, 1, y)
    assert out["zero_rel_pct"] == 100 and out["solver_point_mm"] == 5
    assert out["matched_rel_pct"] == 0 and out["train_fixed_mm"] == 0
    assert out["train_point_mm"] == 6.5


def test_foreign_id_blocked():
    with pytest.raises(AssertionError):
        truth("E9", None, "not-a-validation-id")
