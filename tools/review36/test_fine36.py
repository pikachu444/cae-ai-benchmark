import pytest
import torch
from fine36 import l2, score


def fields():
    truth = torch.zeros(12, 3, 3)
    truth[:, 0, 2] = torch.arange(1.0, 13.0)
    truth[4, 0, 2] = 20.0  # 2.5 ms, between two 2 ms frames
    truth[:, 2] = 100.0  # impactor
    return truth, torch.tensor([True, True, False])


def test_impactor_error_is_not_scored():
    truth, body = fields()
    wrong = truth.clone()
    wrong[:, 2] = 0
    assert l2(wrong, truth, body)["relative_pct"] == 0


def test_peak_between_coarse_frames_is_seen():
    truth, body = fields()
    missed = truth.clone()
    missed[4, 0, 2] = 5.0
    r = score("transolver", missed, truth, body, body, 20.0)
    assert r["coarse"]["relative_pct"] == 0
    assert r["fine"]["relative_pct"] > 0
    assert r["peak_error_pct"] == pytest.approx(-40)
    assert r["peak_floor_pct"] == 0


def test_two_millisecond_model_is_refused():
    truth, body = fields()
    with pytest.raises(ValueError):
        score("meshgraphnet_ar", truth, truth, body, body, 20.0)
