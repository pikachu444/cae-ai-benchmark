import pytest
from prep34 import original, MODELS, EXAMPLES, key, RATES, assets, GEO, G, D


def test_proofs_and_private_inputs():
    for m in MODELS:
        for e in EXAMPLES:
            for s in [41, 42]:
                c, r, w = original(m, e, s)
                assert r["rate"] == RATES[m] and c["pc_owner"] == w.name
                assert "test" not in c["examples"][e]
                assert not key(m, e, s, 2) == w.name


def test_geo_schedule_only_change(tmp_path, monkeypatch):
    monkeypatch.setattr("prep34.D", tmp_path)
    assert len(assets()) == 2
    before = (G / "geo_fixed27.py").read_text()
    current = (tmp_path / "geo_fixed34.py").read_text()
    assert (
        len(
            [
                a
                for a, b in zip(before.splitlines(), current.splitlines(), strict=True)
                if a != b
            ]
        )
        == 1
    )


def test_prohibit_ar():
    with pytest.raises(AssertionError):
        original("meshgraphnet_ar", "E03", 41)
