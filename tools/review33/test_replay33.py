from replay33 import roster, qualify, instrument


def test_development_ids():
    assert [r["case"] + r["layout"] for r in roster().values()] == [
        "01B",
        "02A",
        "01D",
        "02B",
    ]


def test_full_duration_and_limits():
    cfg = qualify()
    assert cfg["seconds"] == 3600 and cfg["end"] == 60.05
    src = instrument()
    assert (
        "energy>1.25*initial" in src
        and "peak>2." in src
        and "self_peak>=.98" in src
        and "cpu=" in src
    )
