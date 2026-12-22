from handoff33 import above, promotion, hourly
import pytest


def test_gain_all_pairs():
    assert not above([])
    assert not above([5, 5, 5, "4.99999999999999999"])
    assert above([5, 5.001, 8, 30])
    assert not above([4.999, 100, 100, 100])


def test_no_second_owner_or_static_reruns():
    x = dict(model="m", id="k", track="p1_dynamic", ex="E01")
    s = {"z29-k": dict(x, id="z29-k")}
    j = {"z29-k": dict(prior="k", owner="pc", stage="fit", design_scaling="global_z")}
    prior = {
        "k": dict(
            previous=dict(stage="verified", spec=x, owner="kaggle-verified"),
            successor="z29-k",
            reason="superseded_design_scaling",
        )
    }
    assert promotion(s, j, prior, {"m": "adopt"})[0]["source"] == "kaggle-verified"
    with pytest.raises(AssertionError):
        promotion(s, dict(j, k={}), prior, {"m": "adopt"})
    with pytest.raises(AssertionError):
        promotion(s, j, prior, {"m": "retain"})
    x["track"] = "p2_phone"
    with pytest.raises(AssertionError):
        promotion(s, j, prior, {"m": "adopt"})


def test_eta_mesh():
    sizes = {k: dict(elements=dict(mean=n)) for k, n in [("E08", 1000), ("E10", 2000)]}
    assert (
        hourly(dict(model="mock", ex="E10", updates=8000), {"mock": 0.225}, sizes) == 1
    )


def test_deployed_assets_bound_to_pilot_and_roster(tmp_path):
    from handoff33 import verify_files, sha

    root = tmp_path / "continuation"
    root.mkdir()
    files = [root / "method29.py", root / "serial29.py", tmp_path / "injection29.py"]
    for file in files:
        file.write_text(file.name)
    signatures = {f.name: sha(f) for f in files}
    manifest = dict(files=signatures.copy())
    verify_files(signatures, manifest, root)
    files[2].write_text("stale")
    with pytest.raises(AssertionError):
        verify_files(signatures, manifest, root)
