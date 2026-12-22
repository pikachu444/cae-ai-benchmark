from independent34 import *
import pytest


def example():
    s = dict(
        track="p1_dynamic",
        example="E03",
        unit="mm",
        time_unit="ms",
        mode="history",
        split="synthetic",
        ids=["a"],
        stratum="demo",
        train_ids=["b"],
        validation_ids=["c"],
        training_digest="verified",
        models={"net": dict(config="f" * 64, flag="")},
        metric=sha(V / "tools/review15/score.py"),
    )
    y = torch.tensor(
        [[[1.0, 0.0, 0.0], [1.0e5, 0.0, 0.0]], [[2.0, 0.0, 0.0], [1.0e5, 0.0, 0.0]]]
    )
    mask = torch.tensor([True, False])
    ref = dict(
        id="a",
        example="E03",
        unit="mm",
        time_unit="ms",
        mask=mask,
        u_mm=y,
        ticks=[2, 4],
        mesh="same",
        baseline_train="verified",
        baselines=dict(train_mean=y / 4, matched_mean=y / 2),
        probe=dict(type="signed", nodes=[0], axis=0),
    )
    p = dict(
        id="a",
        mask=digest(mask),
        ticks=[2, 4],
        unit="mm",
        time_unit="ms",
        mesh="same",
        config="f" * 64,
        mode="history",
        u_mm=y.flip(0),
    )
    return s, ref, p


def test_seal_synthetic_once(tmp_path):
    s, r, x = example()
    b = tmp_path / "data.pt"
    torch.save(dict(reference=r, forecasts={"net": x}), b)
    s["bundles"] = {"a": dict(file=b.name, sha=sha(b))}
    path = tmp_path / "fake.json"
    dump(path, s)
    with pytest.raises(ValueError):
        score_release(path, "wrong", tmp_path)
    z = score_release(path, sha(path), tmp_path)
    assert z["scores"]["zero"]["relative_pct"]["v"] == 100
    assert z["scores"]["net"]["relative_pct"]["v"] == pytest.approx(
        100 * math.sqrt(2 / 5)
    )
    assert z["scores"]["net"]["abs_peak_time_ms"]["v"] == 2
    with pytest.raises(FileExistsError):
        score_release(path, sha(path), tmp_path)


def test_reject_misalignment():
    s, r, x = example()
    for d in [
        dict(id="b"),
        dict(ticks=[1, 3]),
        dict(mesh="different"),
        dict(unit="m"),
        dict(mask="no"),
        dict(config="old"),
        dict(mode="one_step"),
    ]:
        with pytest.raises(ValueError):
            one(s, "a", r, {"net": dict(x, **d)})
    with pytest.raises(ValueError):
        one(s, "a", r, {})


def test_no_leaks_or_ineligible():
    s, r, x = example()
    for d in [
        dict(track="p1_static"),
        dict(ids=["a", "a"]),
        dict(ids=["b"]),
        dict(split="independent", frozen=False),
        dict(split="independent", frozen=True, stratum="test", ids=["c"]),
    ]:
        with pytest.raises(ValueError):
            check_plan({**s, **d})


def test_signed_static_and_panel():
    u = torch.tensor([[[-3.0, -1.0, 1.0], [1.0, 2.0, -5.0]]])
    assert (
        response(u, [0], dict(type="maximum_abs", axis=2, nodes=[0, 1]))["value"] == 5
    )
    assert response(u, [0], dict(type="signed", axis=0, nodes=[0]))["value"] == -3


def test_unequal_durations_no_future_values():
    from heldout_check34 import means

    x = np.zeros((1, 3))
    part = np.ones(1)
    train = [
        (torch.ones((1, 1, 3)), x, part, "a"),
        (torch.ones((3, 1, 3)) * 3, x, part, "b"),
    ]
    mask = torch.tensor([True])
    ans = means(train, 3, mask, x, part, "a")
    assert ans["matched_mean"][:, 0, 2].tolist() == [1, 3, 3]
    assert ans["train_mean"][:, 0, 2].tolist() == [2, 3, 3]
    with pytest.raises(ValueError):
        means(train, 4, mask, x, part, "a")


@pytest.mark.parametrize(
    "track,ex", [("p1_static", "E8"), ("p1_static", "E9"), ("p2_phone", "09")]
)
def test_full_static_cases_remain_signed(track, ex):
    s, r, x = example()
    s.update(track=track, example=ex, mode="static")
    y = torch.tensor([[[0.0, 0.0, -2.0], [0.0, 0.0, 1.0]]])
    mask = torch.ones(2, dtype=torch.bool)
    r.update(
        example=ex,
        mask=mask,
        u_mm=y,
        ticks=[0],
        probe=dict(type="signed", axis=2, nodes=[0]),
        baselines=dict(train_mean=y / 4, matched_mean=y / 2),
    )
    x.update(mask=digest(mask), ticks=[0], mode="static", u_mm=-y)
    lines = one(s, "a", r, dict(net=x))
    case = next(v for v in lines if v["model"] == "net")
    assert case["reference_mm"] == -2 and case["predicted_mm"] == 2
    info = summarize(lines, s)["scores"]["net"]
    assert info["abs_probe_mm"]["v"] == 4 and info["pooled_pct"] == 200
    assert "abs_peak_time_ms" not in info


def test_weighting_and_ci_paired_by_design():
    s, r, x = example()
    s["ids"] = ["a", "d"]
    lines = []
    for tag, scale in [("a", 1.0), ("d", 3.0)]:
        y = r["u_mm"] * scale
        pred = y if tag == "a" else y * 0
        lines.extend(
            one(s, tag, dict(r, id=tag, u_mm=y), dict(net=dict(x, id=tag, u_mm=pred)))
        )
    out = summarize(lines[::-1], s)
    model = out["scores"]["net"]
    assert model["relative_pct"]["v"] == 50
    assert model["pooled_pct"] == pytest.approx(100 * math.sqrt(0.9))
    assert out["paired"][0]["delta_pp"]["v"] == -50
    assert summarize(lines, s) == out
    with pytest.raises(ValueError):
        summarize(lines[:-1], s)
