from td32 import make, snapshot, torch, ARMS, passed


def test_one_factor():
    xi = torch.linspace(0.1, 0.9, 24, dtype=torch.float64).view(8, 3)
    mu = xi[:2].flatten()
    free = torch.ones_like(xi, dtype=torch.bool)
    free[0, 2] = False
    trial = {k: make(k) for k in ARMS}
    outputs = {k: v(xi, mu, free) for k, v in trial.items()}
    for k in ARMS:
        if k == "seed42":
            assert not torch.allclose(outputs[k], outputs["control"])
        else:
            torch.testing.assert_close(
                outputs[k], outputs["control"], atol=1e-17, rtol=0
            )
        torch.testing.assert_close(snapshot(trial[k], k)(xi, mu, free), outputs[k])
    outputs["rank8"].sum().backward()
    assert (
        torch.count_nonzero(trial["rank8"].parametrizations.amplitude.original.grad[4:])
        == 12
    )


def test_same_limits():
    assert passed(dict(r_ratio=0.01, delta=0.001))
    assert not passed(dict(r_ratio=0.0101, delta=0))
    assert not passed(dict(r_ratio=0.0001, delta=0.0011))
