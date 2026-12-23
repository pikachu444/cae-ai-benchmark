from types import SimpleNamespace

import pytest
import torch
from policy38 import STREAMS
from unit38 import apply

META = dict(train=["a"], files={"E09.pt": "x"})


def spec(model):
    return dict(
        id=f"eq38-r16-p1_dynamic-{model}-E09-s41", ex="E09", model=model, track="p1_dynamic"
    )


@pytest.mark.parametrize("name", ["transolver", "meshgraphnet", "figconvunet"])
def test_increment_is_scaled_once_and_weights_stay(name):
    class Backbone(torch.nn.Linear):
        def forward(self, x):
            out = super().forward(x)
            return (out, x) if name == "figconvunet" else out

    net = Backbone(4, 6)
    model = SimpleNamespace(name=name, horizon=2, net=SimpleNamespace(net=net))
    x = torch.randn(5, 4)
    first = lambda: net(x)[0] if name == "figconvunet" else net(x)
    before, weights = first(), [p.clone() for p in net.parameters()]
    package = dict(output_units38=dict(E09=dict(train_ids=["a"], data="x", scale=0.05)))
    apply(SimpleNamespace(model=model), spec(name), package, META)
    assert torch.allclose(first(), 0.05 * before)
    assert all(torch.equal(a, b) for a, b in zip(weights, net.parameters()))
    with pytest.raises(AssertionError):
        apply(SimpleNamespace(model=model), spec(name), package, META)


def package(streams, data="x"):
    return dict(statistics38=dict(E09=dict(train_ids=["a"], data=data, streams=streams)))


def test_recurrent_statistics_are_replaced():
    old = {k: (torch.zeros(3), torch.ones(3)) for k in STREAMS}
    trial = SimpleNamespace(cal=old)
    streams = {k: [[1.0] * 3, [2.0] * 3] for k in STREAMS}
    apply(trial, spec("meshgraphnet_ar"), package(streams), META)
    assert all(torch.equal(trial.cal[k][1], torch.full((3,), 2.0)) for k in STREAMS)
    assert trial.cal["output"][0].dtype == torch.float32


def test_wrong_data_or_shape_is_refused():
    trial = SimpleNamespace(cal={k: (torch.zeros(3), torch.ones(3)) for k in STREAMS})
    streams = {k: [[1.0] * 3, [2.0] * 3] for k in STREAMS}
    with pytest.raises(AssertionError):
        apply(trial, spec("meshgraphnet_ar"), package(streams, "other"), META)
    streams["world"] = [[1.0], [2.0]]
    with pytest.raises(AssertionError):
        apply(trial, spec("meshgraphnet_ar"), package(streams), META)
