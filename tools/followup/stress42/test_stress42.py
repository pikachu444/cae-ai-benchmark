"""CPU tests without data. The comparison with the finished E06 models is in README.md."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

s = pytest.importorskip("stress42", reason="the training code package is not in this repository")

NORM = SimpleNamespace(vm=torch.tensor([0.2, 0.1]), eps=torch.tensor([0.5, 0.4]), config=dict(s.load()))


def mesh():
    return SimpleNamespace(
        coords=torch.rand(6, 3),
        shells=torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5]]),
        material_id=torch.tensor([1, s.load()["rigid_material"]]),
    )


def case(frames=4):
    m = mesh()
    return dict(mesh=m, targets=dict(von_mises=torch.rand(frames, 2), plastic_strain=torch.rand(frames, 2) / 9))


def test_weights_are_those_of_crashtral():
    assert s.DEFAULTS == (0.036, 0.054)


def test_normalise_and_invert():
    x = torch.rand(20, 2)
    assert torch.allclose(s.invert(s.normalize(x, NORM), NORM), x, atol=1e-6)


@pytest.mark.parametrize("ex", ["01", "02", "09", "E8", "E9", "E11"])
def test_data_without_both_fields_is_refused(ex):
    with pytest.raises(ValueError):
        s.study(ex)


def test_zero_weights_return_the_old_loss():
    base = torch.tensor(1.5)
    assert s.combined(base, None, None, None, None, (0.0, 0.0), 1.0) is base


def test_rigid_elements_give_no_gradient():
    nodes = torch.zeros(6, 3, 2, requires_grad=True)
    s.combined(torch.tensor(0.0), nodes, case(), range(1, 4), NORM, s.DEFAULTS, 0.5).backward()
    assert (nodes.grad[:4].abs().sum((1, 2)) > 0).all()
    assert not nodes.grad[4:].any()  # these nodes belong to the rigid element only


def test_loss_value():
    a = case(2)
    value = s.combined(torch.tensor(1.0), torch.zeros(6, 1, 2), a, [1], NORM, (0.036, 0.054), 0.5)
    truth = torch.stack([a["targets"][k][1, :1] for k in s.FIELDS], -1)
    vm, eps = s.normalize(truth, NORM).square().mean(0)
    assert torch.allclose(value, 1 + 0.25 * (0.036 * vm + 0.054 * eps))


class Tiny(nn.Module):
    """Same call shape as the direct models: the net hangs below model.net.net."""

    def __init__(self, frames):
        super().__init__()
        self.net = nn.Module()
        self.net.net = nn.Sequential(nn.Linear(3, 7), nn.Tanh(), nn.Linear(7, 3 * frames))
        self.frames = frames

    def forward(self, x):
        return self.net.net(x).reshape(len(x), self.frames, 3) + x[:, None]


def trial(frames=5, scale=0.3):
    torch.manual_seed(1)
    model = Tiny(frames)

    def rescale(module, inputs, result):
        assert result.shape[-1] == 3 * frames  # the check in unit37
        return result * scale

    model.net.net.register_forward_hook(rescale)
    opts = [torch.optim.Adam(model.parameters(), lr=1e-3)]
    return SimpleNamespace(name="meshgraphnet", tc=False, ar=False, horizon=frames, model=model, opts=opts)


@pytest.mark.parametrize("mode", ["continue", "joint"])
def test_widening_keeps_displacement_and_random_state(mode):
    t, x = trial(), torch.rand(11, 3)
    old = t.model(x)
    state = torch.get_rng_state()
    t.readout = s.widen(t, mode)
    assert torch.equal(state, torch.get_rng_state())
    new, fields = s.predict(t, t.model, x)
    assert torch.equal(old, new) and fields.shape == (11, 5, 2)
    assert bool(fields.any()) == (mode == "joint")
    known = {id(p) for group in t.opts[0].param_groups for p in group["params"]}
    assert known == {id(p) for p in t.model.parameters()}


def test_output_scale_acts_on_displacement_only():
    x, seen = torch.rand(11, 3), []
    for scale in (0.3, 0.9):
        t = trial(scale=scale)
        t.readout = s.widen(t, "joint")
        seen.append(s.predict(t, t.model, x))
    assert torch.equal(seen[0][1], seen[1][1])
    assert torch.allclose((seen[0][0] - x[:, None]) * 3, seen[1][0] - x[:, None], atol=1e-5)


def test_two_heads_of_equal_width_are_refused():
    t = trial()
    t.model.net.net.append(nn.Linear(15, 15))
    with pytest.raises(ValueError):
        s.widen(t, "joint")


def test_field_scores():
    score = s.Scores()
    score.add(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0]))
    row = score.result()
    assert row["relative_l2_pct"] == pytest.approx(100 * (4 / 17) ** 0.5) and row["max_error"] == -2
