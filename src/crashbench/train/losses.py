from __future__ import annotations

import torch
from crashbench.data import Mesh, FIELDS, PARAM_SCALES, FieldStats, Sample


def weighted_mse(prediction: dict, target: dict, weights: dict) -> torch.Tensor:
    """Weight field means independently of mesh size."""
    return sum(weights[k] * (prediction[k].float() - target[k]).square().mean() for k in FIELDS)


def initial_state(sample: Sample, stats: FieldStats) -> dict[str, torch.Tensor]:
    """Known t=0 fields and tool velocity in standard deviations per ms."""
    state = stats.normalize(sample.targets)
    velocity = torch.zeros_like(state["displacement"])
    speed = sample.params[list(PARAM_SCALES).index("velocity")] * PARAM_SCALES["velocity"]
    velocity[sample.mesh.node_part == 2, 2] = -speed / stats.std["displacement"][2]
    return dict(state, velocity=velocity)


def advance(
    model: torch.nn.Module, mesh: Mesh, params: torch.Tensor, time: torch.Tensor, state: dict, dt:
    torch.Tensor
) -> dict[str, torch.Tensor]:
    """Predict the next state and update velocity by backward difference."""
    pred = model(mesh, params, time, previous=state, dt=dt)
    return dict(pred, velocity=(pred["displacement"] - state["displacement"]) / dt)


def rollout_loss(
    model: torch.nn.Module, window: Sample, stats: FieldStats, weights: dict, *, first_frame: bool
) -> torch.Tensor:
    """Differentiate through every forecast. Only the seed state uses observations."""
    y = stats.normalize(window.targets)
    t = window.time
    if first_frame:
        first = Sample(window.mesh, window.params, t[0], {k: v[0] for k, v in window.targets.items()})
        state = initial_state(first, stats)
        start = 1
    else:
        state = {k: v[1] for k, v in y.items()}
        state["velocity"] = (y["displacement"][1] - y["displacement"][0]) / (t[1] - t[0])
        start = 2
    losses = []
    for j in range(start, len(t)):
        state = advance(model, window.mesh, window.params, t[j], state, t[j] - t[j - 1])
        losses.append(weighted_mse(state, {k: v[j] for k, v in y.items()}, weights))
    return torch.stack(losses).mean()
