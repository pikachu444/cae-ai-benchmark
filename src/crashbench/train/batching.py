"""Load independent frame queries and differentiable rollout windows."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset

from crashbench.data import CrashDataset, Mesh, Sample
from .losses import initial_state, weighted_mse
from .sampling import coarse_frames


class Queries(Dataset):
    """The main process plans (run, frame) pairs. Workers only decode them."""

    def __init__(self, data: CrashDataset, cfg: dict):
        self.data = data
        self.ar = cfg["model"] == "meshgraphnet_ar"
        self.stride = cfg.get("ar_frame_stride", 4)
        self.steps = cfg["rollout_steps"]

    def __getitem__(self, ref):
        i, start = ref
        if not self.ar:
            return i, self.data.sample(i, start), 0
        frames = coarse_frames(len(self.data.times(i)), self.stride)
        indices = frames[max(0, start - 1):start + self.steps + 1]
        # Orthogonal indexing reads just the selected chunks, including the last
        # partial stride, and works for both Zarr arrays and decoded tensors.
        query = self.data.sample(i, indices)
        return i, query, 1 if start == 0 else 2


@dataclass
class Batch:
    items: list[tuple[int, Sample, int]]

    def __len__(self):
        return len(self.items)

    def _map(self, move):
        meshes = {}
        items = []
        for i, s, start in self.items:
            if i not in meshes:
                meshes[i] = Mesh(**{k: move(t) if isinstance(t, torch.Tensor) else t
                                    for k, t in vars(s.mesh).items()})
            sample = Sample(meshes[i], move(s.params), move(s.time),
                            {k: move(t) for k, t in s.targets.items()})
            items.append((i, sample, start))
        return Batch(items)

    def pin_memory(self):
        return self._map(lambda t: t.pin_memory())

    def to(self, device):
        return self._map(lambda t: t.to(device, non_blocking=True)) if device.type == "cuda" else self


def loader(queries, batches, cfg, device):
    cuda = device.type == "cuda"
    workers = cfg.get("num_workers", 2 if cuda else 0)
    # A dedicated generator keeps iterator construction and worker seeding out
    # of the model RNG, even when resuming in the middle of an epoch.
    return DataLoader(queries, batch_sampler=batches, collate_fn=Batch,
                      num_workers=workers, pin_memory=cuda, persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(cfg["seed"]))


def _predict(model, samples, times, stats, states=None, dt=None):
    if len(samples) == 1:
        sample = samples[0]
        kwargs = {} if states is None else dict(previous=states[0], dt=dt[0])
        return [model(sample.mesh, stats.normalize_params(sample), times[0], **kwargs)]
    kwargs = {} if states is None else dict(previous=states, dt=torch.stack(dt))
    return model([s.mesh for s in samples], torch.stack([stats.normalize_params(s) for s in samples]),
                 torch.stack(times), **kwargs)


def training_loss(model, batch: Batch, stats, cfg):
    """Average field means per sample, so large meshes and long windows get equal weight."""
    samples = [s for _, s, _ in batch.items]
    targets = [stats.normalize(s.targets) for s in samples]
    weights = cfg["weights"]
    if cfg["model"] != "meshgraphnet_ar":
        predictions = _predict(model, samples, [s.time for s in samples], stats)
        return torch.stack([weighted_mse(p, y, weights)
                            for p, y in zip(predictions, targets, strict=True)]).mean()

    starts = [start for _, _, start in batch.items]
    states = []
    for s, y, start in zip(samples, targets, starts, strict=True):
        if start == 1:
            seed = Sample(s.mesh, s.params, s.time[0], {k: v[0] for k, v in s.targets.items()})
            states.append(initial_state(seed, stats))
        else:
            velocity = (y["displacement"][1] - y["displacement"][0]) / (s.time[1] - s.time[0])
            states.append(dict({k: v[1] for k, v in y.items()}, velocity=velocity))
    noise = cfg.get("ar_noise_std", 0)
    if noise:
        states = [{k: v + noise * torch.randn_like(v) if k != "velocity" else v
                   for k, v in state.items()} for state in states]
    pushforward = cfg.get("ar_pushforward", False)
    losses = [[] for _ in samples]
    for step in range(cfg["rollout_steps"]):
        active = [i for i, s in enumerate(samples) if starts[i] + step < len(s.time)]
        if not active:
            break
        indices = [starts[i] + step for i in active]
        times = [samples[i].time[j] for i, j in zip(active, indices)]
        dt = [t - samples[i].time[j - 1] for i, j, t in zip(active, indices, times)]
        # Short trajectories can end before their batch mates. Each window's
        # own final step must retain gradients, including a one-step window.
        final = [j == len(samples[i].time) - 1 for i, j in zip(active, indices, strict=True)]
        with torch.set_grad_enabled(torch.is_grad_enabled() and (not pushforward or any(final))):
            preds = _predict(model, [samples[i] for i in active], times, stats, [states[i] for i in active], dt)
        for i, j, delta, pred, last in zip(active, indices, dt, preds, final, strict=True):
            velocity = (pred["displacement"] - states[i]["displacement"]) / delta
            states[i] = dict(pred, velocity=velocity)
            if pushforward and not last:
                states[i] = {k: v.detach() for k, v in states[i].items()}
                continue
            losses[i].append(weighted_mse(pred, {k: v[j] for k, v in targets[i].items()}, weights))
    return torch.stack([torch.stack(window).mean() for window in losses]).mean()
