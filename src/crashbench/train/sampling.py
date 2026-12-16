"""Seeded epoch plans. Only consumed batches advance the checkpoint cursor."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
import random


def coarse_frames(frames: int, stride: int) -> list[int]:
    """Keep both endpoints, including a possibly shorter final time step."""
    return [*range(0, frames - 1, stride), frames - 1]


def sample_count(frames: int, *, ar: bool, k: int | None = 8, stride: int = 4,
                 rollout_steps: int = 4) -> int:
    if ar:
        coarse = len(coarse_frames(frames, stride))
        frames = max(1, coarse - rollout_steps)
    return frames if k is None else min(k, frames)


@dataclass
class EpochSampler:
    counts: list[int]
    k: int | None
    rng: random.Random
    same_run: bool = False
    order: list[tuple[int, int]] | None = None
    position: int = 0

    @classmethod
    def create(cls, lengths, cfg, rng, state=None):
        k = cfg.get("frames_per_run_per_epoch", 8)
        counts = [sample_count(n, ar=cfg["model"] == "meshgraphnet_ar", k=None,
                               stride=cfg.get("ar_frame_stride", 4), rollout_steps=cfg["rollout_steps"])
                  for n in lengths]
        sampler = cls(counts, None if k == "all" else k, rng, cfg.get("same_run_batches", False))
        if state:
            if state["counts"] != counts:
                raise ValueError("training frame counts changed since checkpoint")
            sampler.order, sampler.position = state["order"], state["position"]
        return sampler

    @property
    def size(self):
        return sum(min(n, self.k) if self.k is not None else n for n in self.counts)

    def batches(self, size):
        """Keep the final partial batch, including each run's tail in same-run mode."""
        refs = self.plan()
        if not self.same_run:
            return [refs[j:j + size] for j in range(0, len(refs), size)]
        batches = []
        for _, group in groupby(refs, key=lambda ref: ref[0]):
            run = list(group)
            batches.extend(run[j:j + size] for j in range(0, len(run), size))
        return batches

    def steps_per_epoch(self, size):
        if not self.same_run:
            return (self.size + size - 1) // size
        return sum(((min(n, self.k) if self.k is not None else n) + size - 1) // size for n in self.counts)

    def plan(self):
        if self.order is None:
            runs = list(range(len(self.counts)))
            self.rng.shuffle(runs)
            self.order = []
            for i in runs:
                n = self.counts[i]
                frames = self.rng.sample(range(n), min(self.k, n) if self.k is not None else n)
                self.order.extend((i, j) for j in frames)
            if not self.same_run:
                self.rng.shuffle(self.order)
        return self.order[self.position:]

    def consume(self, count):
        self.position += count
        if self.position == len(self.order):
            self.position, self.order = 0, None
            return True
        return False

    def state_dict(self):
        return dict(counts=self.counts, order=self.order, position=self.position)
