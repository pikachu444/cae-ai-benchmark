"""Rebuild batch_plan.csv with the counts from budget_estimate.md. No FE jobs.

The main set is a single Latin hypercube per example, split after sampling.
E07 alternates full/40% barriers within each split. OOD cases extrapolate one
load or gauge by 10% of its interval width. The other inputs remain in range.
All lengths are mm, velocities mm/ms, masses kg and contact coefficients unitless.
"""
from __future__ import annotations

import csv
from collections.abc import Iterator
import json
from pathlib import Path
from random import Random

from .registry import EXAMPLES


PLAN = Path("sims/batch_plan.csv")
SEED = 20261215
MAIN = {"E01": 120, "E02": 75, "E03": 150, "E04": 150, "E05": 130,
        "E06": 120, "E07": 120, "E08": 140, "E09": 150, "E10": 70}
GAPS = {
    "E06": ("assembly_gap", (0.05, 0.1, 0.15)),
    "E07": ("assembly_gap", (0.05, 0.1, 0.15)),
    "E08": ("panel_gap", (19.0, 21.0, 23.0)),
    "E09": ("module_gap", (0.15, 0.3, 0.45)),
    "E10": ("assembly_gap", (0.05, 0.1, 0.15)),
}


def latin_hypercube(code: str, ranges: dict, count: int, rng: Random) -> list[dict]:
    """Stratify continuous inputs and alternate categorical overlap."""
    samples = [{"material": "DP590"} for _ in range(count)]
    if code in ("E06", "E07", "E10"):
        for p in samples:
            p["assembly_gap"] = 0.1
    for key, (low, high) in ranges.items():
        if code == "E07" and key == "offset":
            for i, p in enumerate(samples):
                p[key] = 0.4 if i % 2 else 0.0
            continue
        bins = list(range(count))
        rng.shuffle(bins)
        for p, interval in zip(samples, bins):
            value = low + (high - low) * (interval + rng.random()) / count
            p[key] = float(f"{value:.8g}")  # precision of the keyword fields
    return samples


def contact_study(code: str, ranges: dict) -> Iterator[dict]:
    # A common 40%-of-range load keeps the center of the sweep distinct from
    # the mid pilot. Hold all but friction and the physical clearance fixed.
    """Yield friction and clearance sweeps at a fixed load."""
    base = {key: (low + high) / 2 for key, (low, high) in ranges.items()}
    low, high = ranges["velocity"]
    base.update(material="DP590", velocity=low + 0.4 * (high - low))
    if code == "E07":
        base["offset"] = 0.0
    key, gaps = GAPS[code]
    for friction in (0.1, 0.2, 0.3):
        for gap in gaps:
            yield {**base, "friction": friction, key: gap}
    # One extra placement paired with the center case of each sweep.
    alternate = {"E06": {"weld_pitch": 60.0}, "E07": {"offset": 0.4},
                 "E08": {"pole_x": 45.0}, "E09": {"impact_x": 15.0},
                 "E10": {"assembly_gap": 0.125}}
    yield {**base, key: gaps[1], **alternate[code]}


def cases(code: str, ranges: dict) -> Iterator[tuple[str, str, dict]]:
    """Yield the deterministic main, contact and extrapolation splits."""
    rng = Random(f"{SEED}:{code}")
    count = MAIN[code]
    train, val = round(0.8 * count), round(0.1 * count)
    for i, p in enumerate(latin_hypercube(code, ranges, count, rng)):
        split = "train" if i < train else "val" if i < train + val else "test"
        yield split, "", p
    if code in GAPS:
        for p in contact_study(code, ranges):
            yield "contact_study", "contact_study", p
    axes = EXAMPLES[code].param_space.ood
    for i, p in enumerate(latin_hypercube(code, ranges, 8, rng)):
        key = axes[(i // 2) % len(axes)]
        low, high = ranges[key]
        margin = 0.1 * (high - low)
        # Alternate the order to avoid confounding OOD direction with E07 offset.
        p[key] = low - margin if i % 4 in (0, 3) else high + margin
        p["ood"] = True
        yield "ood", "ood", p


def rows() -> Iterator[dict]:
    """Serialize sampled cases in dataset order."""
    for code, module in EXAMPLES.items():
        example = module.name
        for i, (split, tags, p) in enumerate(cases(code, module.param_space.ranges), 1):
            yield {"run_id": f"{code}_{i:04d}", "example": example,
                   "split": split, "tags": tags,
                   "params": json.dumps(p, sort_keys=True, separators=(",", ":"))}


def write_plan(path: Path = PLAN) -> None:
    """Write reproducible CSV rows without launching jobs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, ("run_id", "example", "split", "tags", "params"),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows())


if __name__ == "__main__":
    write_plan()
