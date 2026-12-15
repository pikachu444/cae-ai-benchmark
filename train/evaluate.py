"""Evaluate a saved model on a complete split with physical-unit RMSEs.

Run from the workspace root with python -m train.evaluate RUN_DIR --split test.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train.common import advance, build_model, initial_state, select_device, weighted_mse

import torch
from models.data import CrashDataset, FIELDS, FieldStats


METRICS = ("displacement_rmse_mm", "von_mises_rmse_GPa", "plastic_strain_rmse")


class Errors:
    """Pool squared physical errors and counts, including all three displacement axes."""

    def __init__(self):
        self.sums = [0.0] * 3
        self.counts = [0] * 3

    def add(self, squared, masks=None):
        for i, values in enumerate(squared):
            if masks is not None:
                values = values[masks[0 if i == 0 else 1]]
            self.sums[i] += values.sum().item()
            self.counts[i] += values.numel()

    def result(self):
        return {k: math.sqrt(s / n) for k, s, n in zip(METRICS, self.sums, self.counts)}


@torch.no_grad()
def evaluate(model, data, stats, cfg, device):
    """For AR seed once at t0. Score the same noninitial frames for every model."""
    if not len(data):
        raise ValueError(f"no runs in split {data.split}")
    model.eval()
    total, by_part, by_time = Errors(), defaultdict(Errors), []
    loss_sum = 0.0
    ar = cfg["model"] == "meshgraphnet_ar"
    for i, run in enumerate(data.runs):
        times = data.times(i)
        sample = data.sample(i, 0)
        masks = {int(pid): (sample.mesh.node_part == pid, sample.mesh.part_id == pid)
                 for pid in sample.mesh.part_id.unique()}
        seed = sample.to(device)
        mesh, params = seed.mesh, seed.params
        if ar:
            state = initial_state(seed, stats)
        for j in range(1, len(times)):
            sample = data.sample(i, j)
            t = sample.time.to(device)
            targets = {k: v.to(device) for k, v in sample.targets.items()}
            with torch.autocast(device.type, enabled=cfg["amp"] and device.type == "cuda"):
                if ar:
                    state = advance(model, mesh, params, t, state, (times[j] - times[j - 1]).to(device))
                    out = state
                else:
                    out = model(mesh, params, t)
            loss = weighted_mse(out, stats.normalize(targets), cfg["weights"]).item()
            if not math.isfinite(loss):
                raise FloatingPointError(f"nonfinite prediction in {run.run_id} at frame {j}")
            loss_sum += loss
            physical = stats.physical(out)
            squared = [(physical[k].cpu() - sample.targets[k]).double().square() for k in FIELDS]
            total.add(squared)
            frame = Errors()
            frame.add(squared)
            by_time.append(dict(example=run.example, run_id=run.run_id, frame=j,
                                time_ms=float(times[j]), **frame.result()))
            for pid, mask in masks.items():
                by_part[(run.example, pid)].add(squared, mask)
    return dict(split=data.split, runs=len(data), loss=loss_sum / len(by_time),
                overall=total.result(), per_time=by_time,
                per_part=[dict(example=example, part_id=pid, **errors.result())
                          for (example, pid), errors in sorted(by_part.items())])


def evaluate_checkpoint(directory, split="test", device_name="cuda", index=None):
    directory = Path(directory)
    device = select_device(device_name)
    saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    cfg, stats = saved["config"], FieldStats(**saved["stats"])
    model = build_model(cfg, stats)
    model.load_state_dict(saved["model"])
    data = CrashDataset(index or cfg["index"], split, cfg["examples"])
    report = evaluate(model.to(device), data, stats.to(device), cfg, device)
    (directory / f"{split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=["val", "test", "ood"], default="test")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    report = evaluate_checkpoint(args.directory, args.split, args.device, args.index)
    print(json.dumps({k: report[k] for k in ("split", "runs", "loss", "overall")}, indent=2))


if __name__ == "__main__":
    main()
