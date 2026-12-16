"""Evaluate a saved model on a complete split with physical-unit RMSEs.

Run from the workspace root with python -m crashbench.eval.evaluate RUN_DIR --split test.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from crashbench.models.lora import configure_finetune
from crashbench.train.common import advance, build_model, configure_data, initial_state, select_device, weighted_mse

import torch
from crashbench.data import CrashDataset, FIELDS, FieldStats
from .metrics import Errors


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, data: CrashDataset, stats: FieldStats, cfg: dict, device: torch.device
) -> dict:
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


def evaluate_checkpoint(
    directory: Path, split: str = 'test', device_name: str = 'cpu', index: str | Path | None = None,
    *, data_root: str | Path | None = None,
) -> dict:
    """Restore architecture, adaptation and field statistics for scoring."""
    directory = Path(directory)
    device = select_device(device_name)
    saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    cfg, stats = saved["config"], FieldStats(**saved["stats"])
    model = build_model(cfg, stats)
    configure_finetune(model, cfg)
    model.load_state_dict(saved["model"])
    if index is not None and data_root is None:
        cfg.pop("data_root", None)
    cfg = configure_data(cfg, data_root, index)
    data = CrashDataset(cfg["index"], split, cfg["examples"], data_root=cfg.get("data_root"),
                        include_contact_study=cfg.get("data", {}).get("include_contact_study", False))
    report = evaluate(model.to(device), data, stats.to(device), cfg, device)
    (directory / f"{split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    """Parse command arguments and execute the selected operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=["val", "test", "ood"], default="test")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<index>")
    args = parser.parse_args(argv)
    report = evaluate_checkpoint(args.directory, args.split, args.device, args.index, data_root=args.data_root)
    print(json.dumps({k: report[k] for k in ("split", "runs", "loss", "overall")}, indent=2))


if __name__ == "__main__":
    main()
