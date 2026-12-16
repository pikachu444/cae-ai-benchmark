"""Evaluate a saved model on a complete split in physical units.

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
from .metrics import Errors, qoi_scale, static_errors


def _score_frames(times: torch.Tensor, split: str, cfg: dict) -> range | list[int]:
    """Take the first stored frame to reach each grid point, and the final frame once."""
    if split != "val" or cfg.get("stop") != "convergence":
        return range(1, len(times))
    stride = cfg.get("val_frame_stride_ms", 2.0)
    if not math.isfinite(stride) or stride <= 0:
        raise ValueError("val_frame_stride_ms must be finite and positive")
    grid = ((times - times[0]) / stride).floor()
    crossed = grid[1:] > grid[:-1]
    crossed[-1] = True
    return (crossed.nonzero().flatten() + 1).tolist()


def _evaluate_static(model, data, stats, cfg, device) -> dict:
    """Score the sole equilibrium solution, giving each run equal weight."""
    options = cfg.get("data", {})
    unit = options.get("qoi_unit", "um")
    scale = qoi_scale(options.get("displacement_unit", "mm"), unit)
    loss_sum = 0.0
    rows = []
    for i, run in enumerate(data.runs):
        sample = data.sample(i, 0).to(device)
        if sample.mesh.qoi is None:
            raise ValueError(f"missing static QoI in {run.name}")
        params = stats.normalize_params(sample)
        with torch.autocast(device.type, enabled=cfg["amp"] and device.type == "cuda"):
            out = model(sample.mesh, params, sample.time)
        loss = weighted_mse(out, stats.normalize(sample.targets), cfg["weights"]).item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"nonfinite prediction in {run.name}")
        loss_sum += loss
        errors = static_errors(stats.physical(out)["displacement"], sample.targets["displacement"],
                               sample.mesh.qoi, scale)
        rows.append(dict(example=run.example, run_id=run.run_id, **errors))

    # A zero reference norm leaves the ratio undefined. Such runs still
    # contribute to the normalized training objective and the absolute QoI.
    ratios = [r["relative_l2_displacement"] for r in rows if r["relative_l2_displacement"] is not None]
    overall = dict(relative_l2_displacement=sum(ratios) / len(ratios) if ratios else None,
                   relative_l2_runs=len(ratios),
                   qoi_mae=sum(r["qoi_absolute_error"] for r in rows) / len(rows))
    return dict(split=data.split, runs=len(rows), loss=loss_sum / len(rows),
                qoi_unit=unit, overall=overall, per_run=rows)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module, data: CrashDataset, stats: FieldStats, cfg: dict, device: torch.device
) -> dict:
    """Score static solutions once or trajectories after the initial frame."""
    if not len(data):
        raise ValueError(f"no runs in split {data.split}")
    model.eval()
    if stats.param_names:
        return _evaluate_static(model, data, stats, cfg, device)
    total, by_part, by_time = Errors(), defaultdict(Errors), []
    loss_sum = one_step_sum = 0.0
    ar = cfg["model"] == "meshgraphnet_ar"
    score_one_step = ar and data.split == "val"
    for i, run in enumerate(data.runs):
        times = data.times(i)
        sample = data.sample(i, 0)
        masks = {int(pid): (sample.mesh.node_part == pid, sample.mesh.part_id == pid)
                 for pid in sample.mesh.part_id.unique()}
        seed = sample.to(device)
        mesh, params = seed.mesh, seed.params
        if ar:
            state = observed = initial_state(seed, stats)
            previous_time = seed.time
        for step, j in enumerate(_score_frames(times, data.split, cfg)):
            sample = data.sample(i, j)
            t = sample.time.to(device)
            target = stats.normalize({k: v.to(device) for k, v in sample.targets.items()})
            with torch.autocast(device.type, enabled=cfg["amp"] and device.type == "cuda"):
                if ar:
                    dt = t - previous_time
                    out = advance(model, mesh, params, t, state, dt)
                    if score_one_step:
                        # Both paths use the known initial condition for their first forecast.
                        one_step = out if step == 0 else advance(model, mesh, params, t, observed, dt)
                    state, previous_time = out, t
                else:
                    out = model(mesh, params, t)
            loss = weighted_mse(out, target, cfg["weights"]).item()
            if not math.isfinite(loss):
                raise FloatingPointError(f"nonfinite prediction in {run.run_id} at frame {j}")
            loss_sum += loss
            diagnostics = {}
            if score_one_step:
                one_step_loss = weighted_mse(one_step, target, cfg["weights"]).item()
                if not math.isfinite(one_step_loss):
                    raise FloatingPointError(f"nonfinite one-step prediction in {run.run_id} at frame {j}")
                one_step_sum += one_step_loss
                diagnostics.update(rollout_loss=loss, one_step_loss=one_step_loss)
                # Only this diagnostic gets observed states. Velocity uses the same
                # backward difference as a noninitial training window.
                velocity = (target["displacement"] - observed["displacement"]) / dt
                observed = dict(target, velocity=velocity)
            physical = stats.physical(out)
            squared = [(physical[k].cpu() - sample.targets[k]).double().square() for k in FIELDS]
            total.add(squared)
            frame = Errors()
            frame.add(squared)
            by_time.append(dict(example=run.example, run_id=run.run_id, frame=j,
                                time_ms=float(times[j]), **frame.result(), **diagnostics))
            for pid, mask in masks.items():
                by_part[(run.example, pid)].add(squared, mask)
    report = dict(split=data.split, runs=len(data), loss=loss_sum / len(by_time),
                  overall=total.result(), per_time=by_time,
                  per_part=[dict(example=example, part_id=pid, **errors.result())
                            for (example, pid), errors in sorted(by_part.items())])
    if score_one_step:
        report.update(rollout_loss=report["loss"], one_step_loss=one_step_sum / len(by_time))
    return report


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
    keys = ("split", "runs", "loss", "rollout_loss", "one_step_loss", "qoi_unit", "overall")
    print(json.dumps({k: report[k] for k in keys if k in report}, indent=2))


if __name__ == "__main__":
    main()
