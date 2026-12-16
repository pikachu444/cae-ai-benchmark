"""Run a restartable, sequential grid of specialist experiments."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

from .common import configure_data, load_config, output_root
from .trainer import train


def _examples(values: list[str]) -> list[str]:
    result = []
    for value in values:
        match = re.fullmatch(r"E(\d{2})\.\.E(\d{2})", value)
        if match:
            first, last = map(int, match.groups())
            if first > last:
                raise ValueError(f"descending example range: {value}")
            result.extend(f"E{i:02}" for i in range(first, last + 1))
        else:
            result.append(value)
    return list(dict.fromkeys(result))


def _write_status(root: Path, rows: list[dict]) -> None:
    path = root / "sweep_status.csv"
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "name", "example", "model", "budget_min", "device", "status", "action",
            "steps", "seconds", "val_loss", "test_loss", "error",
        ])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _metrics(report: dict) -> dict:
    return {key: report.get(key) for key in ("steps", "seconds", "val_loss", "test_loss")}


def specialist(configs: list[dict], root: Path, device: str) -> None:
    """Use the run artifacts as the source of truth, even after a stale CSV."""
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for cfg in configs:
        directory = root / cfg["name"]
        row = dict(name=cfg["name"], example=cfg["examples"][0], model=cfg["model"],
                   budget_min=cfg["minutes"], device=device, status="pending", action="started")
        if (directory / "model.pt").is_file():
            row.update(status="finished", action="skipped")
            metrics = directory / "metrics.jsonl"
            if metrics.is_file():
                with metrics.open(encoding="utf-8") as stream:
                    last = None
                    for line in stream:
                        if line.strip():
                            last = line
                if last:
                    row.update(_metrics(json.loads(last)))
        elif (directory / "last.pt").is_file():
            row["action"] = "resumed"
        rows.append(row)
    _write_status(root, rows)

    for cfg, row in zip(configs, rows, strict=True):
        if row["status"] == "finished":
            continue
        row["status"] = "running"
        _write_status(root, rows)
        try:
            report = train(cfg, device, root, resume="auto")
        except (Exception, KeyboardInterrupt) as exc:
            row.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=f"{type(exc).__name__}: {exc}")
            _write_status(root, rows)
            raise
        row.update(status="finished", **_metrics(report))
        _write_status(root, rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="crashbench sweep", description=__doc__)
    parser.add_argument("regime", choices=["specialist"])
    parser.add_argument("--config", type=Path, default=Path("configs/train/kaggle_specialist.yaml"))
    parser.add_argument("--examples", nargs="+", default=["E01..E10"])
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--budget-min", type=float)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<index>")
    args = parser.parse_args(argv)
    if args.budget_min is not None and (not math.isfinite(args.budget_min) or args.budget_min <= 0):
        parser.error("--budget-min must be positive")
    configs = []
    for example in _examples(args.examples):
        for model in dict.fromkeys(args.models):
            cfg = load_config(args.config, model=model, example=example)
            if args.budget_min is not None and args.budget_min != cfg["minutes"]:
                cfg["minutes"] = args.budget_min
            cfg.pop("max_steps", None)
            configs.append(configure_data(cfg, args.data_root, args.index))
    specialist(configs, output_root(configs[0], args.output_dir), args.device)
