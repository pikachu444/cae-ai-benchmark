"""Run a restartable grid, finishing each example before starting the next."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import logging
import math
import multiprocessing
from pathlib import Path
import re
import subprocess

from crashbench.config import load_profile
from crashbench.logging import configure_logging
from .bench import benchmark
from .checkpoint import config_hash
from .common import configure_data, gpu_id, load_config, output_root, skip_reason
from .estimate import expand_examples
from .trainer import train


_METRICS = (
    "stopped_by", "converged", "epochs", "best_epoch", "steps", "samples", "seconds", "time_to_best_s",
    "wall_time_s", "gpu_hours", "gpu_name", "gpu_shared", "peak_vram_MiB", "batch_size",
    "samples_per_second", "standalone_samples_per_second", "val_loss", "best_val_loss",
    "val_one_step_loss", "val_rollout_loss", "final_train_loss", "test_loss",
    "test_relative_l2_displacement", "test_qoi_mae", "qoi_unit",
)


def _write_status(root: Path, rows: list[dict]) -> None:
    path = root / "sweep_status.csv"
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "name", "example", "model", "stop", "max_epochs", "max_hours", "patience", "min_delta_rel",
            "budget_min", "device", "status", "action", "reason", *_METRICS, "error",
        ])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _limits(cfg: dict) -> dict:
    stop = "max_steps" if cfg.get("max_steps") is not None else cfg.get("stop", "time_budget")
    return dict(stop=stop, max_epochs=cfg.get("max_epochs"), max_hours=cfg.get("max_hours"),
                patience=cfg.get("patience"),
                min_delta_rel=cfg.get("min_delta_rel"),
                budget_min=cfg.get("minutes") if stop == "time_budget" else None)


def _finished(row: dict, report: dict) -> None:
    if "config" in report:
        # Skipped runs can predate the current sweep settings.
        row.update(_limits(report["config"]), device=report.get("device", row["device"]))
    row.update(status="finished", **{key: report[key] for key in _METRICS if key in report})
    if "stopped_by" in report and "converged" not in report:
        row["converged"] = report["stopped_by"] == "early_stopping"


def _failed(row: dict, exc: BaseException) -> None:
    row.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
               error=f"{type(exc).__name__}: {exc}")


def _previous(directory: Path) -> dict:
    manifest = directory / "run.json"
    if manifest.is_file():
        report = json.loads(manifest.read_text(encoding="utf-8"))
        if "stopped_by" in report:
            return report
    # Old run manifests contain the config and populations only.
    metrics = directory / "metrics.jsonl"
    last = None
    if metrics.is_file():
        with metrics.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    last = line
    return json.loads(last) if last else {}


def _pool(workers: int) -> ProcessPoolExecutor:
    # Each model owns its RNG, CUDA context and allocator. Only the parent writes CSV.
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=configure_logging)


def _gpu_name(device: str) -> str:
    index = int(device.split(":")[1]) if ":" in device else 0
    return subprocess.check_output(
        ["nvidia-smi", f"--id={gpu_id(index)}", "--query-gpu=name", "--format=csv,noheader"],
        text=True, timeout=10,
    ).splitlines()[0].strip()


def _target(cfg: dict, workers: int) -> float:
    return cfg.get("vram_target_gb", 12) / workers


def _calibrate(group, rows, root, device, workers):
    """Benchmark one at a time and release the calibration context before sharing."""
    cache = root / "calibration"
    cache.mkdir(exist_ok=True)
    gpu = _gpu_name(device)
    with _pool(1) as pool:
        for cfg, row in group:
            target = _target(cfg, workers)
            # Don't reuse a throughput measured with different batching or precision.
            settings = {k: cfg.get(k) for k in (
                "model", "model_args", "examples", "batch_size", "amp", "checkpointing", "compile",
                "cache", "num_workers", "same_run_batches", "frames_per_run_per_epoch",
                "ar_frame_stride", "rollout_steps", "ar_pushforward", "ar_noise_std", "data",
            )}
            settings.update(gpu_name=gpu, vram_target_gb=target)
            path = cache / f"{row['model']}_{row['example']}_{config_hash(settings)}.json"
            if path.is_file():
                result = json.loads(path.read_text(encoding="utf-8"))
            else:
                row.update(status="calibrating", gpu_name=gpu)
                _write_status(root, rows)
                try:
                    result = pool.submit(benchmark, cfg, device, steps=50, vram_target_gb=target).result()
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
                    temp.replace(path)
                except (Exception, KeyboardInterrupt) as exc:
                    _failed(row, exc)
                    _write_status(root, rows)
                    raise
            row.update(status="pending", gpu_name=gpu, batch_size=result["batch_size"],
                       standalone_samples_per_second=result["samples_per_second"])


def _cuda_group(group, rows, root, device, jobs_per_gpu):
    workers = min(jobs_per_gpu, len(group))
    if workers > 1:
        _calibrate(group, rows, root, device, workers)
    waiting, active = deque(group), {}
    failure = None
    with _pool(workers) as pool:
        while waiting or active:
            while waiting and len(active) < workers:
                cfg, row = waiting.popleft()
                row.update(status="running", gpu_shared=workers > 1)
                _write_status(root, rows)
                future = pool.submit(
                    train, cfg, device, root, resume="auto", gpu_shared=workers > 1,
                    standalone_samples_per_second=row.get("standalone_samples_per_second"),
                    calibrated_batch_size=row.get("batch_size"),
                    vram_target_gb=_target(cfg, workers),
                )
                active[future] = row
            future = next(as_completed(active))
            row = active.pop(future)
            try:
                _finished(row, future.result())
            except (Exception, KeyboardInterrupt) as exc:
                # Let in-flight runs finish, but leave unstarted jobs pending for restart.
                waiting.clear()
                failure = failure or exc
                _failed(row, exc)
            _write_status(root, rows)
    if failure:
        raise failure


def _external_assignments(root: Path) -> dict[str, str]:
    """An explicit per-output queue manifest can reserve jobs for a different worker."""
    path = root / "external_assignments.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    owner = data["owner"]
    jobs = data["jobs"]
    if (not isinstance(owner, str) or not owner or not isinstance(jobs, list)
            or not all(isinstance(job, str) and job for job in jobs) or len(set(jobs)) != len(jobs)):
        raise ValueError("invalid external training allocation")
    return dict.fromkeys(jobs, owner)


def specialist(configs: list[dict], root: Path, device: str, jobs_per_gpu: int = 2) -> None:
    """Use the run artifacts as the source of truth, even after a stale CSV."""
    if jobs_per_gpu < 1:
        raise ValueError("jobs_per_gpu must be positive")
    if device != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?", device):
        raise ValueError("use cpu, cuda or cuda:<index>")
    root.mkdir(parents=True, exist_ok=True)
    external = _external_assignments(root)
    rows, groups = [], {}
    for cfg in configs:
        directory = root / cfg["name"]
        row = dict(name=cfg["name"], example=cfg["examples"][0], model=cfg["model"],
                   device=device, status="pending", action="started", **_limits(cfg))
        if cfg["name"] in external:
            row.update(status="delegated", action="skipped", reason=external[cfg["name"]])
            logging.getLogger(__name__).info("Delegated %s to %s", cfg["name"], row["reason"])
        elif reason := skip_reason(cfg):
            row.update(status="skipped", action="skipped", reason=reason)
            logging.getLogger(__name__).warning("Skipping %s. %s", cfg["name"], reason)
        elif (directory / "model.pt").is_file():
            row["action"] = "skipped"
            _finished(row, _previous(directory))
        else:
            if (directory / "last.pt").is_file():
                row["action"] = "resumed"
            groups.setdefault(row["example"], []).append((cfg, row))
        rows.append(row)
    _write_status(root, rows)

    for group in groups.values():
        if device != "cpu":
            _cuda_group(group, rows, root, device, jobs_per_gpu)
            continue
        for cfg, row in group:
            row.update(status="running", gpu_shared=False)
            _write_status(root, rows)
            try:
                _finished(row, train(cfg, device, root, resume="auto"))
            except (Exception, KeyboardInterrupt) as exc:
                _failed(row, exc)
                raise
            finally:
                _write_status(root, rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="crashbench sweep", description=__doc__)
    parser.add_argument("regime", choices=["specialist"])
    parser.add_argument("--config", type=Path, default=Path("configs/train/kaggle_specialist.yaml"))
    parser.add_argument("--examples", nargs="+")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--max-hours", type=float, help="override all per-model convergence time limits")
    parser.add_argument("--patience", type=int)
    parser.add_argument("--min-delta", dest="min_delta_rel", type=float, help="relative improvement threshold")
    parser.add_argument("--jobs-per-gpu", type=int, default=2, help="concurrent runs on the selected GPU")
    parser.add_argument("--budget-min", type=float, help=argparse.SUPPRESS)  # Legacy command lines.
    parser.add_argument("--index", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<index>")
    args = parser.parse_args(argv)
    for name in ("max_epochs", "patience", "jobs_per_gpu"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.min_delta_rel is not None and not 0 <= args.min_delta_rel < 1:
        parser.error("--min-delta must be in [0, 1)")
    if args.max_hours is not None and (not math.isfinite(args.max_hours) or args.max_hours <= 0):
        parser.error("--max-hours must be positive")
    overrides = {key: getattr(args, key) for key in ("max_epochs", "max_hours", "patience", "min_delta_rel")
                 if getattr(args, key) is not None}
    if args.budget_min is not None:
        if overrides or not math.isfinite(args.budget_min) or args.budget_min <= 0:
            parser.error("--budget-min requires a positive value and cannot be combined with convergence options")
        overrides.update(stop="time_budget", minutes=args.budget_min)
    configs = []
    for example in expand_examples(args.examples or load_profile(args.config)["examples"]):
        for model in dict.fromkeys(args.models):
            cfg = load_config(args.config, model=model, example=example)
            cfg.update(overrides)
            if args.budget_min is not None:
                cfg.pop("max_steps", None)
            configs.append(configure_data(cfg, args.data_root, args.index))
    specialist(configs, output_root(configs[0], args.output_dir), args.device, args.jobs_per_gpu)
