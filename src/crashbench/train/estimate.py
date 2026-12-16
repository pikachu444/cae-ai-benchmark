"""Estimate standalone specialist GPU-hours from a training index and E01 throughput."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys

from .sampling import sample_count


# E01 on an RTX 3060 laptop, auto batch with a 4.5 GiB target.
# Keep the batch-one T4 measurements for models without an auto-batch measurement.
E01_RATES = {
    "crashtral_s": 235, "crashtral_m": 6.8, "meshgraphnet": 10.6, "meshgraphnet_ar": 2.3,
    "transolver": 31, "geotransolver": 6.2, "figconvunet": 5.8,
}
# meshgraphnet_ar was timed with 4-step training windows. A window's cost grows
# about linearly with its steps, so default rates are rescaled to --rollout-steps.
AR_RATE_ROLLOUT_STEPS = 4
TYPICAL_FRAMES = {
    "E01": 35, "E02": 132, "E03": 22, "E04": 13, "E05": 42,
    "E06": 34, "E07": 30, "E08": 17, "E09": 13, "E10": 74,
}


def expand_examples(values: list[str]) -> list[str]:
    """Expand inclusive ranges and preserve the requested priority order."""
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


def _frames(row: dict, store: Path, example: str) -> tuple[int, bool]:
    """Prefer exact counts without loading Zarr or reading field data."""
    if row.get("frames"):
        return int(row["frames"]), False
    for metadata in ("time/.zarray", "time/zarr.json"):
        path = store / metadata
        if path.is_file():
            return int(json.loads(path.read_text(encoding="utf-8"))["shape"][0]), False
    if example not in TYPICAL_FRAMES:
        raise ValueError(f"missing frame count for {store}")
    return TYPICAL_FRAMES[example], True


def _read_index(index: Path, root: Path, examples: list[str]):
    runs = defaultdict(list)
    assumed = defaultdict(int)
    reference = []
    seen = set()
    with index.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train" or row.get("plan_split") in ("contact_study", "ood"):
                continue
            code = row["example"].split("_")[0]
            nodes = int(row["nodes"])
            if nodes < 1:
                raise ValueError("node counts must be positive")
            if code == "E01":
                reference.append(nodes)
            if examples and code not in examples:
                continue
            relative = row.get("path") or row.get("zarr_path") or f"{row['example']}/{row['run_id']}.zarr"
            store = root / relative
            if store in seen:
                raise ValueError(f"duplicate run in index: {store}")
            seen.add(store)
            frames, fallback = _frames(row, store, code)
            if frames < 2:
                raise ValueError(f"need at least two frames for {store}")
            runs[code].append((nodes, frames))
            assumed[code] += fallback
    missing = set(examples) - runs.keys()
    if missing or not runs:
        raise ValueError(f"no training runs for {sorted(missing) if missing else index}")
    return runs, assumed, sum(reference) / len(reference) if reference else 3289


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="crashbench estimate", description=__doc__)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--examples", nargs="+", default=[], help="e.g. E01 E05 or E01..E10")
    parser.add_argument("--models", nargs="+", choices=E01_RATES, default=list(E01_RATES))
    parser.add_argument("--max-epochs", type=_positive, default=300)
    parser.add_argument("--frames-per-run-per-epoch", type=lambda v: None if v == "all" else _positive(v),
                        default=8, metavar="K|all")
    parser.add_argument("--ar-frame-stride", type=_positive, default=4)
    parser.add_argument("--rollout-steps", type=_positive, default=2)
    parser.add_argument("--samples-per-second", nargs="+", action="extend", default=[], metavar="MODEL=RATE",
                        help="override E01 samples/s (default RTX 3060 auto batch, T4 batch-one fallback)")
    parser.add_argument("--gpu-factor", type=float, default=1.0, help="multiplier for all E01 rates")
    parser.add_argument("--overhead-min", type=float, default=1.0, help="fixed minutes per job")
    args = parser.parse_args(argv)
    if not math.isfinite(args.gpu_factor) or args.gpu_factor <= 0:
        parser.error("--gpu-factor must be positive")
    if not math.isfinite(args.overhead_min) or args.overhead_min < 0:
        parser.error("--overhead-min must be nonnegative")
    rates = E01_RATES.copy()
    rates["meshgraphnet_ar"] *= AR_RATE_ROLLOUT_STEPS / args.rollout_steps
    for item in args.samples_per_second:
        model, _, value = item.partition("=")
        try:
            rate = float(value)
        except ValueError:
            parser.error(f"expected MODEL=RATE, got {item!r}")
        if model not in rates or not math.isfinite(rate) or rate <= 0:
            parser.error(f"expected a known model and a positive rate, got {item!r}")
        rates[model] = rate

    index = args.index or (args.data_root or Path("data")) / "index.csv"
    try:
        examples = expand_examples(args.examples)
        runs, assumed, reference = _read_index(index, args.data_root or index.parent, examples)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["example", "model", "train_runs", "assumed_frame_counts", "samples_per_epoch",
                     "max_epochs", "samples_per_second", "overhead_min", "gpu_hours"])
    for example in examples or sorted(runs):
        for model in dict.fromkeys(args.models):
            samples = 0
            seconds = 0.0
            for nodes, frames in runs[example]:
                count = sample_count(frames, ar=model == "meshgraphnet_ar", k=args.frames_per_run_per_epoch,
                                     stride=args.ar_frame_stride, rollout_steps=args.rollout_steps)
                samples += count
                seconds += count * nodes / reference / (rates[model] * args.gpu_factor)
            hours = (seconds * args.max_epochs + 60 * args.overhead_min) / 3600
            writer.writerow([example, model, len(runs[example]), assumed[example], samples, args.max_epochs,
                             f"{samples / seconds:.6g}", args.overhead_min, f"{hours:.8f}"])
