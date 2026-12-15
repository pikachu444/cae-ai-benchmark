"""Schedule verified FE plan rows and track aggregate progress."""
from __future__ import annotations

import logging
import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import math
import os
from statistics import mean
import time

from . import pipeline
from .registry import EXAMPLES


logger = logging.getLogger(__name__)

def execute(runs: list[pipeline.Run], jobs: int, min_free: float) -> int:
    """Bound concurrent jobs and serialize progress and index updates."""
    baseline, observed = defaultdict(list), defaultdict(list)
    pilots = pipeline.SIMS / "pilot_summary.csv"
    if pilots.is_file():
        with pilots.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                if row["passed"] == "True" and row.get("tags") != "e10_lowmass":
                    baseline[row["example"]].append(float(row["total_s"]))
    failures = pipeline.current_failures(runs)
    remaining = Counter(r.example for r in runs if not pipeline.skip_reason(r, failures))

    def eta() -> None:
        if any(count and not (observed[code] or baseline[code]) for code, count in remaining.items()):
            logger.info("ETA pending first timings for %s remaining runs", sum(remaining.values()))
            return
        seconds = sum(n * mean(observed[k] or baseline[k]) for k, n in remaining.items() if n)
        logger.info(f"ETA {seconds / jobs / 3600:.2f} h for {sum(remaining.values())} runs "
              f"with {jobs} worker(s)")

    eta()
    counts = Counter()
    last = time.monotonic()
    queue = iter(runs)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        active = {}
        while True:
            while len(active) < jobs and (run := next(queue, None)) is not None:
                active[pool.submit(pipeline.process, run, min_free, failures)] = run
            if not active:
                break
            done, _ = wait(active, timeout=60, return_when=FIRST_COMPLETED)
            for future in done:
                run = active.pop(future)
                stats = future.result()
                pipeline.append(pipeline.SIMS / "batch_progress.csv", pipeline.PROGRESS, stats)
                status = stats["status"]
                counts[status] += 1
                if status != "skipped":
                    remaining[run.example] -= 1
                    observed[run.example].append(stats["total_s"])
                if status == "ok":
                    pipeline.append(pipeline.DATA / "index.csv", pipeline.INDEX, pipeline.index_row(run.store))
                logger.info(f"{run.run_id} {status} {stats['total_s']} s "
                      f"{stats['zarr_MB']} MB {stats['qc']}")
            if time.monotonic() - last >= 60:
                eta()
                last = time.monotonic()
    logger.info("Finished %s", dict(counts))
    return int(bool(counts["failed"]))


def main(argv: list[str] | None = None) -> int:
    """Parse command arguments and execute the selected operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--examples", nargs="+", choices=EXAMPLES)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--order", choices=("interleave", "plan"), default="interleave")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--reindex", action="store_true")
    args = parser.parse_args(argv)
    if args.reindex:
        pipeline.reindex()
        return 0
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")
    runs = pipeline.read_plan(args.examples, args.order, args.limit)
    if args.dry_run:
        failures = pipeline.current_failures(runs)
        for run in runs:
            reason = pipeline.skip_reason(run, failures)
            action = "skip" if reason else "run"
            print(f"{action} {run.run_id} {run.example} {run.split} {reason}".rstrip())
        print(f"{len(runs)} rows, no changes")
        return 0
    min_free = float(os.environ.get("CRASH_MIN_FREE_GB", "1.0"))
    if not math.isfinite(min_free) or min_free <= 0:
        parser.error("CRASH_MIN_FREE_GB must be finite and positive")
    failures = pipeline.current_failures(runs)
    if any(not pipeline.skip_reason(run, failures) for run in runs):
        from .solvers.opencourant import OpenCourant

        try:
            OpenCourant().validate_installation()
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
    # Recover any verified rows committed just before a previous interruption.
    pipeline.reindex()
    return execute(runs, args.jobs, min_free)


if __name__ == "__main__":
    raise SystemExit(main())
