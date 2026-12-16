"""Run the FE plan from the project root with .venv/Scripts/python.exe -B sims/batch.py.

The default order alternates examples. --order plan follows CSV order. --limit
counts selected rows including skips. --reindex only rebuilds data/index.csv.
Verified stores take priority. Retry failures only after a QC rule change.
Interrupted runs without a terminal record start fresh.
"""

import argparse
from functools import lru_cache
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import mean
import time

import psutil

if __package__:
    from . import pilot, qc
    from .generators import EXAMPLES
else:
    import pilot
    import qc
    from generators import EXAMPLES


SIMS = Path(__file__).resolve().parent
DATA = SIMS.parent / "data"
GATES = ("termination", "hg_ratio", "part_he_ratio", "energy_error", "dt_drop", "negative_volume",
         *qc.WINDOW_FIELDS, *qc.WALL_FIELDS)
INDEX = ("run_id", "example", "split", "plan_split", "tags", "params", "nodes", "elements", "wall_time_s", *GATES)
PROGRESS = ("timestamp", "run_id", "example", "split", "status", "solver_s", "total_s",
            "qc", "zarr_MB", "disk_free_GB")


@dataclass(frozen=True)
class Run:
    run_id: str
    example: str
    split: str
    tags: str
    params: dict

    @property
    def folder(self):
        return SIMS / self.example / "runs" / self.run_id

    @property
    def store(self):
        return DATA / self.example / (self.run_id + ".zarr")

    @property
    def marker(self):
        return self.store / ".verified"


SPLIT_SEED = 20261215
FIXED_SPLITS = ("ood", "contact_study")
TWO_JOB_RAM_GB = float(os.environ.get("CRASH_TWO_JOB_RAM_GB", "1.2"))
SOLO_THREADS = int(os.environ.get("CRASH_SOLO_THREADS", "8"))


def assign_splits(rows, seed=SPLIT_SEED, fractions=(0.8, 0.1, 0.1)):
    """Return run_id -> split, stable for a fixed plan.

    OOD and contact-study rows keep their plan split. All other rows of an
    example are ranked by sha256(f"{seed}:{run_id}"); the first round(10 %)
    become test, the next round(10 %) val and the rest train. The ranking only
    depends on the fixed plan, so splits never move while runs are appended.
    Must stay identical to crashbench.data.splits.assign_splits.
    """
    out, groups = {}, defaultdict(list)
    for row in rows:
        if row["split"] in FIXED_SPLITS:
            out[row["run_id"]] = row["split"]
        else:
            groups[row["example"]].append(row["run_id"])
    for ids in groups.values():
        ids.sort(key=lambda r: hashlib.sha256(f"{seed}:{r}".encode()).hexdigest())
        n_test, n_val = round(len(ids) * fractions[2]), round(len(ids) * fractions[1])
        for i, run_id in enumerate(ids):
            out[run_id] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def plan_splits():
    return _plan_splits(SIMS / "batch_plan.csv")


@lru_cache(maxsize=4)
def _plan_splits(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return assign_splits(list(csv.DictReader(stream)))


def read_plan(examples=None, order="interleave", limit=None):
    runs, seen = [], set()
    with (SIMS / "batch_plan.csv").open(encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            raw["params"] = json.loads(raw["params"])
            run = Run(**raw)
            code = run.example[:3]
            if (code not in EXAMPLES or EXAMPLES[code].__name__.split(".")[-1] != run.example
                    or not re.fullmatch(code + r"_[0-9]{4}", run.run_id)
                    or run.run_id in seen or not isinstance(run.params, dict)
                    or run.split not in {"train", "val", "test", "contact_study", "ood"}):
                raise ValueError(f"Invalid or duplicate plan row at line {stream.line_num}")
            seen.add(run.run_id)
            if not examples or code in examples:
                runs.append(run)
    if order == "interleave":
        groups = defaultdict(list)
        for run in runs:
            groups[run.example].append(run)
        # Put the longest new case in the first worker pair, even in a short preview.
        keys = sorted(groups, key=lambda name: (not name.startswith("E10"), name))
        rounds = zip_longest(*(groups[key] for key in keys))
        runs = [run for group in rounds for run in group if run is not None]
    elif order == "example" and examples:
        # Finish whole examples one after another, in the order given by --examples.
        rank = {code: i for i, code in enumerate(examples)}
        runs.sort(key=lambda run: rank[run.example[:3]])
    return runs[:limit]


def current_failures(runs):
    """Snapshot the latest failure per row before workers can append to these logs."""
    latest = {}
    for example in {run.example for run in runs}:
        path = SIMS / example / "failed.csv"
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    latest[example, row["run_id"]] = row
    blocked = {}
    for key, row in latest.items():
        version = row.get("rule_version")
        if version == "stop-v1":
            # Carry forward unaffected rejections without rewriting their evidence.
            code, reason = key[0][:3], row.get("reason", "")
            if (code == "E09" or (code == "E02" and "E02 wall travel" in reason)
                    or reason.startswith("time history: ',' expected after")):
                continue
        elif version != qc.RULE_VERSION:
            continue
        blocked[key] = version
    return blocked


def skip_reason(run, failures):
    if run.marker.is_file():
        return "verified"
    if (run.example, run.run_id) in failures:
        return f"failed under QC rule {failures[run.example, run.run_id]}"
    return ""


def free_disk():
    return shutil.disk_usage(SIMS.anchor).free / 1024**3


def pause(run, reason):
    line = f"{datetime.now().astimezone().isoformat()} {run.run_id} paused 60 s, {reason}"
    print(line, flush=True)
    with (SIMS / "batch.log").open("a", encoding="utf-8") as log:
        log.write(line + "\n")
    time.sleep(60)


def launch(run, deck, min_free):
    while True:
        disk = free_disk()
        ram = psutil.virtual_memory().available / 1024**3
        if disk < 15:
            pause(run, f"{disk:.2f} GiB disk free, need 15 GiB")
        elif ram <= min_free:
            pause(run, f"{ram:.2f} GiB RAM available, need > {min_free:g} GiB")
        else:
            # Single-run mode (low RAM) uses all physical cores; two parallel runs use 4 + 4.
            threads = SOLO_THREADS if ram < TWO_JOB_RAM_GB else 4
            print(f"Starting {run.run_id} with {threads} threads ({ram:.2f} GiB available)", flush=True)
            try:
                timing = pilot.launch(deck, threads)
                timing["threads"] = threads
            except (OSError, ValueError) as exc:
                return {"error": str(exc)}
            if "blocked" not in timing:
                return timing
            # The second RAM check is in the mandatory PowerShell wrapper.
            pause(run, timing["blocked"])


def remove_partial(path):
    # Only use validated, run-specific paths. Don't follow a directory junction.
    if path.resolve() != path or not path.is_relative_to(SIMS.parent):
        raise ValueError(f"Unsafe cleanup path {path}")
    if path.exists():
        shutil.rmtree(path)


def clean_animations(run):
    keep_vtk = "test" in (run.split, plan_splits().get(run.run_id))
    for raw in run.folder.glob("*A[0-9][0-9][0-9]"):
        if not keep_vtk or raw.with_suffix(".vtk").is_file():
            raw.unlink()
    if not keep_vtk:
        for vtk in run.folder.glob("*.vtk"):
            vtk.unlink()


def solve(run, min_free, stats):
    for attempt in (1, 2):
        deck = EXAMPLES[run.example[:3]].generate(dict(run.params, run_id=run.run_id), run.folder)
        meta = json.loads(deck.with_suffix(".json").read_text(encoding="utf-8"))
        timing = launch(run, deck, min_free)
        stats["solver_s"] += (timing["starter_s"] + timing["engine_s"]
                              if "engine_s" in timing else timing.get("total_s", 0))
        (run.folder / "timing.json").write_text(json.dumps(timing) + "\n", encoding="utf-8")
        result = pilot.check_output(deck, meta, timing.get("error", ""))
        if result["termination"] == "normal" or attempt == 2:
            return result
        print(f"{run.run_id} retrying after solver failure: {result['reason']}", flush=True)
        # Keep the failed launch diagnostics separate from the next Engine glob.
        archive = run.folder / "attempt_1"
        archive.mkdir()
        for path in run.folder.iterdir():
            if path.is_file():
                if path.suffix in (".log", ".out", ".json", ".csv") or path.name.endswith("T01"):
                    path.rename(archive / path.name)
                else:
                    path.unlink()


def convert_verified(run, result):
    if __package__:
        from . import to_zarr
    else:
        import to_zarr

    tags = run.tags
    if result.get("bottoming_out"):
        tags = (tags + " bottoming_out").strip()
    to_zarr.convert(run.folder, run.store, split=run.split, tags=tags, qc=result)
    proof = to_zarr.verify(run.folder, run.store)
    proof["zarr_MB"] = round(sum(p.stat().st_size for p in run.store.rglob("*") if p.is_file()) / 1e6, 4)
    temp = run.marker.with_suffix(".tmp")
    temp.write_text(json.dumps(proof) + "\n", encoding="utf-8")
    temp.replace(run.marker)
    return proof


def process(run, min_free, failures=None):
    start = time.monotonic()
    stats = dict(run_id=run.run_id, example=run.example, split=run.split, solver_s=0.0, zarr_MB=0)
    result = {}
    reason = skip_reason(run, current_failures([run]) if failures is None else failures)
    if reason:
        stats.update(status="skipped", qc=reason)
        if reason == "verified":
            # A restart can occur between marker publication and animation cleanup.
            clean_animations(run)
            marker = run.marker.read_text(encoding="utf-8").strip()
            if marker.startswith("{"):
                stats["zarr_MB"] = json.loads(marker).get("zarr_MB", 0)
    else:
        try:
            remove_partial(run.store)
            remove_partial(run.folder)
            result = solve(run, min_free, stats)
            if result["passed"]:
                proof = convert_verified(run, result)
                stats.update(status="ok", zarr_MB=proof["zarr_MB"])
                result.update(proof)
            else:
                stats["status"] = "failed"
        except Exception as exc:
            # A reader/codec failure must never leave a publishable store.
            result.update(passed=False, reason=f"{type(exc).__name__}: {exc}")
            stats["status"] = "failed"
            if run.store.exists() and not run.marker.exists():
                remove_partial(run.store)
        else:
            clean_animations(run)
        if stats["status"] == "failed":
            result.setdefault("rule_version", qc.RULE_VERSION)
            qc.log_failure(run.folder.parent.parent, run.run_id, result)
        stats["qc"] = json.dumps({key: result[key] for key in (*GATES, "reason", "frames", "max_abs_diff")
                                  if key in result}, separators=(",", ":"))
    return dict(stats, timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                total_s=round(time.monotonic() - start, 2), solver_s=round(stats["solver_s"], 2),
                disk_free_GB=round(free_disk(), 2))


def index_row(store):
    import zarr

    root = zarr.open_group(store, mode="r")
    attrs = root.attrs.asdict()
    params = root["params"].attrs.asdict()
    wall_time = params.pop("wall_time_s")
    for key in ("solver", "version"):
        params.pop(key, None)
    # Only promote numerical diagnostics. The store's top-level tags also
    # include plan and geometry flags that are independent of the QC rule.
    gates = {key: attrs["qc"].get(key) for key in GATES}
    row = {**attrs, **gates, "params": json.dumps(params, sort_keys=True), "wall_time_s": wall_time}
    row["plan_split"] = attrs.get("split", "")
    row["split"] = plan_splits().get(attrs["run_id"], row["plan_split"])
    return row


def reindex():
    DATA.mkdir(exist_ok=True)
    temp = DATA / "index.csv.tmp"
    count = 0
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, INDEX, extrasaction="ignore")
        writer.writeheader()
        for marker in sorted(DATA.glob("*/*.zarr/.verified")):
            writer.writerow(index_row(marker.parent))
            count += 1
    temp.replace(DATA / "index.csv")
    print(f"Indexed {count} verified runs in data/index.csv", flush=True)


def append(path, fields, row):
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        if not stream.tell():
            writer.writeheader()
        writer.writerow(row)


def execute(runs, jobs, min_free):
    baseline, observed = defaultdict(list), defaultdict(list)
    with (SIMS / "pilot_summary.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["passed"] == "True" and row.get("tags") != "e10_lowmass":
                baseline[row["example"]].append(float(row["total_s"]))
    failures = current_failures(runs)
    remaining = Counter(r.example for r in runs if not skip_reason(r, failures))

    def eta():
        seconds = sum(n * mean(observed[k] or baseline[k]) for k, n in remaining.items() if n)
        print(f"ETA {seconds / jobs / 3600:.2f} h for {sum(remaining.values())} runs "
              f"with {jobs} worker(s)", flush=True)

    eta()
    counts = Counter()
    last = time.monotonic()
    queue = iter(runs)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        active = {}
        while True:
            ram = psutil.virtual_memory().available / 1024**3
            allowed = jobs if ram >= TWO_JOB_RAM_GB else 1
            while len(active) < allowed and (run := next(queue, None)) is not None:
                active[pool.submit(process, run, min_free, failures)] = run
            if not active:
                break
            done, _ = wait(active, timeout=60, return_when=FIRST_COMPLETED)
            for future in done:
                run = active.pop(future)
                stats = future.result()
                append(SIMS / "batch_progress.csv", PROGRESS, stats)
                status = stats["status"]
                counts[status] += 1
                if status != "skipped":
                    remaining[run.example] -= 1
                    observed[run.example].append(stats["total_s"])
                if status == "ok":
                    append(DATA / "index.csv", INDEX, index_row(run.store))
                print(f"{run.run_id} {status} {stats['total_s']} s "
                      f"{stats['zarr_MB']} MB {stats['qc']}", flush=True)
            if time.monotonic() - last >= 60:
                eta()
                last = time.monotonic()
    print("Finished", dict(counts))
    return int(bool(counts["failed"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--examples", nargs="+", choices=EXAMPLES)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--order", choices=("interleave", "plan", "example"), default="interleave")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--reindex", action="store_true")
    args = parser.parse_args(argv)
    if args.reindex:
        reindex()
        return 0
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")
    runs = read_plan(args.examples, args.order, args.limit)
    if args.dry_run:
        failures = current_failures(runs)
        pending = 0
        for run in runs:
            reason = skip_reason(run, failures)
            action = "skip" if reason else "run"
            pending += not reason
            print(f"{action} {run.run_id} {run.example} {run.split} {reason}".rstrip())
        print(f"{len(runs)} rows, {pending} to run, {len(runs) - pending} to skip, no changes")
        return 0
    min_free = float(os.environ.get("CRASH_MIN_FREE_GB", "1.0"))
    if not math.isfinite(min_free) or min_free <= 0:
        parser.error("CRASH_MIN_FREE_GB must be finite and positive")
    # Recover any verified rows committed just before a previous interruption.
    reindex()
    return execute(runs, args.jobs, min_free)


if __name__ == "__main__":
    raise SystemExit(main())
