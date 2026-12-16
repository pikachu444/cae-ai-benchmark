"""Process one plan row, retaining verified stores and failure diagnostics."""
from __future__ import annotations

import logging
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from itertools import zip_longest
import json
from pathlib import Path
import re
import shutil
import time

import psutil

from . import pilot, qc
from .registry import EXAMPLES


logger = logging.getLogger(__name__)

SIMS = Path.cwd() / "sims"
DATA = SIMS.parent / "data"
GATES = ("termination", "hg_ratio", "part_he_ratio", "energy_error", "dt_drop", "negative_volume",
         *qc.WINDOW_FIELDS)
INDEX = ("run_id", "example", "split", "plan_split", "tags", "params", "nodes", "elements", "wall_time_s", *GATES)
PROGRESS = ("timestamp", "run_id", "example", "split", "status", "solver_s", "total_s",
            "qc", "zarr_MB", "disk_free_GB")


@dataclass(frozen=True)
class Run:
    """One validated plan row and its job-specific paths."""
    run_id: str
    example: str
    split: str
    tags: str
    params: dict

    @property
    def folder(self) -> Path:
        """Native output directory for this plan row."""
        return SIMS / self.example / "runs" / self.run_id

    @property
    def store(self) -> Path:
        """Per-run Zarr directory."""
        return DATA / self.example / (self.run_id + ".zarr")

    @property
    def marker(self) -> Path:
        """Proof published only after independent array verification."""
        return self.store / ".verified"


def read_plan(examples: list[str] | None = None, order: str = 'interleave', limit: int | None = None) -> list[Run]:
    """Validate identities and splits before ordering or limiting jobs."""
    runs, seen = [], set()
    with (SIMS / "batch_plan.csv").open(encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            raw["params"] = json.loads(raw["params"])
            run = Run(**raw)
            code = run.example[:3]
            if (code not in EXAMPLES or EXAMPLES[code].name != run.example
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
    return runs[:limit]


def current_failures(runs: list[Run]) -> set[tuple[str, str]]:
    """Snapshot the latest failure per row before workers can append to these logs."""
    versions = {}
    for example in {run.example for run in runs}:
        path = SIMS / example / "failed.csv"
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    versions[example, row["run_id"]] = row.get("rule_version")
    return {key for key, version in versions.items() if version == qc.RULE_VERSION}


def skip_reason(run: Run, failures: set | None) -> str:
    """Prefer verified data over failure records from the active rule."""
    if run.marker.is_file():
        return "verified"
    if (run.example, run.run_id) in failures:
        return f"failed under QC rule {qc.RULE_VERSION}"
    return ""


def free_disk() -> float:
    """Return available GiB on the simulation volume."""
    return shutil.disk_usage(SIMS).free / 1024**3


def pause(run: Run, reason: str) -> None:
    """Record a resource wait without consuming a solver attempt."""
    line = f"{datetime.now().astimezone().isoformat()} {run.run_id} paused 60 s, {reason}"
    logger.info(line)
    with (SIMS / "batch.log").open("a", encoding="utf-8") as log:
        log.write(line + "\n")
    time.sleep(60)


def launch(run: Run, deck: Path, min_free: float) -> dict:
    """Wait for disk and RAM headroom before invoking the adapter."""
    while True:
        disk = free_disk()
        ram = psutil.virtual_memory().available / 1024**3
        if disk < 15:
            pause(run, f"{disk:.2f} GiB disk free, need 15 GiB")
        elif ram <= min_free:
            pause(run, f"{ram:.2f} GiB RAM available, need > {min_free:g} GiB")
        else:
            logger.info(f"Starting {run.run_id} with 1 thread ({ram:.2f} GiB available)")
            try:
                timing = pilot.launch(deck)
            except (OSError, ValueError) as exc:
                return {"error": str(exc)}
            if "blocked" not in timing:
                return timing
            # The second RAM check is in the native adapter.
            pause(run, timing["blocked"])


def remove_partial(path: Path) -> None:
    # Only use validated, run-specific paths. Don't follow a directory junction.
    """Remove only a validated, non-redirected partial run path."""
    if path.resolve() != path or not path.is_relative_to(SIMS.parent):
        raise ValueError(f"Unsafe cleanup path {path}")
    if path.exists():
        shutil.rmtree(path)


def clean_animations(run: Run) -> None:
    """Keep test VTK files and originals when conversion is incomplete."""
    for raw in run.folder.glob("*A[0-9][0-9][0-9]"):
        if run.split != "test" or raw.with_suffix(".vtk").is_file():
            raw.unlink()
    if run.split != "test":
        for vtk in run.folder.glob("*.vtk"):
            vtk.unlink()


def solve(run: Run, min_free: float, stats: dict) -> dict:
    """Generate and launch a job, retrying abnormal termination once."""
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
        logger.info(f"{run.run_id} retrying after solver failure: {result['reason']}")
        # Keep the failed launch diagnostics separate from the next Engine glob.
        archive = run.folder / "attempt_1"
        archive.mkdir()
        for path in run.folder.iterdir():
            if path.is_file():
                if path.suffix in (".log", ".out", ".json", ".csv") or path.name.endswith("T01"):
                    path.rename(archive / path.name)
                else:
                    path.unlink()


def convert_verified(run: Run, result: dict) -> dict:
    """Convert, compare with native data and atomically publish verification."""
    from crashbench.data import zarr_io as to_zarr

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


def process(run: Run, min_free: float, failures: set | None = None) -> dict:
    """Resume or execute a single run and return its progress row."""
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


@lru_cache(maxsize=4)
def _plan_splits(path: Path, mtime_ns: int) -> dict[str, str]:
    """Share the full plan ranking across reindex and incremental appends."""
    from crashbench.data.splits import assign_splits

    with path.open(encoding="utf-8", newline="") as stream:
        return assign_splits(csv.DictReader(stream))


def index_row(store: Path) -> dict:
    """Project verified metadata onto the stable CSV schema."""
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
    plan = SIMS / "batch_plan.csv"
    splits = _plan_splits(plan, plan.stat().st_mtime_ns) if plan.is_file() else {}
    plan_split = attrs.get("split", "")
    return {**attrs, **gates, "params": json.dumps(params, sort_keys=True),
            "wall_time_s": wall_time, "plan_split": plan_split,
            "split": splits.get(attrs["run_id"], plan_split)}


def reindex() -> None:
    """Atomically rebuild the index from verification markers."""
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
    logger.info(f"Indexed {count} verified runs in data/index.csv")


def append(path: Path, fields: tuple, row: dict) -> None:
    """Append a CSV record, emitting a header only for a new file."""
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        if not stream.tell():
            writer.writeheader()
        writer.writerow(row)


