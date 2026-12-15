"""Generate and run E01–E10. From the project root, use the project venv.

With no arguments, run all corners and reuse prior attempts. Use --rerun
to archive and replace selected attempts after correcting a model.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time

import psutil

if __package__:
    from .generators import EXAMPLES, pilot_id
    from .history import check_mapping, export_history
    from .qc import WINDOW_FIELDS, evaluate, log_failure
else:
    from generators import EXAMPLES, pilot_id
    from history import check_mapping, export_history
    from qc import WINDOW_FIELDS, evaluate, log_failure


SIMS = Path(__file__).resolve().parent
SUMMARY = SIMS / "pilot_summary.csv"
CORNERS = {"low": 0, "mid": 0.5, "high": 1}
FIELDS = (
    "example", "run_id", "nodes", "elements", "starter_s", "engine_s", "total_s",
    "termination", "hg_ratio", "part_he_ratio", "energy_error", "dt_drop", "negative_volume",
    "passed", "reason", "initial_ke_J", "final_ie_J", "final_ke_J", "peak_force_kN",
    "max_vz_m_s", "final_vz_m_s", "velocity_source",
    "bottoming_out", "max_travel_mm", "parts", "welds", "verified_welds",
    "min_contact_J", "max_contact_J", "final_contact_J", "tags", *WINDOW_FIELDS,
)


def case(module, corner, *, rerun=False):
    name = module.__name__.split(".")[-1]
    run_id = pilot_id(name[:3], corner)
    folder = SIMS / name / "pilot" / run_id
    deck = folder / f"{run_id}.k"
    # Keep previous native output together with the exact inputs which produced
    # it. Never read an earlier attempt's frames or log as new evidence.
    existing = folder.exists() and any(
        f not in (deck, deck.with_suffix(".json")) for f in folder.iterdir())
    if existing and rerun:
        archive = folder.with_name(run_id + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        folder.rename(archive)
        existing = False
    if not existing:
        fraction = CORNERS[corner]
        params = {key: (1-fraction)*lo + fraction*hi for key, (lo, hi) in module.PARAM_RANGES.items()}
        if hasattr(module, "pilot_params"):
            params.update(module.pilot_params(corner))
        module.generate(dict(params, run_id=run_id), folder)
    meta = json.loads(deck.with_suffix(".json").read_text(encoding="utf-8"))
    return deck, meta, existing


def launch(deck):
    args = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(SIMS / "run_opencourant.ps1"), "-Deck", str(deck), "-Threads", "4", "-Json"]
    start = time.perf_counter()
    proc = subprocess.run(args, cwd=deck.parent, capture_output=True, text=True, errors="replace")
    if proc.returncode:
        error = (proc.stderr or proc.stdout).strip()
        if "RAM check blocked launch" in error:
            return {"blocked": error.splitlines()[0]}
        (deck.parent / "runner.log").write_text(error, encoding="utf-8")
        return {"total_s": round(time.perf_counter() - start, 1),
                "error": error.splitlines()[0] if error else f"Runner exit {proc.returncode}"}
    return json.loads(proc.stdout)


def run(case_data, generate_only=False):
    deck, meta, existing = case_data
    folder = deck.parent
    row = {key: meta[key] for key in ("example", "run_id", "nodes", "elements")}
    row["tags"] = " ".join(meta.get("tags", []))
    row.update(parts=len(meta["part_ids"]), welds=len(meta["connectors"]))
    timing_path = folder / "timing.json"
    if existing:
        times = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    else:
        if generate_only:
            return dict(row, termination="not_run", reason="generation only")
        available = psutil.virtual_memory().available
        min_free = float(os.environ.get("CRASH_MIN_FREE_GB", "1.0"))
        if available <= min_free * 1024**3:
            return dict(row, termination="not_run",
                        reason=f"RAM check: {available / 1024**3:.2f} GiB available, need > {min_free} GiB")
        print(f"Starting {deck.stem} with 4 threads ({available / 1024**3:.2f} GiB free)", flush=True)
        try:
            times = launch(deck)
        except (OSError, ValueError) as exc:
            times = {"error": str(exc)}
        if "blocked" in times:
            return dict(row, termination="not_run", reason=times["blocked"])
        timing_path.write_text(json.dumps(times) + "\n", encoding="utf-8")
    row.update(times)
    row.update(check_output(deck, meta, times.get("error", "")))
    if row["truncated_at_stop"]:
        row["tags"] = (row["tags"] + " truncated_at_stop").strip()
    if not existing:
        log_failure(folder.parent.parent, deck.stem, row)
    return row


def check_output(deck, meta, runner_error=""):
    """Apply identical numerical, deck-mapping and history checks to pilots and batch rows."""
    folder = deck.parent
    row = evaluate(folder, meta)
    errors = [row["reason"], runner_error]
    if row["termination"] == "normal":
        for analyze in (check_mapping, export_history):
            try:
                row.update(analyze(deck, meta) or {})
            except (OSError, ValueError, KeyError, IndexError, csv.Error) as exc:
                errors.append(str(exc))
    if "bottoming_out" in row:
        meta.update(bottoming_out=row["bottoming_out"], max_travel_mm=row["max_travel_mm"])
        deck.with_suffix(".json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    if deck.stem.startswith("E02") and "max_travel_mm" in row:
        if row["max_travel_mm"] >= 200 or row["final_vz_m_s"] <= -0.2:
            errors.append(f"E02 wall travel {row['max_travel_mm']:.2f} mm, "
                          f"final VZ {row['final_vz_m_s']:.3f} m/s")
    row["reason"] = "; ".join(filter(None, errors))
    row["passed"] = not row["reason"]
    if not row["passed"]:
        row["truncated_at_stop"] = False
    return row


def review(cases, rows):
    """Read shapes after the solver pool finishes, keeping VTK out of launch workers."""
    completed = [(deck.parent, meta) for deck, meta, _ in cases
                 if rows[deck.stem]["termination"] == "normal"]
    if not completed:
        return True
    if __package__:
        from .plot_initial_final import FIGURES, physical_metrics, plot, plot_contact_sequence, plot_histories
    else:
        from plot_initial_final import FIGURES, physical_metrics, plot, plot_contact_sequence, plot_histories

    ok = True
    for folder, meta in completed:
        code = folder.name[:3]
        try:
            metrics = physical_metrics(folder)
            (folder / "physical_metrics.json").write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            print(folder.name, metrics)
            preferred = pilot_id(code, "high" if code in ("E02", "E07") else "mid")
            if folder.name == preferred and rows[folder.name]["passed"]:
                plot(code, folder, FIGURES / f"{meta['example']}_pilot.png")
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            print(f"{folder.name} physical review unavailable: {exc}")
            ok = False
    if len(completed) == len(EXAMPLES) * len(CORNERS) and all(
            rows[folder.name]["passed"] for folder, _ in completed):
        plot_histories(FIGURES / "pilot_histories.png")
        plot_histories(FIGURES / "pilot_histories_multipart.png", multipart=True)
        if ok:
            plot_contact_sequence(FIGURES / "pilot_contact_sequence.png")
    return ok


def save(rows):
    # The coordinator is the only CSV writer. Keep other corners on partial reruns.
    with SUMMARY.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, FIELDS, extrasaction="ignore")
        writer.writeheader()
        for code in EXAMPLES:
            for corner in CORNERS:
                key = f"{code}_{corner}"
                if code == "E10" and key in rows:
                    writer.writerow(dict(rows[key], tags="e10_lowmass"))
                current = pilot_id(code, corner)
                if current in rows:
                    writer.writerow(rows[current])


def report(rows):
    for code, module in EXAMPLES.items():
        example = module.__name__.split(".")[-1]
        group = [rows[pilot_id(code, c)] for c in CORNERS if pilot_id(code, c) in rows]
        if not group:
            continue
        image = Path("reports/figures") / f"{example}_pilot.png"
        image_status = image if (SIMS.parent / image).exists() else f"{image} (pending)"
        timings = [float(row["total_s"]) for row in group if row.get("total_s")]
        mean = f"mean {sum(timings)/len(timings):.1f} s" if timings else "no timings"
        print(f"\n{example}   {image_status}   {mean}")
        for row in group:
            status = "not run" if row["termination"] == "not_run" else (
                "PASS" if str(row["passed"]) == "True" else "FAIL")
            elapsed = f"{row['total_s']} s" if row.get("total_s") else "—"
            qc = ""
            if all(row.get(k) not in ("", None) for k in ("hg_ratio", "energy_error", "dt_drop")):
                qc = (f"  HG/IE {float(row['hg_ratio']):.2%}"
                      f"  |error| {float(row['energy_error']):.2%}"
                      f"  dt drop {float(row['dt_drop']):.2f}×"
                      f"  negative volume {row['negative_volume']}")
            flags = "  bottoming_out" if str(row.get("bottoming_out")) == "True" else ""
            print(f"  {row['run_id']:9s} {row['nodes']} nodes {row['elements']} shells"
                  f"  {row.get('parts', '')} parts {row.get('welds', '')} welds"
                  f"  {elapsed:>8s}  {status}{qc}{flags}  {row['reason']}")
    print("\nPASS covers numerical QC and output checks. See physical_metrics.json"
          " and sims/CHANGELOG_chunk{1,2}.md for the deformation review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", nargs="*", metavar="E01…E10")
    parser.add_argument("--corner", choices=CORNERS)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--no-review", action="store_true",
                        help="Defer VTK analysis and plotting to a later cached pass")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.examples or EXAMPLES))
    if not set(selected).issubset(EXAMPLES):
        parser.error("Expected example codes E01 through E10")
    rows = {}
    if SUMMARY.exists():
        with SUMMARY.open(encoding="utf-8", newline="") as source:
            rows = {row["run_id"]: row for row in csv.DictReader(source)}
    cases = [case(EXAMPLES[code], corner, rerun=args.rerun)
             for code in selected for corner in ([args.corner] if args.corner else CORNERS)]
    success = True
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = [pool.submit(run, item, args.generate_only) for item in cases]
        for future in as_completed(results):
            row = future.result()
            rows[row["run_id"]] = row
            success &= bool(row.get("passed"))
            save(rows)
    if not args.generate_only and not args.no_review:
        success &= review(cases, rows)
    report(rows)
    return 0 if success or args.generate_only else 1


if __name__ == "__main__":
    raise SystemExit(main())
