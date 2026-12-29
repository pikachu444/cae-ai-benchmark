"""One quality check for every FE analysis before it is used for training or scoring.

    python fe/gate.py crash RUN_DIRECTORY             OpenCourant folder with *_0001.out, *T01.csv, deck JSON
    python fe/gate.py static DECK.inp LOG --load 2    CalculiX deck and solver log
    python fe/gate.py index conf/index.csv ...        every design in these tables has a passed record

The first two print the measured values and end with an error when the analysis fails. `index` and
`require` read the ledger `conf/quality.csv`, so a design without a passed record cannot be used.
A gap in the evidence counts as a failure.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEDGER = HERE.parent / "conf/quality.csv"
FIELDS = (
    "run_id", "purpose", "split", "kind", "passed", "energy_error", "hourglass", "part_hourglass",
    "dt_drop", "min_sicn", "resolve_diff_pct", "sha256", "rule", "note",
)  # fmt: skip
RULE = "fe-gate-v1"
ENERGY = 0.05  # largest energy error over the whole run, not only up to the stop
HOURGLASS = 0.10  # share of internal energy, globally and per part
STEP_DROP = 10  # first time step / smallest time step
SICN = 0.03  # smallest signed inverse condition number of the corner tetrahedra
RESOLVE_PCT = 0.1  # allowed effect of the elements below SICN on the scored part
LOAD = 1e-3  # relative error of the applied force

REFERENCE = np.linalg.inv([[1, 0, 0], [0.5, 0.75**0.5, 0], [0.5, 12**-0.5, (2 / 3) ** 0.5]])


class QualityError(ValueError):
    pass


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def judge_crash(metrics):
    """Reasons why the metrics of convert/qc.py are not acceptable. Empty when they pass."""
    reasons = []
    if metrics.get("termination") != "normal":
        reasons.append("no normal termination")
    if metrics.get("negative_volume") is not False:
        reasons.append("negative volume, or not checked")
    for name, limit in (
        ("energy_error_full", ENERGY), ("hg_ratio", HOURGLASS),
        ("part_he_ratio", HOURGLASS), ("dt_drop", STEP_DROP),
    ):  # fmt: skip
        value = metrics.get(name)
        if value is None or not math.isfinite(value):
            reasons.append(f"{name} not recorded")
        elif not 0 <= value < limit:
            reasons.append(f"{name}={value:.6g} (limit < {limit})")
    if metrics.get("passed") is False:
        reasons.append(metrics.get("reason") or "rejected by convert/qc.py")
    return reasons


def crash(run_dir, meta=None):
    """Metrics of a finished OpenCourant run. Raises QualityError when it fails."""
    sys.path.insert(0, str(HERE / "study1"))
    sys.path.insert(0, str(HERE / "convert"))
    from qc import evaluate

    metrics = evaluate(Path(run_dir), meta)
    reasons = judge_crash(metrics)
    if reasons:
        raise QualityError(f"{run_dir}: " + "; ".join(reasons))
    return metrics


def sicn(corners):
    """Signed inverse condition number of tetrahedra, [..., 4, 3]. 1 is regular, <= 0 is inverted."""
    j = REFERENCE @ (corners[..., 1:, :] - corners[..., :1, :])
    a, b, c = (j[..., i, :] for i in range(3))
    adjugate = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], -2)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = 3 * np.linalg.det(j) / (
            np.linalg.norm(j, axis=(-2, -1)) * np.linalg.norm(adjugate, axis=(-2, -1))
        )  # fmt: skip
    return np.nan_to_num(value, nan=0.0)


def read_static(deck):
    """Smallest SICN per element set and the summed nodal force of a CalculiX C3D10 deck."""
    ids, xyz, cells, load = [], [], {}, 0.0
    section, name, pending = "", "", []
    with Path(deck).open() as f:
        for line in f:
            if line.startswith("*"):
                if pending:
                    raise QualityError(f"{deck}: incomplete element")
                head = [w.strip().upper() for w in line.strip().split(",")]
                section = head[0]
                options = dict(w.split("=", 1) for w in head[1:] if "=" in w)
                if section == "*ELEMENT":
                    if options.get("TYPE") != "C3D10":
                        raise QualityError(f"{deck}: element type {options.get('TYPE')} is not covered")
                    name = options.get("ELSET", "ALL")
                continue
            values = [w for w in line.split(",") if w.strip()]
            if section == "*NODE" and values:
                ids.append(int(values[0]))
                xyz.append([float(v) for v in values[1:4]])
            elif section == "*ELEMENT":
                pending += map(int, values)
                if len(pending) >= 11:
                    cells.setdefault(name, []).append(pending[1:5])
                    pending = []
            elif section == "*CLOAD" and values:
                load += float(values[2])
    if not cells or not ids:
        raise QualityError(f"{deck}: no nodes or elements")
    place = np.full(max(ids) + 1, -1)
    place[ids] = np.arange(len(ids))
    xyz = np.array(xyz)
    return {k: float(sicn(xyz[place[np.array(v)]]).min()) for k, v in cells.items()}, load


def judge_static(quality, log, load, nominal, resolve_diff_pct=None):
    reasons = []
    if "Job finished" not in log:
        reasons.append("solver did not finish")
    if "*ERROR" in log:
        reasons.append("solver error")
    if nominal is not None and not abs(abs(load) - nominal) <= LOAD * nominal:
        reasons.append(f"applied force {load:g}, expected {nominal:g}")
    poor = {k: v for k, v in quality.items() if not v >= SICN}
    if poor and any(not v > 0 for v in poor.values()):
        reasons.append("inverted element: " + ", ".join(poor))
    elif poor and (resolve_diff_pct is None or not 0 <= resolve_diff_pct <= RESOLVE_PCT):
        effect = "not measured" if resolve_diff_pct is None else f"{resolve_diff_pct:g} %"
        reasons.append(
            "SICN below %g in %s and effect on the scored part %s" % (SICN, ", ".join(poor), effect)
        )
    return reasons


def static(deck, log, nominal=None, resolve_diff_pct=None):
    """Mesh quality, solver end and load of one CalculiX analysis.

    `resolve_diff_pct` is the largest displacement change of the scored part, in percent of its
    peak, after solving again without the elements below the limit.
    """
    quality, load = read_static(deck)
    reasons = judge_static(quality, Path(log).read_text(errors="replace"), load, nominal, resolve_diff_pct)
    if reasons:
        raise QualityError(f"{deck}: " + "; ".join(reasons))
    return dict(min_sicn=quality, load=load, resolve_diff_pct=resolve_diff_pct)


def ledger(path=LEDGER):
    with Path(path).open(encoding="utf-8", newline="") as f:
        records = {}
        for r in csv.DictReader(f):
            key = r["run_id"], r["purpose"]
            if key in records:
                raise QualityError(f"{key} is recorded twice")
            records[key] = r
        return records


def require(run_ids, purpose="data", files=None, path=LEDGER):
    """Stop unless every analysis has a passed record. `files` maps run IDs to files to compare."""
    records = ledger(path)
    bad = []
    for rid in run_ids:
        r = records.get((rid, purpose))
        if r is None:
            bad.append(f"{rid}: no quality record")
        elif r["passed"] != "True":
            bad.append(f"{rid}: failed, {r['note']}")
        elif files and rid in files and (not r["sha256"] or digest(files[rid]) != r["sha256"]):
            bad.append(f"{rid}: file differs from the checked one")
    if bad:
        more = f" and {len(bad) - 10} more" if len(bad) > 10 else ""
        raise QualityError("; ".join(bad[:10]) + more)
    return len(set(run_ids))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="kind", required=True)
    p = sub.add_parser("crash")
    p.add_argument("run_dir", type=Path)
    p = sub.add_parser("static")
    p.add_argument("deck", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--load", type=float, help="nominal force in N")
    p.add_argument("--resolve-diff-pct", type=float)
    p = sub.add_parser("index")
    p.add_argument("tables", type=Path, nargs="+")
    p.add_argument("--purpose", default="data")
    args = parser.parse_args()
    try:
        if args.kind == "crash":
            print(json.dumps(crash(args.run_dir), indent=1))
        elif args.kind == "static":
            print(json.dumps(static(args.deck, args.log, args.load, args.resolve_diff_pct), indent=1))
        else:
            for table in args.tables:
                with table.open(encoding="utf-8-sig", newline="") as f:
                    ids = [r.get("run_id") or r["key"] for r in csv.DictReader(f)]
                print(table, require(ids, args.purpose), "passed")
    except QualityError as error:
        sys.exit(f"FAILED {error}")


if __name__ == "__main__":
    main()
