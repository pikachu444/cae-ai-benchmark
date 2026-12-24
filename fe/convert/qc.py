"""Quality gates for a single OpenCourant pilot directory.

Ratios are fractions, not percentages. The Engine's ERROR column and the
history use the same energy definition (Radioss User Guide, Computation
Checks, Energy Balance). Hourglass and contact energy are separate outputs.
"""

import csv
import io
import json
import math
import re
from pathlib import Path
from threading import Lock


RULE_VERSION = "contact-ke-v2"
STOP_MARGIN_MS = 0.5  # One animation interval, ten native history intervals.
ENERGY_LIMIT = 0.05
WINDOW_FIELDS = ("rule_version", "t_stop", "qc_window_end", "energy_error_full",
                 "energy_error_window", "truncated_at_stop")
WALL_FIELDS = ("t_ke_1pct", "wall_ke_fraction", "rim_clearance_mm")
_FAILURE_FIELDS = (
    "run_id", "termination", "hg_ratio", "part_he_ratio", "energy_error",
    "dt_drop", "negative_volume", "reason", *WINDOW_FIELDS, *WALL_FIELDS,
)
_FAILURE_LOCK = Lock()


_NATIVE_CHANNEL = r"(?:DATABASE_HISTORY_NODE +\d+|TH-INTER +\d+ +CONTACT\w*) +\w+\b"


def _history_label(field: str) -> str:
    # th_to_csv can leave non-text bytes after the padded variable token.
    # Keep the facility, ID and variable, especially VZ for rigid bodies.
    label = " ".join(field.split())
    match = re.match(_NATIVE_CHANNEL, label)
    return match[0] if match else label


def read_history(path: Path) -> list[dict[str, float]]:
    """Read th_to_csv output, collapsing space padding in part/variable names."""
    raw = Path(path).read_bytes().removeprefix(b"\xef\xbb\xbf").decode("latin-1")
    # th_to_csv writes up to three stray bytes (four with CRLF expansion)
    # after a padded node/interface variable. An unescaped quote there breaks
    # CSV tokenization. Strip only this suffix, leaving CSV validation strict.
    raw = re.sub(r'("' + _NATIVE_CHANNEL + r') {2,}.{1,4} "(?=,|\r?$)', r'\1"',
                 raw, flags=re.DOTALL | re.MULTILINE)
    with io.StringIO(raw, newline="") as source:
        reader = csv.reader(source, strict=True)
        names = [_history_label(name) for name in next(reader, [])]
        # The native converter adds an extra comma to the header only.
        if names and not names[-1]:
            names.pop()
        if not names or len(set(names)) != len(names):
            raise ValueError("missing or ambiguous time-history header")
        rows = []
        for values in reader:
            if not values:
                continue
            row = dict(zip(names, map(float, values), strict=True))
            if not all(map(math.isfinite, row.values())):
                raise ValueError(f"non-finite time history on line {reader.line_num}")
            rows.append(row)
    return rows


def impactor_motion(rows, meta):
    """Use the same signed Z momentum for the stop and the exported force history."""
    p, dt = meta["params"], meta["history_ms"]
    if len(rows) < 2 or rows[0]["time"] != 0 or rows[-1]["time"] < p["end_time"]-dt-0.005:
        raise ValueError("Missing or truncated impact history")
    if any(abs(b["time"] - a["time"] - dt) > 0.005 for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Unexpected time-history spacing, expected {dt} ms")
    first = rows[0]
    mass = p["mass"]
    if (math.isclose(first.get("impactor MASS", 0), mass, rel_tol=0.001)
            and math.isclose(first.get("impactor ZMOM", 0), -mass*p["velocity"], rel_tol=0.001)):
        return first["impactor MASS"], [r["impactor ZMOM"] for r in rows], "part momentum"
    # Rigid part channels can be zero when mass sits on the independent node.
    node = meta.get("impactor_node")
    vz = [k for k, v in first.items() if k.upper().endswith(" VZ")
          and (node is None or k == f"DATABASE_HISTORY_NODE {node} VZ")
          and math.isclose(v, -p["velocity"], rel_tol=0.001)]
    if len(vz) != 1:
        raise ValueError("No unique impactor velocity matching initial conditions")
    return mass, [r[vz[0]] * mass for r in rows], vz[0]


def _stop_time(rows, motion):
    if motion is None:
        # Standalone diagnostics without a deck can only identify a unique
        # tracked node. Ambiguous evidence cannot rescue a failed full run.
        channels = [k for k in rows[0] if k.endswith(" VZ")]
        if len(channels) != 1 or rows[0][channels[0]] >= 0:
            return None
        motion = [r[channels[0]] for r in rows]
    for i, (a, b) in enumerate(zip(motion, motion[1:])):
        if a < 0 <= b:
            t0, t1 = rows[i]["time"], rows[i+1]["time"]
            return t0 + (t1 - t0) * (-a / (b - a))
    return None


def _wall_stop(rows, meta, momentum):
    """First native sample below 1% guided-wall KE and minimum full-run rim clearance."""
    if __package__:
        from .generators.E02_round_tube_oblique import rim_travel_mm
    else:
        from generators.E02_round_tube_oblique import rim_travel_mm

    # Constant rigid mass and one free translational DOF. Total system KE
    # also contains the bending tube and cannot identify this event.
    dz = f"DATABASE_HISTORY_NODE {meta['impactor_node']} DZ"
    limit = rim_travel_mm(meta["params"]["angle"])
    travel = -min(row[dz] for row in rows)
    event = next((i for i, value in enumerate(momentum)
                  if abs(value) < 0.1 * abs(momentum[0])), None)
    return {
        "t_ke_1pct": rows[event]["time"] if event is not None else None,
        "wall_ke_fraction": (momentum[event] / momentum[0])**2 if event is not None else None,
        "rim_clearance_mm": limit - travel,
    }


def _step_drop(steps: list[float]) -> float:
    if not steps or not all(math.isfinite(dt) and dt > 0 for dt in steps):
        raise ValueError("missing or invalid time step")
    return steps[0] / min(steps)


def _engine_metrics(text: str) -> tuple[float, list[tuple[float, float]]]:
    """Extract cycle records. The element type and identifier vary with contact."""
    steps, errors = [], []
    for line in text.splitlines():
        if "%" not in line:
            continue
        tokens = line.split("%", 1)[0].split()
        if len(tokens) < 4 or not tokens[0].isdigit():
            continue
        t = float(tokens[1])
        if not steps and (int(tokens[0]) != 0 or t != 0):
            raise ValueError("missing initial cycle")
        if not math.isfinite(t) or (errors and t < errors[-1][0]):
            raise ValueError("invalid cycle time")
        steps.append(float(tokens[2]))
        errors.append((t, abs(float(tokens[-1])) / 100))
    if not errors or not all(math.isfinite(e) for _, e in errors):
        raise ValueError("missing or invalid cycle energy error")
    return _step_drop(steps), errors


def _history_metrics(rows, meta, engine_errors):
    if len(rows) < 2 or rows[0]["time"] != 0 or any(
        b["time"] <= a["time"] for a, b in zip(rows, rows[1:])
    ):
        raise ValueError("incomplete or non-monotonic time history")
    final_ie = rows[-1]["INTERNAL ENERGY"]
    if final_ie <= 0:
        raise ValueError("non-positive final internal energy")

    def energy(r):
        return r["INTERNAL ENERGY"] + r["KINETIC ENERGY"] + r["ROTATION ENERGY"]

    reference = energy(rows[0]) - rows[0]["EXTERNAL WORK"]
    motion = impactor_motion(rows, meta)[1] if meta is not None else None
    stop = _stop_time(rows, motion)
    wall = (_wall_stop(rows, meta, motion)
            if meta and meta.get("example") == "E02_round_tube_oblique" else {})
    end = meta["params"]["end_time"] if meta else max(rows[-1]["time"], engine_errors[-1][0])
    window = min(stop + STOP_MARGIN_MS, end) if stop is not None else end
    # Include terminal output rounded just beyond the nominal end on a full run.
    cutoff = window if window < end else math.inf
    full = max(e for _, e in engine_errors)
    windowed = max(e for t, e in engine_errors if t <= cutoff)
    hg_ratio = 0.0
    for row in rows:
        expected = reference + row["EXTERNAL WORK"]
        if expected <= 0:
            raise ValueError("non-positive reference energy")
        error = abs(energy(row) - expected) / expected
        full = max(full, error)
        if row["time"] <= cutoff:
            windowed = max(windowed, error)
        ie, hg = row["INTERNAL ENERGY"], abs(row["HOURGLASS ENERGY"])
        if ie > 0:
            hg_ratio = max(hg_ratio, hg / ie)
        elif hg > 0:
            raise ValueError("hourglass energy without positive internal energy")

    # /TH/PART, comment 6: for QEPH, part HE is numerical damping. Keep it
    # separate from the global perturbation hourglass energy used by the gate.
    part_he = [abs(v) for key, v in rows[-1].items() if key.endswith(" HE")]
    return {
        **wall,
        "hg_ratio": hg_ratio,
        "part_he_ratio": sum(part_he) / final_ie if part_he else None,
        "t_stop": stop, "qc_window_end": window,
        "energy_error_full": full, "energy_error_window": windowed,
        "energy_error": full if full < ENERGY_LIMIT else windowed,
        "dt_drop": _step_drop([row["TIME STEP"] for row in rows]),
    }


def evaluate(run_dir: Path, meta=None) -> dict:
    """Check one Engine output and its matching T01.csv, failing closed on gaps."""
    run_dir = Path(run_dir)
    result = {
        "termination": "missing", "hg_ratio": None, "part_he_ratio": None,
        "energy_error": None, "dt_drop": None, "negative_volume": None,
        "rule_version": RULE_VERSION, "t_stop": None, "qc_window_end": None,
        "energy_error_full": None, "energy_error_window": None, "truncated_at_stop": False,
    }
    reasons = []
    outputs = list(run_dir.glob("*_0001.out"))
    if len(outputs) != 1:
        return dict(result, passed=False, reason=f"expected one Engine output, found {len(outputs)}")
    output = outputs[0]
    try:
        text = output.read_text(encoding="latin-1")
        normal = re.search(r"^\s*NORMAL TERMINATION\s*$", text, re.MULTILINE)
        result["termination"] = "normal" if normal else "abnormal"
        if not normal:
            reasons.append("no normal termination")
        result["negative_volume"] = bool(re.search(
            r"\bNEGATIVE[ \t_-]+VOLUMES?\b|\bVOLUME\s+(?:IS\s+)?NEGATIVE\b", text, re.I
        ))
        if result["negative_volume"]:
            reasons.append("negative volume")
        result["dt_drop"], engine_errors = _engine_metrics(text)
        result["energy_error_full"] = result["energy_error"] = max(e for _, e in engine_errors)
    except (OSError, ValueError) as exc:
        return dict(result, passed=False, reason="; ".join([*reasons, f"Engine output: {exc}"]))

    stem = output.name.removesuffix("_0001.out")
    history = run_dir / (stem + "T01.csv")
    try:
        deck_info = run_dir / (stem + ".json")
        if meta is None and deck_info.is_file():
            meta = json.loads(deck_info.read_text(encoding="utf-8"))
        metrics = _history_metrics(read_history(history), meta, engine_errors)
        metrics["dt_drop"] = max(metrics["dt_drop"], result["dt_drop"])
        result.update(metrics)
        if "rim_clearance_mm" in metrics:
            if metrics["rim_clearance_mm"] <= 0:
                reasons.append("E02 physically ill-posed: wall reached the fixed base "
                               f"(minimum rim clearance {metrics['rim_clearance_mm']:.3f} mm)")
            elif metrics["t_ke_1pct"] is None:
                reasons.append("E02 wall KE never fell below 1% of initial KE "
                               f"by {meta['params']['end_time']:g} ms")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        reasons.append(f"time history: {exc}")

    for key, limit in (("hg_ratio", 0.10), ("energy_error", ENERGY_LIMIT), ("dt_drop", 10)):
        value = result[key]
        if value is not None and (not math.isfinite(value) or value >= limit):
            reasons.append(f"{key}={value:.6g} (limit < {limit})")
    result["truncated_at_stop"] = not reasons and result["energy_error_full"] >= ENERGY_LIMIT
    return dict(result, passed=not reasons, reason="; ".join(reasons))


def log_failure(example_dir: Path, run_id: str, result: dict) -> None:
    """Append each rejected attempt, including the measurements available at failure."""
    if result["passed"]:
        return
    path = Path(example_dir) / "failed.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _FAILURE_LOCK:
        # Upgrade legacy logs atomically. Blank versions remain eligible for retry.
        if path.exists() and path.stat().st_size:
            with path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                old = list(reader) if reader.fieldnames != list(_FAILURE_FIELDS) else None
            if old is not None:
                temp = path.with_suffix(".csv.tmp")
                with temp.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=_FAILURE_FIELDS)
                    writer.writeheader()
                    writer.writerows(old)
                temp.replace(path)
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=_FAILURE_FIELDS, extrasaction="ignore")
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(dict(result, run_id=run_id, rule_version=RULE_VERSION))
