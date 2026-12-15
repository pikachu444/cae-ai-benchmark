"""Quality gates for a single OpenCourant pilot directory.

Ratios are fractions, not percentages. The Engine's ERROR column and the
history use the same energy definition (Radioss User Guide, Computation
Checks, Energy Balance). Hourglass and contact energy are separate outputs.
"""

import csv
import math
import re
from pathlib import Path
from threading import Lock


_FAILURE_FIELDS = (
    "run_id", "termination", "hg_ratio", "part_he_ratio", "energy_error",
    "dt_drop", "negative_volume", "reason",
)
_FAILURE_LOCK = Lock()


def _history_label(field: str) -> str:
    # th_to_csv can leave non-text bytes after the padded variable token.
    # Keep the facility, ID and variable, especially VZ for rigid bodies.
    label = " ".join(field.split())
    match = re.match(r"(?:DATABASE_HISTORY_NODE \d+|TH-INTER \d+ CONTACT\w*) \w+\b", label)
    return match[0] if match else label


def read_history(path: Path) -> list[dict[str, float]]:
    """Read th_to_csv output, collapsing space padding in part/variable names."""
    with Path(path).open(newline="", encoding="latin-1") as source:
        if source.read(3) != "\xef\xbb\xbf":
            source.seek(0)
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


def _step_drop(steps: list[float]) -> float:
    if not steps or not all(math.isfinite(dt) and dt > 0 for dt in steps):
        raise ValueError("missing or invalid time step")
    return steps[0] / min(steps)


def _engine_metrics(text: str) -> tuple[float, float]:
    """Extract cycle records. The element type and identifier vary with contact."""
    steps, errors = [], []
    for line in text.splitlines():
        if "%" not in line:
            continue
        tokens = line.split("%", 1)[0].split()
        if len(tokens) < 4 or not tokens[0].isdigit():
            continue
        if not steps and int(tokens[0]) != 0:
            raise ValueError("missing initial cycle")
        steps.append(float(tokens[2]))
        errors.append(abs(float(tokens[-1])) / 100)
    if not errors or not all(map(math.isfinite, errors)):
        raise ValueError("missing or invalid cycle energy error")
    return _step_drop(steps), max(errors)


def _history_metrics(rows: list[dict[str, float]]) -> dict:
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
    energy_error = hg_ratio = 0.0
    for row in rows:
        expected = reference + row["EXTERNAL WORK"]
        if expected <= 0:
            raise ValueError("non-positive reference energy")
        energy_error = max(energy_error, abs(energy(row) - expected) / expected)
        ie, hg = row["INTERNAL ENERGY"], abs(row["HOURGLASS ENERGY"])
        if ie > 0:
            hg_ratio = max(hg_ratio, hg / ie)
        elif hg > 0:
            raise ValueError("hourglass energy without positive internal energy")

    # /TH/PART, comment 6: for QEPH, part HE is numerical damping. Keep it
    # separate from the global perturbation hourglass energy used by the gate.
    part_he = [abs(v) for key, v in rows[-1].items() if key.endswith(" HE")]
    return {
        "hg_ratio": hg_ratio,
        "part_he_ratio": sum(part_he) / final_ie if part_he else None,
        "energy_error": energy_error,
        "dt_drop": _step_drop([row["TIME STEP"] for row in rows]),
    }


def evaluate(run_dir: Path) -> dict:
    """Check one Engine output and its matching T01.csv, failing closed on gaps."""
    run_dir = Path(run_dir)
    result = {
        "termination": "missing", "hg_ratio": None, "part_he_ratio": None,
        "energy_error": None, "dt_drop": None, "negative_volume": None,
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
        result["dt_drop"], result["energy_error"] = _engine_metrics(text)
    except (OSError, ValueError) as exc:
        reasons.append(f"Engine output: {exc}")

    history = output.with_name(output.name.removesuffix("_0001.out") + "T01.csv")
    try:
        metrics = _history_metrics(read_history(history))
        # Engine printouts and TH samples run on different clocks.
        for key in ("dt_drop", "energy_error"):
            metrics[key] = max(metrics[key], result[key] or 0.0)
        result.update(metrics)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        reasons.append(f"time history: {exc}")

    for key, limit in (("hg_ratio", 0.10), ("energy_error", 0.05), ("dt_drop", 10)):
        value = result[key]
        if value is not None and (not math.isfinite(value) or value >= limit):
            reasons.append(f"{key}={value:.6g} (limit < {limit})")
    return dict(result, passed=not reasons, reason="; ".join(reasons))


def log_failure(example_dir: Path, run_id: str, result: dict) -> None:
    """Append each rejected attempt, including the measurements available at failure."""
    if result["passed"]:
        return
    path = Path(example_dir) / "failed.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _FAILURE_LOCK, path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FAILURE_FIELDS, extrasaction="ignore")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(dict(result, run_id=run_id))
