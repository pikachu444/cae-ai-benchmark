"""Equal conditions for the PhysicsNeMo models, as pure functions of the queue records.

docs/PROTOCOL38.md: the output unit of review 36 goes to every direct model, MGN-AR gets the
statistics that contain its training noise, and an accuracy finding no longer stops the other
examples of the same model. Nothing here reads or writes a file.
"""

import math
from copy import deepcopy

DIRECT = {"transolver": 0.0001, "meshgraphnet": 0.0008, "figconvunet": 0.0064}
RATES = {**DIRECT, "meshgraphnet_ar": 0.000025}
TRACKS = ("p1_dynamic", "p2_collision")
# E02 goes last. It is also the reference for the comparison with the extra small-angle designs.
ORDER = ("E08", "E09", "E07", "E10", "E03", "E01", "E04", "E05", "E06", "01", "02", "E02")
PREFIX = "eq38-"
HOLD = "replace_with_eq38"
RETIRED = "superseded_by_eq38"
ACCURACY = ("above_matched_mean", "over_three_times_track_median")
CLOSED = ("verified", "investigate")
WAITING = ("reserved", "profiled", "parked")
STREAMS = ("velocity", "mesh", "world", "output")


def dynamic(jobs, model):
    """The 12 main jobs. The book also holds side experiments such as r19-*, which stay as they are."""
    return {
        k: j
        for k, j in jobs.items()
        if j["spec"]["model"] == model
        and j["spec"]["role"] == "main"
        and j["spec"]["track"] in TRACKS
    }


def quiet(book, model):
    """True if no job of the model has started without being closed, static examples included."""
    return all(
        j["stage"] in (*CLOSED, "diagnose") or (j["stage"] == "reserved" and not j.get("run_id"))
        for j in book["jobs"].values()
        if j["spec"]["model"] == model and j["owner"] == "pc"
    )


def hold(book, model, at):
    """Reserve the model for the replacement. Return False while one of its jobs is under way."""
    if not quiet(book, model):
        return False
    record = book.setdefault("output38", {}).setdefault(model, {})
    if "at_hold" not in record:
        first = next(iter(dynamic(book["jobs"], model)))
        record.update(at_hold=at, prior_hold=book["model_hold"].get(model))
        book["model_hold"][model] = dict(id=first, reason=HOLD, at=at)
        book["held"] = sorted(set(book["held"]) | {model})
    return True


def replace(application, model):
    """New IDs for the 12 dynamic jobs of one model. Rate, seed, updates and batch do not change."""
    new = deepcopy(application)
    method = new["selection29"]
    if new["jobs"] != method["jobs"]:
        raise ValueError("application and selection disagree")
    links = {}
    for k, s in new["jobs"].items():
        if s["model"] == model and s["track"] in TRACKS:
            if (s["rate"], s["seed"], s["updates"], s["batch"]) != (RATES[model], 41, 8000, 1):
                raise ValueError(f"{k}: unexpected settings")
            links[k] = PREFIX + k
    if sorted(new["jobs"][k]["ex"] for k in links) != sorted(ORDER):
        raise ValueError(f"{model}: 12 dynamic examples expected")
    plan = {links.get(k, k): dict(s, id=links.get(k, k)) for k, s in new["jobs"].items()}
    new["jobs"] = method["jobs"] = plan
    method["scaled"] = [links.get(k, k) for k in method["scaled"]]
    return new, links


def attach(application, model, units, statistics):
    """Put the train-only numbers in the signed application, never in the data packs."""
    if model in DIRECT:
        chosen = {ex: units[ex] for ex in ORDER}
        for ex, u in chosen.items():
            if u["solid"] or not (math.isfinite(u["scale"]) and u["scale"] > 0):
                raise ValueError(f"{ex}: invalid output unit")
        application["output_units38"] = chosen
    else:
        chosen = {ex: statistics[ex] for ex in ORDER}
        for ex, s in chosen.items():
            if set(s["streams"]) != set(STREAMS):
                raise ValueError(f"{ex}: incomplete statistics")
            if not all(v > 0 and math.isfinite(v) for _, std in s["streams"].values() for v in std):
                raise ValueError(f"{ex}: invalid deviation")
        application["statistics38"] = chosen
    return application


def retire(book, model, originals):
    """Close the old dynamic jobs. Finished ones keep their stage and score."""
    if book["model_hold"].get(model, {}).get("reason") != HOLD:
        raise ValueError(f"{model} is not reserved")
    for k, old in originals.items():
        if book["jobs"][k] != old:
            raise ValueError(f"{k} changed after it was recorded")
        if old["stage"] in ("reserved", "diagnose") and not old.get("score"):
            book["jobs"][k].update(stage="diagnose", reason=RETIRED, prior_reason=old.get("reason"))
        elif old["stage"] not in CLOSED:
            raise ValueError(f"{k}: {old['stage']}")
    del book["model_hold"][model]
    book["held"] = sorted(set(book["held"]) - {model})


def release(book, at):
    """Continue the other examples of a model after an accuracy finding.

    The finding stays: its job remains `investigate` with score and reason. A nonfinite result or
    a failed run keeps the model on hold.
    """
    freed = []
    for model, h in list(book["model_hold"].items()):
        job = book["jobs"].get(h["id"])
        if h["reason"] in ACCURACY and job and job["stage"] == "investigate":
            book.setdefault("released38", []).append(dict(h, model=model, released=at))
            del book["model_hold"][model]
            freed.append(model)
    book["held"] = sorted(set(book["held"]) - set(freed))
    return freed


def choose(order):
    """Queue rule for a separate book: one job at a time, closed examples are passed over."""

    def select(book, jobs, held, slots):
        if slots != 1:
            raise ValueError("one slot only")
        if held:
            return None, []
        by_example = {j["spec"]["ex"]: k for k, j in jobs.items()}
        for ex in order:
            k = by_example[ex]
            stage = jobs[k]["stage"]
            if stage in CLOSED:
                continue
            if stage not in WAITING:
                raise ValueError(f"{k}: {stage}")
            return ("measure" if stage == "reserved" else "continue"), [k]
        return None, []

    return select


def unfinished(book):
    return not book["model_hold"] and any(
        j["stage"] in WAITING for j in book["jobs"].values() if j["owner"] == "pc"
    )
