"""Keep a fixed 102-run inventory while permitting a signed transfer, diagnosis, or priority demotion."""

import math
from statistics import median

from policy26 import held_models, plan
from policy26 import validate as fixed


def validate(book, approved):
    # The Windows policy module is immutable. A signed external assignment is not a PC candidate.
    ownership = book.get("secondary28", {})
    external = set(ownership.get("ids", []))
    shadow = {}
    for k, v in book["jobs"].items():
        if v["owner"] == "k2":
            assert (
                k in external
                and ownership.get("reservation")
                and v["stage"] in ("queued", "kaggle", "reserved_k2")
            )
            assert (
                not v.get("score") and not v.get("session") and v["spec"]["ex"] == "09"
            )
            shadow[k] = dict(v, owner="k2-candidate", stage="next_kaggle")
        else:
            assert k not in external or v["owner"] == "kaggle-verified"
            shadow[k] = v
    fixed({"jobs": shadow}, approved)
    return {k: book["jobs"][k] for k in approved}


def anomaly(jobs, key, score):
    v = float(score["case_pct"])
    if not math.isfinite(v):
        return "nonfinite"
    if v > float(score["matched_mean"]):
        return "above_matched_mean"
    spec = jobs[key]["spec"]
    peers = [
        float(row["score"]["case_pct"])
        for k, row in jobs.items()
        if k != key
        and row["stage"] == "verified"
        and row["spec"]["model"] == spec["model"]
        and row["spec"]["track"] == spec["track"]
        and row.get("score")
    ]
    if len(peers) >= 3 and v > 3 * median(peers):
        return "over_three_times_track_median"
    return None


def held(q, jobs, bound):
    result = held_models(jobs, bound)
    if q.get("geo27", {}).get("stage") != "retained":
        result.add("geotransolver")
    result.update(q.get("model_hold", {}))
    return result


def next_work(q, jobs, blocked, slots):
    suspected = set(q.get("audit27_suspects", []))
    if suspected:
        mode, keys = plan(jobs, blocked | suspected, slots)
        if keys:
            return mode, keys
    return plan(jobs, blocked, slots)
