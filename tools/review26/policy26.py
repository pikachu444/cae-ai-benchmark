"""The ordering policy is independent of network access and of process launch."""

from statistics import median

ORDER = (
    "E07",
    "E10",
    "E09",
    "E03",
    "E01",
    "E02",
    "E04",
    "E05",
    "E06",
    "E8",
    "E9",
    "01",
    "02",
    "09",
)
MODELS = (
    "transolver",
    "meshgraphnet",
    "lite-5M",
    "geotransolver",
    "figconvunet",
    "lite-29M",
    "meshgraphnet_ar",
)
SAFE = 6_000_000_000
STAGES = {"reserved", "profiled", "parked"}
DONE = {"verified", "investigate", "diagnose", "quarantined", "next_kaggle"}
EXPECTED = {"p1_dynamic": 70, "p1_static": 12, "p2_collision": 14, "p2_phone": 6}


def slots(evidence):
    d = evidence["decision"]
    if not d["valid"] or d["slots"] != 2:
        return 1
    return (
        2
        if (
            d["dual_hz"] >= 1.2 * d["solo_hz"]
            and not d["ram_pauses"]
            and d["free_min"] > 800_000_000
            and not d["fault_alert"]
            and not evidence["high"]
            and not any(r["holds"] for r in evidence["jobs"].values())
        )
        else 1
    )


def validate(book, approved):
    jobs = {k: r for k, r in book["jobs"].items() if r["spec"]["role"] == "main"}
    assert len(jobs) == len(approved) == 102 and set(jobs) == set(approved)
    assert all(
        sum(r["spec"]["track"] == t for r in jobs.values()) == n
        for t, n in EXPECTED.items()
    )
    for k, r in jobs.items():
        spec = r["spec"]
        assert spec == approved[k] and spec["id"] == k and spec["role"] == "main"
        assert (spec["batch"], spec["updates"], spec["seed"]) == (1, 8000, 41)
        assert spec["model"] in MODELS and spec["rate"] > 0
        if r["owner"] != "pc":
            assert (r["owner"] == "kaggle-verified" and r["stage"] == "verified") or (
                r["owner"] == "k2-candidate" and r["stage"] == "next_kaggle"
            )
        if r.get("score"):
            assert r["stage"] in ("verified", "investigate")
    return jobs


def held_models(jobs, bound):
    scores = [v for v in jobs.values() if v["spec"]["ex"] == "E08"]
    assert len(scores) == 7 and {r["spec"]["model"] for r in scores} == set(MODELS)
    assert all(r["stage"] in ("verified", "investigate") for r in scores)
    return {
        v["spec"]["model"]
        for v in scores
        if v["stage"] == "investigate" or float(v["score"]["case_pct"]) >= bound
    }


def pending(jobs, held):
    items = [
        k
        for k, v in jobs.items()
        if v["owner"] == "pc"
        and v["stage"] in STAGES
        and v["spec"]["model"] not in held
        and v["spec"]["role"] == "main"
        and not v.get("score")
    ]

    def priority(k):
        s = jobs[k]["spec"]
        return (
            ORDER.index(s["ex"]),
            jobs[k]["stage"] != "parked",
            MODELS.index(s["model"]),
        )

    return sorted(items, key=priority)


def safe_pair(a, b, board_used=0):
    if not a or not b or a.get("paused") or b.get("paused"):
        return False
    for m in [a, b]:
        if m["step"] != 200 or m["peak"] <= 0 or m["reserved"] <= 0:
            return False
    # Conservative combined limit, plus separate board allowance for CUDA contexts and display.
    return (
        sum(m["peak"] + m["reserved"] for m in (a, b)) <= SAFE
        and board_used + sum(m["reserved"] for m in (a, b)) + 512_000_000 <= SAFE
    )


def plan(jobs, held, lanes):
    keys = pending(jobs, held)
    if not keys:
        return None, []
    k = keys[0]
    v = jobs[k]
    if v["stage"] == "reserved":
        return "measure", [k]
    if lanes == 2 and len(keys) > 1 and v["stage"] != "parked":
        z = keys[1]
        b = jobs[z]
        if b["spec"]["ex"] == v["spec"]["ex"]:
            if b["stage"] == "reserved":
                return "measure", [z]
            if b["stage"] == "profiled" and safe_pair(v["profile"], b["profile"]):
                return "continue", [k, z]
    return "continue", [k]


def outcome(pause_s, wall_s, busy, quiet):
    assert 0 <= pause_s <= wall_s and wall_s > 0
    if pause_s / wall_s > 0.2:
        return "memory_wait"
    if len(busy) >= 2 and len(quiet) >= 2 and median(busy) > 1.3 * median(quiet):
        return "paging"
    return "fit"


def next_failure(last, reason):
    if not reason:
        return {"cause": None, "count": 0, "block": False}
    n = 1 if last.get("cause") != reason else last["count"] + 1
    return dict(cause=reason, count=n, block=n >= 2)


def reconnect(snapshot, manifest, idle_reads):
    """Only launch a new process after positive proof that *all* workers are gone."""
    if (
        not snapshot
        or snapshot.get("wave") != manifest
        or snapshot.get("known") is not True
    ):
        return "hold"
    if snapshot["active"]:
        return "follow"
    if snapshot.get("terminal"):
        return "collect"
    if idle_reads < 2:
        return "confirm"
    if snapshot.get("resumable") is True:
        return "resume"
    return "hold"
