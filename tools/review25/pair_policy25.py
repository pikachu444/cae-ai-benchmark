"""Ten minutes made up of equal solo blocks, followed by ten minutes concurrent."""

IDS = tuple(f"r16-p1_dynamic-{m}-E02-s41" for m in ("transolver", "meshgraphnet"))
HARD_PER_SEC = 100
SOLO = 300
BOTH = 600


class FaultWatch:
    """Sustained system hard faults including mapped files, not soft faults."""

    def __init__(self):
        self.since = None

    def alert(self, now, rate):
        if rate is None or rate <= HARD_PER_SEC:
            self.since = None
        elif self.since is None:
            self.since = now
        return self.since is not None and now - self.since > 60


def decide(windows, holds=0, fault=False):
    solo = [x for x in windows if len(x["keys"]) == 1]
    pair = [x for x in windows if len(x["keys"]) == 2]
    valid = (
        len(pair) == 1
        and len(solo) == 2
        and {s["keys"][0] for s in solo} == set(IDS)
        and set(pair[0]["keys"]) == set(IDS)
        and all(s["seconds"] >= SOLO for s in solo)
        and pair[0]["seconds"] >= BOTH
        and all(x["ok"] and all(x["delta"][k] > 0 for k in x["keys"]) for x in windows)
    )

    def rate(sequence):
        return sum(sum(item["delta"].values()) for item in sequence) / sum(
            item["seconds"] for item in sequence
        )

    one = rate(solo) if valid else None
    two = rate(pair) if valid else None
    minimum = min([w["free"] for w in pair], default=None)
    accepted = (
        valid
        and two >= 1.20 * one
        and not holds
        and minimum > 800_000_000
        and not fault
    )
    return dict(
        valid=valid,
        solo_hz=one,
        dual_hz=two,
        gain_pct=(two / one - 1) * 100 if valid else None,
        free_min=minimum,
        ram_pauses=holds,
        fault_alert=fault,
        slots=2 if accepted else 1,
    )


def choose(book, ids=IDS):
    if tuple(ids) != IDS or len(set(ids)) != 2:
        raise ValueError("IDs")
    jobs = book["jobs"]
    for k in ids:
        v = jobs[k]
        s = v["spec"]
        if (
            v["owner"] != "pc"
            or v["stage"] != "reserved"
            or v.get("score")
            or s["ex"] != "E02"
            or k != s["id"]
            or s["role"] != "main"
            or (s["batch"], s["seed"], s["updates"]) != (1, 41, 8000)
        ):
            raise ValueError("duplicate or different protocol")
        v8 = jobs[k.replace("-E02-", "-E08-")]
        if (
            v8["stage"] != "verified"
            or float(v8["score"]["case_pct"]) >= 20.883253926883395
        ):
            raise ValueError("E08 gate")
    return [jobs[k]["spec"] for k in ids]
