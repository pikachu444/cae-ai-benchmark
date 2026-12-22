"""No performance cutoff. Keep one exercise together, with the original applicability matrix."""

from pathlib import Path
from collections import Counter
from context import V, rd, rows, sha
from gate16 import EX, NEMO, R, RATES, allocate, catalog, estimates, pilot_jobs
from local16 import GROUP
from decide import candidates
from compare import B, POLICY

HERE = Path(__file__).resolve().parent
OUT = V / "out/review19"
RULE = rd(HERE / "policy19.json")
PREVIOUS = RULE["prior"]
CHECK = "cae-v16-r19-check"
PREFIX = "cae-v16-r19-"
ADDED = {"meshgraphnet_ar": 12, "geotransolver": 15, "figconvunet": 15}


def rates():
    chosen = rd(B / "selected.json")
    assert chosen["policy"] == sha(POLICY)
    assert chosen["rates"] == candidates(True)[0]
    assert set(chosen["rates"]) == set(NEMO)
    return {**RATES, **chosen["rates"]}


def inventory():
    lr = rates()
    old = rd(B / "released.json")
    assert old["count"] == 60
    approved = {s["id"]: s for q in old["jobs"] for s in q["jobs"]}
    full = [dict(s, id="r16-" + s["id"], rate=lr[s["model"]]) for s in catalog()]
    assert len(full) == len({s["id"] for s in full}) == 102
    assert len({(s["ex"], s["model"]) for s in full}) == 102
    assert {s["id"]: s for s in full if s["id"] in approved} == approved
    assert Counter(s["model"] for s in full if s["id"] not in approved) == ADDED
    assert all(
        s["role"] == "main"
        and s["updates"] == 8000
        and s["batch"] == 1
        and s["seed"] == 41
        for s in full
    )
    kept = set()
    for name in PREVIOUS:
        f = R / name
        assert (f / "attempt.json").exists()
        for s in sum(rd(f / "run.json")["config"]["plan"]["slots"], []):
            assert (
                s == approved[s["id"]]
                and s["ex"] in ("E08", "E09")
                and s["id"] not in kept
            )
            kept.add(s["id"])
    assert len(kept) == 8
    return full, kept


def schedule():
    full, kept = inventory()
    checks = RULE["diagnostics"]
    lr = rates()
    pilots = [
        dict(s, rate=lr[s["model"]], id="r19-" + s["id"], control=checks[s["model"]])
        for s in pilot_jobs(checks)
    ]
    assert len(pilots) == 6 and set(s["ex"] for s in pilots) == set(EX)
    assert lr["figconvunet"] == 0.0064 and lr["meshgraphnet_ar"] == 2.5e-5
    blocks = {CHECK: ("pilots", pilots)}
    for ex in RULE["scheduled_examples"]:
        jobs = [s for s in full if s["ex"] == ex and s["id"] not in kept]
        assert len(jobs) == (
            3 if ex in ("E08", "E09") else 6 if ex in ("E8", "E9", "09") else 7
        )
        blocks[PREFIX + ex.lower()] = (GROUP[ex], jobs)
    assert sum(len(v) for _, v in blocks.values()) == 100
    return blocks


def code():
    return {
        p.name: sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".json")
    }


def evidence():
    proof = {}
    for name, file, source in (
        ("ar", "trace.csv", "ar19.py"),
        ("geo", "diagnostic.csv", "geo19.py"),
    ):
        base = OUT / name
        d = rd(base / "verified.json")
        assert d["source"] == sha(HERE / source) and d["scores"] == sha(base / file)
        assert d["count"] == 3 and {s["ex"] for s in rows(base / file)} == set(EX)
        if name == "ar":
            assert d["adapter"] == sha(HERE / "adapt19.py")
        proof[name] = sha(base / "verified.json")
    return proof


def loads(jobs):
    return allocate(jobs, estimates())[1]
