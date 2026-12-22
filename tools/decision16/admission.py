"""Apply only the new job list in a fresh interpreter after the sealed LR session.

Reuse the v16 package builder, duplicate guard, lock, quota, STOP and receipt checks.
No change to any file under tools/review16 or to any running Python process.
"""

import plan16
from compare import DIR, POLICY, B
from decide import EDGE, decision, expansion_jobs
from gate16 import WAVES, D, R, mains

from context import rd, sha


def code():
    return {p.name: sha(p) for p in sorted(DIR.glob("*.py"))} | {"policy": sha(POLICY)}


def batches(outcomes):
    # The first submission after qualification contains admitted PhysicsNeMo models.
    # Keep every approved Crashtral job on its original data bundle.
    order = list(WAVES)[4:] + list(WAVES)[:4]
    result = []
    for wave in order:
        for family in ("nemo", "crash"):
            jobs = mains(wave, family, outcomes)
            if jobs:
                result.append(dict(wave=f"cae-v16-{family}-{wave}", jobs=jobs))
    ids = [s["id"] for q in result for s in q["jobs"]]
    assert len(ids) == len(set(ids)) <= 102
    assert sum("lite-" in s for s in ids) == 30
    return result


def tasks(name):
    assert (B / "handoff.json").exists() and not (B / "STOP").exists()
    controller = "resume" if (B / "resume/run.json").exists() else "controller"
    assert rd(B / controller / "run.json")["config"]["revision"] == code()
    assert rd(D / "tests.json")["code"] == plan16.current_code()
    if name == EDGE:
        jobs = expansion_jobs()
        assert jobs and not (B / "released.json").exists()
        assert jobs == rd(B / "first.json")["extension"]
        return "pilots", jobs
    chosen = rd(B / "released.json")
    outcomes = decision(chosen.get("deferred", []))
    assert chosen["policy"] == sha(POLICY) and chosen["selection"] == outcomes
    grouped = batches(outcomes)
    assert grouped == chosen["jobs"]
    first = next(q for q in grouped if not (R / q["wave"] / "verified.json").exists())
    assert first["wave"] == name
    return WAVES[name.split("-")[-1]][-1], first["jobs"]


def install():
    # The base guard calls layout twice, including just before acquiring the original
    # lock. Both times recompute the full decision and verify the signed-off code hashes.
    assert plan16.tasks.__module__ == "plan16"
    original_layout = plan16.layout

    def with_evidence(name):
        spec = original_layout(name)
        evidence = B / ("first.json" if name == EDGE else "released.json")
        return dict(
            spec,
            decision16b=sha(POLICY),
            eligibility=sha(evidence),
            controller16b=code(),
        )

    plan16.tasks = tasks
    plan16.layout = with_evidence
