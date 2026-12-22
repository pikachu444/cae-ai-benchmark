"""One explicit, human-scoped continuation. Never retry a job with an 800-step receipt."""

import sys

import plan16
from admission import code
from compare import POLICY, B
from gate16 import NEMO, PILOT, SEARCH, D, R, pilot_jobs, read_scores
from queue16 import active, run_one

from context import dump, now, rd, record, sha

REST = "cae-v16-rest"


def outstanding(name):
    assert name == REST and not (B / "STOP").exists()
    closure = rd(R / SEARCH / "verified.json")
    assert closure["partial"] and closure["count"] == 16 and not closure["complete"]
    assert closure["outstanding"] == sha(B / "outstanding.json")
    pending = rd(B / "outstanding.json")["jobs"]
    all_specs = pilot_jobs(NEMO, True)
    prior = read_scores(SEARCH)
    assert len(prior) == 16 and len(pending) == 14 and len(read_scores(PILOT)) == 15
    completed = {q["id"] for q in prior}
    keys = lambda q: (q["model"], q["ex"], float(q["rate"]))
    existing = {keys(q) for q in prior + read_scores(PILOT)}
    assert len(existing) == 31 and not existing & {keys(q) for q in pending}
    expected = [
        dict(s, id=s["id"] + "-rest") for s in all_specs if s["id"] not in completed
    ]
    assert sorted(expected, key=keys) == sorted(pending, key=keys)
    assert not (R / REST / "attempt.json").exists()
    return "pilots", pending


def handoff():
    root = R / SEARCH
    marker = "superseded-policy-only " + sha(POLICY) + " " + sha(root / "terminal.json")
    assert (D / "STOP").read_text() == marker
    assert rd(D / "issue.json")["kind"] == "FileNotFoundError"
    assert rd(B / "issue.json")["kind"] == "AssertionError"
    assert (
        rd(root / "closed.json")["restored"]
        and rd(root / "after.json")["reserved_s"] == 0
    )
    assert not any((q / "STOP").exists() for q in (R, R.parent / "review9", B, root))
    assert not (D / "released.json").exists() and not (B / "released.json").exists()
    outstanding(REST)
    target = B / "timeout"
    target.mkdir()
    for p in (D / "issue.json", B / "issue.json", D / "STOP"):
        if p == D / "STOP":
            assert p.read_text() == marker
        p.rename(target / (p.parent.name + "-" + p.name))
    active()
    dump(
        B / "handoff.json",
        dict(
            at=now(),
            source=sha(root / "verified.json"),
            policy=sha(POLICY),
            prior_admission="none",
            reason="transport timeout",
        ),
    )


def launch():
    assert __debug__
    if not (B / "handoff.json").exists():
        handoff()
    active()
    outstanding(REST)
    assert plan16.bundle()[0] == rd(D / "tests.json")["zip_sha256"]
    record(
        B / "remainder",
        dict(evidence=sha(B / "outstanding.json"), code=code(), policy=sha(POLICY)),
    )
    base = plan16.layout

    def layout(name):
        return dict(
            base(name),
            decision16b=sha(POLICY),
            eligibility=sha(B / "outstanding.json"),
            continuation_of=sha(R / SEARCH / "verified.json"),
            controller16b=code(),
        )

    plan16.tasks = outstanding
    plan16.layout = layout
    run_one(REST)


if __name__ == "__main__":
    assert sys.argv[1:] in (["--check"], ["--submit-outstanding"])
    if sys.argv[1] == "--check":
        _, jobs = outstanding(REST)
        assert not (R / REST).exists()
        print("eligible", len(jobs), "overlap", 0, "from", len(read_scores(SEARCH)))
    else:
        try:
            launch()
        except BaseException as error:
            dump(B / "remainder-issue.json", dict(at=now(), kind=type(error).__name__))
            raise
