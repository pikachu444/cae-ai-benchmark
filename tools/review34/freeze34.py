"""Apply the validated LR only to already-standardized dynamic designs.

The original signed roster and all closed jobs remain independently verifiable.
The new contract carries per-job changes and is loaded only by the successor.
"""

import hashlib
import json
from copy import deepcopy
from context import rd, sha, now, commit, dump
from guard34 import D, C, P, PC, AR, GEO, PIN, RULE, check_closed
from policy34 import RATES, MODELS
from routing26 import validate
from method29 import active

ROOT = D / "continuation"
APP = ROOT / "application.json"
PLAN = ROOT / "roster.json"
SIGN = ROOT / "contract.json"
RESULT = D / "complete.json"


def digest(s):
    return hashlib.sha256(
        json.dumps(s, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def revise(original, oldapp, choices):
    assert set(choices) == set(MODELS)
    q = deepcopy(original)
    app = deepcopy(oldapp)
    jobs = q["jobs"]
    signed = app["selection29"]
    roster = app["jobs"]
    assert signed["jobs"] == roster
    validate(q, roster)
    assert q["lr34"]["stage"] == "validated" and "prior34" not in q
    scaled = set(signed["scaled"])
    assert len(scaled) == 72 and q["scale29"]["scaled"] == sorted(scaled)
    assert all(
        i["stage"] not in ("training", "probe", "measuring", "paired")
        for i in jobs.values()
    )
    prior = {}
    changes = {}
    for old in sorted(scaled):
        job = jobs[old]
        model = job["spec"]["model"]
        s = roster[old]
        assert job["owner"] == "pc" and job["design_scaling"] == "global_z"
        assert (
            s["track"] in ("p1_dynamic", "p2_collision") and s["rate"] == RATES[model]
        )
        choice = choices[model]
        rate = choice["rate"]
        assert (
            choice["factor"] in (0.25, 0.5, 1, 2, 4)
            and rate == s["rate"] * choice["factor"]
        )
        if rate == s["rate"]:
            continue
        assert choice["reason"] == "confirmed"
        key = old
        if job["stage"] in ("verified", "investigate"):
            assert old == GEO and job["score"]["verified"] and job["run_id"]
            key = "lr34-" + old
            assert key not in jobs and key not in roster
            prior[old] = dict(
                previous=jobs.pop(old), successor=key, reason="superseded_lr34"
            )
            jobs[key] = dict(
                owner="pc",
                stage="fit",
                cost=deepcopy(job["cost"]),
                prior=old,
                design_scaling="global_z",
            )
            if model in q.get("model_hold", {}):
                assert q["model_hold"][model]["id"] == old
                prior[old]["hold"] = q["model_hold"].pop(model)
            scaled.remove(old)
            scaled.add(key)
            roster.pop(old)
        else:
            assert (
                job["stage"] in ("fit", "reserved")
                and not job.get("session")
                and not job.get("run_id")
                and not job.get("score")
            )
        spec = roster[key] = dict(s, id=key, rate=rate)
        jobs[key]["spec"] = spec
        changes[key] = dict(
            old=old,
            model=model,
            ex=s["ex"],
            before=digest(s),
            after=digest(spec),
            old_lr=s["rate"],
            lr=rate,
        )
    q["prior34"] = prior
    signed["jobs"] = deepcopy(roster)
    signed["scaled"] = q["scale29"]["scaled"] = sorted(scaled)
    validate(q, roster)
    assert len({(s["ex"], s["model"], s["track"]) for s in roster.values()}) == 102
    assert len(changes) == 12 * sum(item["factor"] != 1 for item in choices.values())
    for k, j in original["jobs"].items():
        if k not in prior and k not in changes:
            assert jobs[k] == j
    assert jobs[AR] == original["jobs"][AR]
    return q, app, changes


def validated():
    from sweep34 import replay

    t = rd(RESULT)
    assert t["rule"] == sha(RULE) == PIN and t["validation"] == sha(
        D / "validation.csv"
    )
    assert t["reference"] == sha(D / "reference.csv")
    records, pending, choices = replay()
    assert not pending and len(records) == t["count"] and choices == t["selection"]
    return choices


def freeze():
    import resume29 as r

    choices = validated()
    assert not ROOT.exists() and not (D / "STOP").exists()
    source = rd(C / "contract.json")
    assert sha(C / "application.json") == source["application"]
    assert sha(C / "roster.json") == source["roster"]
    with r.single.locked() as book:
        assert book["scale29"]["contract"] == sha(C / "contract.json")
        assert book["lr34"]["proof"] == sha(RESULT)
        for k in (AR, GEO):
            check_closed(k, book)
        q, app, changes = revise(book, rd(C / "application.json"), choices)
        assert all(not (p / k).exists() for k in changes for p in (PC, r.single.O))
        for k, s in app["jobs"].items():
            if s["ex"] in app["examples"]:
                active(s, app["selection29"], app["examples"][s["ex"]])
        ROOT.mkdir()
        for name, h in source["assets"].items():
            src = (P if name == "injection29.py" else C) / name
            assert sha(src) == h == app["files"][name]
            if src.parent == C:
                (ROOT / name).write_bytes(src.read_bytes())
        for name in ("installed.json", "e09-handoff.json", "station26.py"):
            (ROOT / name).write_bytes((C / name).read_bytes())
        if changes:
            app["selection29"].update(code=commit(), lr34=sha(RESULT))
        dump(APP, app)
        dump(PLAN, app["jobs"])
        dump(ROOT / "previous.json", book)
        dump(ROOT / "changes.json", changes)
        dump(
            SIGN,
            dict(
                at=now(),
                code=commit(),
                policy=PIN,
                selection=sha(RESULT),
                previous=sha(ROOT / "previous.json"),
                source=sha(C / "contract.json"),
                assets=source["assets"],
                changes=sha(ROOT / "changes.json"),
                roster=sha(PLAN),
                application=sha(APP),
            ),
        )
        q["lr34"].update(
            stage="frozen", contract=sha(SIGN), at=now(), n_changed=len(changes)
        )
        book.update(q)
    print(now(), "immutable LR contract", sha(SIGN), len(changes), flush=True)
