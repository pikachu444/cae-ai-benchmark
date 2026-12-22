"""Exclusive private phone wave. Only the existing K1 and this one-shot K2 are permitted."""

from context import V, rd, sha, now
from protocol7 import json_sha
from lane25 import LEDGER
from ownership26 import ROOT, confirm, K
from rules25 import room
from routing26 import validate
from audit27 import WATCH

D = V / "out/review28"
NAME = "cae-v16-r28-phone"
R = K.parent
F = R / NAME
ROSTER = ROOT / "roster.json"
MODELS = ("lite-29M", "lite-5M", "transolver")
PRIOR = (
    R,
    R.parent / "review9",
    V / "out/review16/decision",
    V / "out/review19",
    V / "out/review21",
    V / "out/review25",
    ROOT,
    D,
    F,
)


def ids(specs):
    return sorted(s["id"] for s in specs)


def eligible(q, approved):
    jobs = validate(q, approved)
    assert set(WATCH) == set(q["audit27_suspects"])
    assert q["mesh27"]["table"] == sha(V / "docs/MESH27.md")
    banned = set(WATCH) | {"geotransolver"} | set(q.get("model_hold", {}))
    banned.update(
        v["spec"]["model"]
        for v in jobs.values()
        if v["stage"] in ("investigate", "quarantined", "failed")
    )
    tasks = []
    for k, v in jobs.items():
        s = v["spec"]
        if s["track"] != "p2_phone" or s["model"] not in MODELS:
            continue
        assert s["ex"] == "09" and s["model"] not in banned and v["owner"] == "pc"
        assert v["stage"] == "reserved" and not v.get("session") and not v.get("score")
        sibling = [
            x
            for x in jobs.values()
            if x["spec"]["ex"] == "E08" and x["spec"]["model"] == s["model"]
        ]
        assert len(sibling) == 1 and sibling[0]["stage"] == "verified"
        assert float(sibling[0]["score"]["case_pct"]) < float(
            sibling[0]["score"]["matched_mean"]
        )
        tasks.append(s)
    assert len(tasks) == len(MODELS) and {s["model"] for s in tasks} == set(MODELS)
    return tasks


def capacity(budget, caps, seconds):
    if (
        len(caps) > 1
        or set(caps) - {K.name}
        or not 3600 <= seconds <= 42000
        or seconds > room(budget, caps)
    ):
        raise ValueError("not enough unreserved wall time or active slots")
    return room(budget, caps) - seconds


def reserve(q, approved, plan):
    assert not q.get("secondary28")
    specs = sum(plan["slots"], [])
    assert sorted(eligible(q, approved), key=lambda x: x["id"]) == sorted(
        specs, key=lambda x: x["id"]
    )
    assert len(plan["slots"]) == 2 and all(plan["slots"])
    key = json_sha(plan)
    q["secondary28"] = dict(
        ids=ids(specs), reservation=key, run_id=plan["run_id"], wave=NAME, at=now()
    )
    for k in ids(specs):
        q["jobs"][k].update(owner="k2", stage="reserved_k2", k2_session=plan["run_id"])
    authorize(q, approved, plan)
    return key


def authorize(q, approved, plan):
    proof = q["secondary28"]
    specs = sum(plan["slots"], [])
    assert proof["ids"] == ids(specs) and proof["reservation"] == json_sha(plan)
    assert proof["wave"] == NAME and proof["run_id"] == plan["run_id"]
    assert set(proof["ids"]) == {k for k, v in q["jobs"].items() if v["owner"] == "k2"}
    assert len(specs) == len(MODELS) and {s["model"] for s in specs} == set(MODELS)
    for s in specs:
        k = s["id"]
        v = q["jobs"][k]
        assert (
            v["spec"] == s == approved[k]
            and s["ex"] == "09"
            and s["track"] == "p2_phone"
        )
        assert s["model"] not in set(q.get("model_hold", {})) | set(
            q["audit27_suspects"]
        ) | {"geotransolver"}
        assert (
            v["stage"] in ("queued", "kaggle", "reserved_k2")
            and v["k2_session"] == plan["run_id"]
        )
        assert not v.get("score") and not v.get("session")
    return True


def no_conflict(plan):
    assert __debug__ and not any((p / "STOP").exists() for p in PRIOR)
    assert (K / "STOP").is_file() and sha(ROSTER) == rd(ROOT / "armed.json")[
        "roster"
    ] == plan["signed_roster"]
    for k in ids(sum(plan["slots"], [])):
        assert not any(
            (p / k).exists()
            for p in (ROOT / "claims", V / "out/review21", V / "out/review25")
        )
    return authorize(rd(LEDGER), rd(ROSTER), plan)


def allowed(plan):
    try:
        return no_conflict(plan) and (F / "attempt.json").exists()
    except Exception:
        return False


def local_sessions(specs):
    check = confirm()
    caps = {}
    for parent in (R, R.parent / "review9"):
        for a in parent.glob("cae-*/attempt.json"):
            path = a.parent
            if path == F:
                raise RuntimeError("one-shot ledger exists")
            prior = rd(path / "run.json")["config"]
            if not (path / "terminal.json").exists():
                assert path == K and not check["terminal"]
                caps[path.name] = prior["seconds"]
            assert not set(ids(specs)) & {
                s["id"]
                for s in sum(prior["plan"].get("slots", []), [])
                if isinstance(s, dict) and "id" in s
            }
    return caps
