"""Close the 48 paired pilots before changing any dynamic main. Never change static inputs."""

from copy import deepcopy
from context import rd, rows, sha
from global29 import D, P, RULE, verified, verdict
from prep29 import MODELS, GPU, validate
from routing26 import validate as validate_roster

GEO = "geotransolver"
DYNAMIC = {"p1_dynamic", "p2_collision"}


def final_decisions():
    base = verified()
    assert base["decision"] == "adopt" and base == {
        key: rd(D / "global.json")[key] for key in base
    }
    assert rd(P / "decision.json")["decision"] == "retain"
    marker = rd(D / "complete.json")
    pilots = rows(D / "validation.csv")
    book = validate()
    assert len(pilots) == marker["count"] == 48 and {r["id"] for r in pilots} == set(
        book["entries"]
    )
    assert marker["validation"] == sha(D / "validation.csv")
    receipts = []
    for line in pilots:
        work = GPU / line["id"]
        item = rd(work / "receipt.json")
        assert all(str(item[n]) == v for n, v in line.items())
        assert item["proof"] == sha(work / "verified.json")
        scored = rd(work / "verified.json")
        assert scored["result"] == sha(work / "result.json")
        assert scored["config"] == item["config"] == sha(work / "run.json")
        assert rd(work / "run.json")["manifest"] == book["entries"][line["id"]]
        for n in ["case_pct", "case_mm", "zero", "train_mean", "matched_mean"]:
            assert abs(item[n] - scored["scored"][n]) < 1e-7
        initial = rd(work / "initial.json")
        assert initial["precision"] == "fp32" and all(
            initial[n] == item[n] for n in ("initial", "order", "arm")
        )
        receipts.append(item)
    result = {GEO: base["decision"]}
    for m in MODELS:
        group = [r for r in receipts if r["model"] == m]
        assert len(group) == 8
        choice = verdict(group, m, group[0]["rate"])
        path = D / (m + ".json")
        assert sha(path) == marker["proof"][m]
        assert all(rd(path)[k] == v for k, v in choice.items())
        result[m] = choice["decision"]
    return result


def revision(book, roster, decisions):
    """A physical rerun gets a distinct id. Keys of unstarted work and static K2 never move."""
    assert set(decisions) == set(MODELS) | {GEO} and decisions[GEO] == "adopt"
    assert set(decisions.values()) <= {"adopt", "retain"}
    assert book["scale29"]["stage"] == "contrast" and "prior29" not in book
    validate_roster(book, roster)
    q = deepcopy(book)
    new = deepcopy(roster)
    prior = {}
    adopted = []
    for k, s in roster.items():
        j = q["jobs"][k]
        if s["track"] not in DYNAMIC:
            continue
        if s["ex"] == "E08" and s["model"] == "meshgraphnet_ar":
            assert (
                j["stage"] == "wait_global29"
                and j["owner"] == "pc"
                and not j.get("session")
            )
            j["stage"] = "fit"
            j.pop("reason", None)
        if decisions[s["model"]] != "adopt":
            continue
        if j["stage"] == "verified":
            assert j["owner"] in ("pc", "kaggle-verified")
            new_key = "z29-" + k
            assert new_key not in q["jobs"]
            previous = q["jobs"].pop(k)
            prior[k] = dict(
                previous=previous, successor=new_key, reason="superseded_design_scaling"
            )
            new.pop(k)
            spec = new[new_key] = dict(s, id=new_key)
            j = q["jobs"][new_key] = dict(
                owner="pc",
                spec=spec,
                stage="fit" if s["ex"] == "E08" else "reserved",
                prior=k,
            )
            if previous.get("cost"):
                j["cost"] = previous["cost"]
            k = new_key
        assert j["owner"] == "pc" and j["stage"] in ("fit", "reserved")
        assert not j.get("session") and not j.get("score")
        j["design_scaling"] = "global_z"
        adopted.append(k)
    assert len(adopted) == 12 * list(decisions.values()).count("adopt")
    assert (
        len({(s["track"], s["model"], s["ex"]) for s in new.values()})
        == len(new)
        == 102
    )
    q["prior29"] = prior
    q["scale29"].update(stage="mains", decisions=decisions, scaled=sorted(adopted))
    # The selected radii and scaling are independent. Existing routing uses this flag only for radii.
    q["geo27"]["stage"] = "retained"
    validate_roster(q, new)
    return q, new


def profiles():
    root = D / "calibration"
    mark = rd(root / "verified.json")
    assert sha(RULE) == rd(D / "registered.json")["rule"]
    assert mark["source"] == sha(RULE.parents[1] / "tools/review29/profile29.py")
    profiles = {}
    for ex, digest in mark["profiles"].items():
        path = root / (ex + ".json")
        assert digest == sha(path)
        r = rd(path)
        assert r["ex"] == ex and len(r["train_ids"]) == r["n"]
        profiles[ex] = r
    assert len(profiles) == 12
    return profiles
