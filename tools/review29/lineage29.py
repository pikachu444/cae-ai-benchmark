"""Attach a non-citation flag and future identity to the old E08 evidence without touching its files."""

from context import rd, sha, now, dump, commit
from global29 import D, P, verified
from lane25 import JOBS, O, LEDGER, locked
from prep29 import GPU, validate, MODELS, PAIRS, ARMS, key

G = JOBS["geotransolver"]["id"]
A = JOBS["meshgraphnet_ar"]["id"]
ORDER = key(MODELS[0], *PAIRS[0], ARMS[0])
SUMMARY = D / "lineage.json"


def evidence():
    choice = verified()
    assert (
        choice["decision"] == "adopt"
        and rd(P / "decision.json")["decision"] == "retain"
    )
    signed = rd(D / "global.json")
    assert all(signed[k] == v for k, v in choice.items())
    change = rd(D / "handoff.json")
    assert (
        change["next"] == A
        and change["target"] == "wait_global29"
        and change["preliminary"] == choice
    )
    errors = list(P.glob("issue-*.json"))
    assert len(errors) == 1
    old = rd(errors[0])
    assert '== "after_geo27"' in old["trace"] and old["trace"].strip().endswith(
        "AssertionError"
    )
    assert rd(P / "decision.json")["at"] <= old["at"]
    run = rd(GPU / ORDER / "started.json")
    auth = rd(GPU / ORDER / "authorized.json")
    assert run["manifest"] == auth["hash"] == validate()["entries"][ORDER]
    assert run["session"] == auth["session"] and auth["time"] >= signed["at"]
    assert run["spec"]["updates"] == 800 and run["spec"]["role"] == "pilot"
    previous = O / G
    proof = rd(previous / "verified.json")
    result = rd(previous / "result.json")
    assert proof["config"] == sha(previous / "run.json") and proof["result"] == sha(
        previous / "result.json"
    )
    assert result["checkpoint_sha256"] == sha(previous / "checkpoint.pt") and result[
        "fields_sha256"
    ] == sha(previous / "fields.pt")
    return dict(
        former=G,
        successor="z29-" + G,
        original=sha(previous / "verified.json"),
        decision=sha(D / "global.json"),
        previous_exit=sha(errors[0]),
        held_assignment=A,
        first=ORDER,
        session=run["session"],
        run=run["run_id"],
        started=run["started"],
        authorization=sha(GPU / ORDER / "authorized.json"),
    )


def mark():
    assert not SUMMARY.exists()
    proof = evidence()
    with locked() as q:
        assert (
            q["scale29"]["stage"] == "contrast"
            and q["jobs"][A]["stage"] == "wait_global29"
        )
        item = q["jobs"][G]
        assert (
            item["stage"] == "verified"
            and item["score"]["verified"] == proof["original"]
        )
        assert proof["successor"] not in q["jobs"]
        item.update(
            citation="superseded_global_scale",
            successor=proof["successor"],
            basis=proof["decision"],
        )
    dump(SUMMARY, dict(code=commit(), at=now(), ledger=sha(LEDGER), evidence=proof))


def check():
    assert rd(SUMMARY)["evidence"] == evidence()
    q = rd(LEDGER)
    item = q["jobs"].get(G) or q["prior29"][G]["previous"]
    assert (
        item["citation"] == "superseded_global_scale"
        and item["successor"] == "z29-" + G
    )
    return item["score"]


if __name__ == "__main__":
    import sys

    assert __debug__ and sys.argv[1:] in (["--mark"], ["--check"])
    if sys.argv[1:] == ["--mark"]:
        mark()
    print(check()["convergence"])
