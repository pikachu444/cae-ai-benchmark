"""Separate a closed 200-step equipment probe from the unstarted E08 main reservation."""

import json
import subprocess
import sys
from context import rd, sha, now, commit, dump
from lane25 import JOBS, LEDGER, locked, OUT, O, remote
from global29 import D, P

AR = JOBS["meshgraphnet_ar"]["id"]
PROBE = "probe25-" + AR
FIELDS = ("session", "manifest", "start", "run_id", "started", "free")


def separate(job, witness, remote_empty):
    assert remote_empty and job["stage"] == "after_geo27" and job["owner"] == "pc"
    assert not job.get("score") and not job.get("closed_probe")
    assert (
        witness["key"] == PROBE
        and witness["stage"] == "measured"
        and witness["steps"] == 200
    )
    assert all(
        witness[k] == job[k] for k in ("session", "manifest", "run_id", "started")
    )
    updated = dict(job)
    prior = {name: updated.pop(name) for name in FIELDS}
    updated["closed_probe"] = dict(**prior, proof=witness)
    return updated


def check():
    root = OUT / PROBE
    local = rd(LEDGER)["jobs"][AR]
    assert rd(P / "before.json")["prior"]["session"] == local["session"]
    assert rd(root / "cost.json") == local["cost"]
    assert not (O / AR).exists() and not (OUT / AR).exists()
    run = rd(root / "run.json")
    cfg = rd(root / "manifest.json")
    out = rd(root / "result.json")
    state = rd(root / "state.json")
    assert cfg["pc_owner"] == PROBE and run == rd(root / "started.json")
    assert cfg["jobs"][PROBE] == run["spec"] == local["spec"] == out["spec"]
    assert out["config_sha256"] == state["config"] == sha(root / "run.json")
    assert state["result_sha256"] == sha(root / "result.json")
    assert run["manifest"] == sha(root / "manifest.json")
    assert run["session"] == cfg["session"] == out["session"]
    assert run["run_id"] == state["run_id"] == out["run_id"]
    assert state["step"] == out["updates"] == 200

    def status(key):
        return json.loads(
            subprocess.check_output(remote("status", run["manifest"], key), timeout=35)
        )

    probe = status(PROBE)
    assert (
        probe["job"] == run
        and probe["state"]["result_sha256"] == state["result_sha256"]
    )
    main = status(AR)
    empty = not main["exists"] and not main["stop"] and "job" not in main
    witness = dict(
        key=PROBE,
        steps=state["step"],
        stage=state["stage"],
        result=state["result_sha256"],
        config=state["config"],
        **{k: run[k] for k in ("started", "session", "run_id", "manifest")},
    )
    updated = separate(local, witness, empty)
    return local, updated


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--check"], ["--apply"])
    local, updated = check()
    if sys.argv[1:] == ["--apply"]:
        with locked() as q:
            assert q["jobs"][AR] == local and q["geo27"]["stage"] == "blocked"
            assert not (D / "handoff.json").exists()
            q["jobs"][AR] = updated
        dump(
            D / "probe-separated.json",
            dict(at=now(), code=commit(), old=local, new=updated, ledger=sha(LEDGER)),
        )
    print(PROBE, "closed 200. main free", updated["stage"])
