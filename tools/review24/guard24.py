"""STOP the already-submitted four-job kernel. Never mistake a path check for the remote acknowledgement."""

import ast
import json
import time

from extend21 import K, state

from context import V, dump, now, rd, sha
from control7 import PrivateFlag

Q = V / "out/review24"
CHECK = Q / "operator-read.json"
STOP = K / "STOP"


def calls():
    return [
        json.loads(x) for x in (K / "reads.jsonl").read_text().splitlines() if x.strip()
    ]


def operator():
    # The original test credential was ephemeral. The server labels by credential, not by requester.
    # Identify this read by the *exact* server timestamp before accepting any kernel acknowledgement.
    assert not CHECK.exists() and STOP.is_file()
    assert (
        rd(K / "progress.json")["state"] == "queued"
        and not (K / "terminal.json").exists()
    )
    assert not any(r["kind"] == "kernel" for r in calls())
    script = K / "private/probe.py"
    assert sha(script) == rd(K / "attempt.json")["source"]
    assert state(K, time.monotonic() + 120) == "STOP"
    text = script.read_text()
    start = text[text.index("def main9():") :]
    assert start.index("if not allowed(True):") < start.index("subprocess.Popen")
    assert 'return self.stop("operator_stop", step)' in text
    assert "except Exception as error:" in text
    plan = rd(K / "run.json")["config"]["plan"]
    before = dict(
        at=now(),
        operator="Oracle preflight only",
        stop=sha(STOP),
        source=sha(script),
        run=sha(K / "run.json"),
        jobs=[s["id"] for s in sum(plan["slots"], [])],
    )
    with (Q / "preflight.json").open("x") as f:
        json.dump(before, f)
    url, credential = ast.literal_eval(text.splitlines()[0].split("=", 1)[1])
    reply = PrivateFlag(url, credential)._fetch()
    assert reply["state"] == "STOP" and reply["run_id"] == plan["run_id"]
    assert sum(x["issued_unix"] == reply["issued_unix"] for x in calls()) == 1
    dump(
        CHECK,
        dict(**before, issued=reply["issued_unix"], state="STOP", kernel_ack=False),
    )


def proof():
    test = rd(CHECK)
    assert test["run"] == sha(K / "run.json") and test["source"] == sha(
        K / "private/probe.py"
    )
    assert STOP.is_file() and sha(STOP) == test["stop"] and test["state"] == "STOP"
    events = calls()
    real = [
        r
        for r in events
        if r["kind"] == "kernel" and r["issued_unix"] != test["issued"]
    ]
    assert all(x["state"] == "STOP" and not x.get("progress") for x in real)
    assert any(
        x["issued_unix"] == test["issued"] and x["state"] == "STOP" for x in events
    )
    return dict(
        at=now(),
        operator_stop=True,
        kernel_read=len(real),
        state=rd(K / "progress.json")["state"],
        terminal=(K / "terminal.json").exists(),
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--operator-check"]:
        operator()
    print(proof())
