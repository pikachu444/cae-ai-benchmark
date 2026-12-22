"""Prove both E09 jobs are subject to the same permanent pre-launch STOP as E08."""

from pathlib import Path
from guard24 import K, Q, CHECK, proof
from lane25 import LEDGER, O, OUT, PLAN0, locked, check_gate
from context import V, sha, rd, now, dump, commit

ROOT = V / "out/review26"
HERE = Path(__file__).resolve().parent
E09 = tuple(
    sorted(s["id"] for slot in PLAN0["slots"] for s in slot if s["ex"] == "E09")
)


def preconditions(book, receipt, slots, script):
    ids = [s["id"] for slot in slots for s in slot]
    expected = {
        f"r16-p1_dynamic-lite-{m}-E{n}-s41" for m in ("5M", "29M") for n in ("08", "09")
    }
    assert (
        set(ids) == expected
        and ids == receipt["jobs"]
        and len(ids) == len(set(ids)) == 4
    )
    assert len(slots) == 2 and [{s["ex"] for s in slot} for slot in slots] == [
        {"E08"},
        {"E09"},
    ]
    src = script[script.index("def main9():") :]
    assert src.count("subprocess.Popen(") == 1
    assert (
        src.index("if not allowed(True):")
        < src.index("app = lzma.decompress")
        < src.index("subprocess.Popen(")
    )
    assert (
        "for i in range(2):\n            if not allowed(True):\n                return\n            p = subprocess.Popen("
        in src
    )
    assert "if not c.allow(0, force=True):" in src
    assert 'return self.stop("operator_stop", step)' in script
    assert (
        'return self.stop("control_unavailable_" + type(error).__name__, step)'
        in script
    )
    for slot in slots:
        for spec in slot:
            job = book["jobs"][spec["id"]]
            assert job["spec"] == spec
            if spec["ex"] == "E09":
                assert (
                    job["owner"] == "k1-stop"
                    and job["stage"] == "reserved"
                    and not job.get("session")
                )
            else:
                assert job["owner"] == "pc"
    return True


def confirm():
    state = check_gate()
    prior = rd(CHECK)
    assert (
        sha(K / "private/probe.py")
        == prior["source"]
        == rd(K / "attempt.json")["source"]
    )
    assert prior["stop"] == sha(K / "STOP") and (K / "STOP").is_file()
    assert state["operator_stop"] and state["state"] in (
        "queued",
        "running",
        "complete",
        "error",
        "cancelled",
    )
    return state


def transfer():
    path = ROOT / "e09-handoff.json"
    assert not path.exists() and not any(
        (d / k).exists() for k in E09 for d in (O, OUT)
    )
    with locked() as book:
        state = confirm()
        receipt = rd(CHECK)
        preconditions(
            book, receipt, PLAN0["slots"], (K / "private/probe.py").read_text()
        )
        record = dict(
            at=now(),
            commit=commit(),
            source=sha(__file__),
            jobs=E09,
            before=sha(LEDGER),
            proof=state,
            kernel_hash=receipt["source"],
            operator=sha(CHECK),
            stop=receipt["stop"],
            fence="pre-extract and before each worker; unavailable means stop",
        )
        for k in E09:
            book["jobs"][k].update(owner="pc", origin="k1-stop", handoff=record["at"])
        book["handoff26"] = record
    dump(path, dict(**record, after=sha(LEDGER)))
    print(now(), E09, proof())


if __name__ == "__main__":
    assert __debug__
    transfer()
