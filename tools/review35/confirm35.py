"""Check the first post-FE 200-step checkpoint was continued and subtract already completed FE from the ETA."""

from context import V, sha, rd, now, commit, dump
from resume35 import (
    originals,
    configure,
    signed,
    OUT,
    ROOT,
    PLAN,
    RECORD,
    PC,
    C,
    SIGN,
    DONE,
    MARK,
)
from forecast34 import speed, envelope


def check():
    r = configure()
    assert (
        signed()["operator_stop"]
        and originals(r, C / "pair/verified.json") == rd(RECORD)["jobs"]
    )
    done = rd(DONE)
    assert (
        done["release"] == sha(MARK)
        and done["scored"] == 0
        and len(done["finished"]) == 40
    )
    snap = rd(ROOT / "current.json")
    live = rd(PC / "owners.json")
    slots = live["continuous26"]["slots"]
    assert slots == len(snap["states"]) == 1 and snap["known"] and snap["active"]
    k, j = next(iter(snap["states"].items()))
    start = rd(OUT / "gpu.json")
    state = j["state"]
    assert state["run_id"] == start["run_id"] == live["jobs"][k]["run_id"]
    assert (
        state["config"] == start["config"]
        and start["first"] < start["next"] <= 200 < state["step"]
    )
    assert (
        state["peak_allocated"] > 0
        and state["machine"] == "RTX3060"
        and live["jobs"][k]["stage"] == "training"
    )
    assert k == start["id"] and live["jobs"][k]["owner"] == "pc"
    wave = rd(ROOT / "waves" / ("wave26-" + snap["wave"] + ".json"))
    assert wave["mode"] == "continue" and wave["claims"][k]["digest"] == start["claim"]
    estimate = envelope(
        rd(PLAN),
        live,
        snap["at"],
        rd(PC / "summary.json")["forecast"]["per_update"],
        rd(V / "out/review22/mesh/sizes.json"),
        speed(),
        dict(key=k, state=state),
        fe=0,
    )
    assert estimate["counts"] == dict(ready=90, verified=9, k2=3)
    return dict(
        code=commit(),
        source=sha(__file__),
        recorded_at=now(),
        observed_at=snap["at"],
        contract=sha(SIGN),
        job=k,
        run_id=start["run_id"],
        step=state["step"],
        slots=slots,
        receipt=sha(DONE),
        sealed=done["sealed_at"],
        until_start_s=start["start"] - done["sealed_at"],
        until_first_step_s=start["first_at"] - done["sealed_at"],
        estimate=estimate,
    )


if __name__ == "__main__":
    info = check()
    fp = OUT / "verified-resume.json"
    assert not fp.exists()
    dump(fp, info)
    print(info["step"], info["estimate"]["runnable"])
