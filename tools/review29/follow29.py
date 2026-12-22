"""One-way handoff after the six paired arms per seed. Never alter a live training session."""

import os, sys, subprocess as sp, time, json, fcntl, traceback
from context import V, rd, sha, dump, rows, table, now, commit
import series27 as lane
from prep29 import (
    RULE,
    D,
    GPU,
    MODELS,
    PAIRS,
    ARMS,
    WORKER,
    generated,
    send,
    validate,
    key,
)
from global29 import P, verified, verdict
from lane25 import JOBS, LEDGER, locked, O, SSH
from pair25 import baselines

AR = JOBS["meshgraphnet_ar"]["id"]
CHECK = D / "installed.json"
HANDOFF = D / "handoff.json"


def remote(action, k, *args):
    return SSH + [" ".join([WORKER, action, sha(GPU / k / "manifest.json"), k, *args])]


def matched(items):
    """Return the precommitted result for the eight global arms; the final radius arm still runs."""
    assert len(items) in (11, 12)
    g = [r for r in items if r["arm"] in ARMS]
    assert len(g) == 8
    for row in g:
        work = P / "gpu" / row["id"]
        assert sha(work / "verified.json") == row["proof"]
        assert all(str(rd(work / "receipt.json")[k]) == v for k, v in row.items())
        assert (
            float(row["case_pct"]) == rd(work / "verified.json")["scored"]["case_pct"]
        )
        assert rd(work / "initial.json")["precision"] == "fp32"
    return verdict(g, "geotransolver", 5e-5)


def install():
    book = validate()
    assert not CHECK.exists() and not (D / "send-began.json").exists()
    assert len(rd(D / "dry/verified.json")["cases"]) == 24
    files = [D / n for n in generated()] + sorted(D.glob("approved29-*.json"))
    assert len(files) == 52
    dump(
        D / "send-began.json",
        dict(at=now(), code=commit(), signed=sha(D / "prepared.json")),
    )
    send(files)
    # Stateless status calls, no model import and no GPU context.
    for k in (next(iter(book["entries"])), list(book["entries"])[-1]):
        s = json.loads(sp.check_output(remote("status", k), timeout=55))
        assert not s["exists"] and not s["stop"]
    dump(
        CHECK,
        dict(
            at=now(), code=commit(), book=sha(D / "prepared.json"), script=sha(__file__)
        ),
    )


def protect(preliminary):
    if preliminary["decision"] != "adopt":
        return False
    with locked() as q:
        r = q["jobs"][AR]
        assert (
            r["stage"] == "after_geo27" and r["owner"] == "pc" and not r.get("session")
        )
        assert q["geo27"]["stage"] == "blocked"
        assert not (O / AR).exists()
        # Revoke the old controller's *next* assignment only. Its running twelfth arm is untouched.
        r.update(
            stage="wait_global29", reason="handoff before AR, after final radius arm"
        )
        q["scale29"] = dict(
            stage="scheduled",
            at=now(),
            approvals=sha(D / "prepared.json"),
            rule=sha(RULE),
        )
        # This hold applies to dynamics only. Pair and continuity require the AR
        # result first, so their eligibility cannot be reached while AR is held.
        q["scale29"]["dynamic_only"] = list(MODELS) + ["geotransolver"]
    dump(
        HANDOFF,
        dict(
            at=now(),
            preliminary=preliminary,
            ledger=sha(LEDGER),
            prior="after_geo27",
            target="wait_global29",
            next=AR,
        ),
    )
    return True


def collect(k):
    folder = GPU / k
    cfg = rd(folder / "manifest.json")
    start = rd(folder / "started.json")
    assert start["session"] == cfg["session"]
    if not (folder / "verified.json").exists():
        lane.fetch(k)
        assert rd(folder / "run.json") == start
        sp.run(
            [
                os.environ["TORCHPY"],
                "-Bu",
                str(D / "verify29.py"),
                str(folder),
                str(folder / "manifest.json"),
                cfg["session"],
            ],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                PYTHONPATH=str(V / "tools/review16") + ":" + os.environ["TORCHPATH"],
            ),
            cwd=V,
            check=True,
        )
    r = rd(folder / "result.json")
    init = rd(folder / "initial.json")
    proof = rd(folder / "verified.json")
    assert (
        sha(folder / "result.json") == proof["result"]
        and sha(folder / "run.json") == proof["config"]
    )
    spec = cfg["jobs"][k]
    assert spec == r["spec"] and r["updates"] == 800 and r["machine"] == "RTX3060"
    exp = cfg["experiment"]
    assert (
        init["order"] == exp["order"]
        and init["arm"] == exp["arm"]
        and init["precision"] == "fp32"
    )
    score = proof["scored"]
    cases = [a["id"] for a in r["validation"]]
    refs = baselines(spec["ex"], cases)
    assert all(abs(refs[n] - score[n]) < 1e-7 for n in refs)
    result = dict(
        **spec,
        machine=r["machine"],
        arm=exp["arm"],
        initial=init["initial"],
        order=init["order"],
        cases=",".join(cases),
        case_pct=score["case_pct"],
        case_mm=score["case_mm"],
        **refs,
        seconds=r["seconds"],
        wall_s=r["ended"] - r["started"],
        proof=sha(folder / "verified.json"),
        run_id=r["run_id"],
        session=r["session"],
        config=proof["config"],
        source=start["launcher"],
    )
    dump(folder / "receipt.json", result)
    return result


def run_followup():
    # Use the very same execution and recovery routines, with isolated directories in this process.
    book = validate()
    assert rd(CHECK)["book"] == sha(D / "prepared.json")
    assert rd(D / "global.json")["decision"] == "adopt" and not (D / "STOP").exists()
    guard = (O / "pc-single.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX)
    assert rd(LEDGER)["jobs"][AR]["stage"] == "wait_global29" and not (O / AR).exists()
    assert (P / "decision.json").exists()
    assert all(not (D / n).exists() for n in ("complete.json", "STOP"))

    def preflight(seed):
        q = rd(LEDGER)
        assert (
            q["scale29"]["stage"] == "contrast"
            and q["jobs"][AR]["stage"] == "wait_global29"
        )
        assert q["scale29"]["approvals"] == sha(D / "prepared.json")
        assert all(not (p / "STOP").exists() for p in (P, D))
        assert sha(RULE) == book["rule"] and seed in (41, 42)

    lane.GPU, lane.D, lane.remote, lane.collect, lane.preflight = (
        GPU,
        D,
        remote,
        collect,
        preflight,
    )
    all_rows = []
    for m in MODELS:
        group = []
        for e, seed in PAIRS:
            for arm in ARMS:
                k = key(m, e, seed, arm)
                assert sha(GPU / k / "manifest.json") == book["entries"][k]
                row = lane.execute(k, seed)
                group.append(row)
                all_rows.append(row)
                table(D / "validation.csv", all_rows)
                print(
                    now(),
                    k,
                    "verified",
                    row["case_pct"],
                    row["zero"],
                    row["train_mean"],
                    row["matched_mean"],
                    flush=True,
                )
        tag = verdict(group, m, group[0]["rate"])
        dump(
            D / (m + ".json"), dict(**tag, at=now(), proof=[r["proof"] for r in group])
        )
    assert len(all_rows) == 48
    dump(
        D / "complete.json",
        dict(
            at=now(),
            count=48,
            validation=sha(D / "validation.csv"),
            proof={m: sha(D / (m + ".json")) for m in MODELS},
        ),
    )


def monitor():
    assert __debug__ and sha(RULE) == rd(D / "registered.json")["rule"]
    token = (D / "decision.lock").open("a")
    fcntl.flock(token, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert rd(CHECK)["book"] == sha(D / "prepared.json")
    while len(rows(P / "validation.csv")) < 11:
        if (D / "STOP").exists():
            return
        if list(P.glob("issue-*.json")):
            raise RuntimeError("radius series needs reconciliation")
        time.sleep(4)
    g = matched(rows(P / "validation.csv"))
    if not HANDOFF.exists():
        protect(g)
    print(now(), "four paired comparisons", g, flush=True)
    while not (P / "decision.json").exists():
        if (D / "STOP").exists():
            return
        if list(P.glob("issue-*.json")):
            raise RuntimeError("final radius arm incomplete")
        time.sleep(2)
    result = verified()
    assert g == result
    dump(
        D / "global.json",
        dict(
            **result,
            at=now(),
            registered=sha(D / "registered.json"),
            scores=sha(P / "validation.csv"),
            code=commit(),
        ),
    )
    if result["decision"] == "adopt":
        assert HANDOFF.exists()
        with locked() as q:
            q["scale29"]["stage"] = "contrast"
            q["geo27"]["stage"] = "pending_global29"
        run_followup()
    else:
        assert not HANDOFF.exists()
        print(now(), "retain. Existing AR launch remains with series27", flush=True)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--install"]:
        install()
    elif sys.argv[1:] == ["--monitor"]:
        try:
            monitor()
        except BaseException:
            dump(
                D / ("issue-" + str(time.time_ns()) + ".json"),
                dict(at=now(), trace=traceback.format_exc()),
            )
            raise
    else:
        raise ValueError("operation")
