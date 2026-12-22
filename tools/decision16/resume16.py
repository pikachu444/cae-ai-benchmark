"""Continue the fixed LR grid only after verified completion of its missing portion."""

import os
import subprocess
import sys
import time
from statistics import mean

from admission import batches, code, install
from compare import DIR, POLICY, B, historical
from continue16 import update_table
from decide import EDGE, REST, candidates, decision, expansion_jobs, first_waves
from gate16 import EX, NEMO, D, R
from plan16 import bundle
from queue16 import active, run_one, status

from context import V, dump, now, rd, record, sha, table


def replay(stage):
    return subprocess.Popen(
        [os.environ["TORCHPY"], "-Bu", str(DIR / "replay_grid.py"), stage],
        env=dict(
            os.environ,
            PYTHONPATH=str(V / "tools/review16") + os.pathsep + os.environ["TORCHPATH"],
            CUDA_VISIBLE_DEVICES="",
        ),
        cwd=V,
    )


def wait_for_rest():
    while not (R / REST / "verified.json").exists():
        active()
        if (B / "remainder-issue.json").exists():
            raise RuntimeError("Review closed remainder before any further submission")
        time.sleep(5)
    active()
    assert len(first_waves()) == 3


def finish():
    full = decision()
    chosen = rd(B / "released.json")
    assert chosen["jobs"] == batches(full)
    pending = set(chosen["deferred"])
    for m, r in full.items():
        if m in pending:
            assert not chosen["selection"][m]["b"] and not r["b"]
        else:
            assert r == chosen["selection"][m]
    dump(
        B / "paired.json",
        dict(
            **{**chosen, "selection": full},
            verified=now(),
            released_sha=sha(B / "released.json"),
        ),
    )
    update_table(full)


def mark():
    selected, grid, index = candidates(True)
    dump(B / "selected.json", dict(at=now(), rates=selected, policy=sha(POLICY)))
    table(
        B / "grid.csv",
        [
            dict(
                model=m, rate=lr, **v, avg=mean(v.values()), selected=selected[m] == lr
            )
            for m in NEMO
            for lr, v in sorted(grid[m].items())
        ],
    )
    geo = "geotransolver"
    history = historical()
    native = replay("geo")
    if replay("final").wait():
        raise RuntimeError("Inspect paired replay")
    failed_b = any(
        grid[geo][selected[geo]][e]
        >= rd(D / "baselines" / e / "verified.json")["scores"]["matched_mean"]
        for e in ("E07", "E10")
    )
    delayed = []
    if (
        failed_b
        and all((geo, selected[geo], e) in history for e in EX)
        and native.poll() is None
    ):
        delayed.append(geo)
    elif native.wait():
        raise RuntimeError("Inspect Geo replay")
    outcomes = decision(delayed)
    groups = batches(outcomes)
    count = sum(len(q["jobs"]) for q in groups)
    dump(
        B / "released.json",
        dict(
            at=now(),
            policy=sha(POLICY),
            selection=outcomes,
            basis={
                k: sha(R / k / "verified.json")
                for k in first_waves() + [EDGE]
                if (R / k / "verified.json").exists()
            },
            count=count,
            held=102 - count,
            jobs=groups,
            deferred=delayed,
        ),
    )
    update_table(outcomes)
    return native, groups


def main():
    assert __debug__ and sys.argv[1:] == ["resume"]
    check = rd(B / "tested_resume.json")
    assert check["pass"] and check["code"] == code()
    assert rd(D / "tests.json")["zip_sha256"] == bundle()[0]
    record(
        B / "resume",
        dict(revision=code(), tests=sha(B / "tested_resume.json"), policy=sha(POLICY)),
    )
    wait_for_rest()
    install()
    selected, _, _ = candidates(False)
    jobs = expansion_jobs()
    dump(
        B / "first.json",
        dict(at=now(), rates=selected, extension=jobs, policy=sha(POLICY)),
    )
    native_first = replay("first")
    if jobs:
        run_one(EDGE)
    status("16b", "matching_historical_frames")
    if native_first.wait():
        raise RuntimeError("Inspect first replay")
    native, groups = mark()
    if not rd(B / "released.json")["deferred"]:
        finish()
    for group in groups:
        run_one(group["wave"])
        if native.poll() == 0 and not (B / "paired.json").exists():
            finish()
    if native.wait():
        raise RuntimeError("Inspect the rejected model's diagnostic")
    if not (B / "paired.json").exists():
        finish()
    count = rd(B / "released.json")["count"]
    status("v16b", "released_work_complete", count=count, held=102 - count)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        dump(
            B / "resume-issue.json",
            dict(at=now(), kind=type(error).__name__, note="No automatic retry."),
        )
        raise
