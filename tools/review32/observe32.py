"""Read existing receipts and publish an independent handoff check. No dispatch interface."""

import os, sys, time, fcntl
from pathlib import Path
from context import V, record, sha, rows, rd, dump, now
from method29 import active

OUT = V / "out"
D = OUT / "review32"
L = OUT / "review25"
P = OUT / "review29"
C = P / "continuation"
KEY = "z29-r16-p1_dynamic-geotransolver-E08-s41"
NOTE = OUT / "status00-!000000000000032.md"


def evidence(live, job, started, spec):
    if job["owner"] != "pc" or job.get("design_scaling") != "global_z":
        raise ValueError("wrong owner or method")
    if live["key"] != KEY or live.get("job") != started or live.get("stop"):
        raise ValueError("different launch")
    if not (
        started["spec"] == spec == job["spec"]
        and spec["id"] == KEY
        and spec["rate"] == 5e-5
        and started["machine"] == "RTX3060"
    ):
        raise ValueError("protocol")
    for k in ["session", "manifest", "run_id"]:
        if not started.get(k) or started[k] != job.get(k):
            raise ValueError(k)
    state = live.get("state") or {}
    if not state.get("step"):
        return None
    if (
        state["run_id"] != started["run_id"]
        or not 0 < state["step"] <= 8000
        or state["stage"] not in ("training", "validating", "complete", "validation")
    ):
        raise ValueError("unexpected state")
    return dict(
        key=KEY,
        run_id=started["run_id"],
        session=started["session"],
        step=state["step"],
        stage=state["stage"],
        commit=started["commit"],
        manifest=started["manifest"],
        at=live["at"],
    )


def inspect():
    if list(P.glob("issue-*.json")):
        raise ValueError("pilot or handoff incident")
    if not (P / "complete.json").exists():
        return None
    pilot = rd(P / "complete.json")
    if (
        pilot["count"] != 48
        or pilot["validation"] != sha(P / "validation.csv")
        or len({r["id"] for r in rows(P / "validation.csv")}) != 48
    ):
        raise ValueError("pilots")
    live = rd(L / "pc.json")
    if live["key"] != KEY or not (L / KEY / "started.json").exists():
        return None
    book = rd(L / "owners.json")
    signed = rd(C / "contract.json")
    assert book["scale29"]["contract"] == sha(C / "contract.json")
    for k, f in [("roster", "roster.json"), ("application", "application.json")]:
        assert signed[k] == sha(C / f)
    spec = rd(C / "roster.json")[KEY]
    job = book["jobs"][KEY]
    started = rd(L / KEY / "started.json")
    manifest = L / KEY / "manifest.json"
    cfg = rd(manifest)
    assert (
        cfg["pc_owner"] == KEY
        and cfg["session"] == started["session"]
        and cfg["commit"] == started["commit"]
    )
    assert sha(manifest) == started["manifest"] and cfg["selection29"]["pilot"] == sha(
        P / "complete.json"
    )
    assert active(spec, cfg["selection29"], cfg["examples"]["E08"])
    return evidence(live, job, started, spec)


def publish(text):
    tmp = NOTE.with_suffix(".partial")
    tmp.write_text("### 48건 이후 노트북 E08 자동 전환 확인\n" + text + "\n")
    os.replace(tmp, NOTE)


def monitor():
    root = D / "handoff"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "observer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / "run.json").exists():
            record(root, dict(key=KEY, period_s=10))
        while not (root / "confirmed.json").exists() and not (D / "STOP").exists():
            try:
                result = inspect()
                if result:
                    dump(root / "confirmed.json", result)
                    publish(
                        f"새 GeoTransolver E08 실행 {result['run_id']}의 {result['step']}/8000회 진행을 확인했다. 전역 표준화와 장부·세션·매니페스트를 대조했다."
                    )
                    return
                mark = P / "complete.json"
                if mark.exists() and time.time() - mark.stat().st_mtime > 600:
                    raise RuntimeError("no first update within ten minutes")
            except Exception as exc:
                msg = dict(at=now(), error=type(exc).__name__, reason=str(exc)[:160])
                if not (root / "attention.json").exists():
                    dump(root / "attention.json", msg)
                    publish(
                        "전환 증거가 불완전해 우선 점검이 필요하다. 기존 실행에는 개입하지 않았다."
                    )
                    print(msg, flush=True)
            time.sleep(10)


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] == ["--observe"]
    monitor()
