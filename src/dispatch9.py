"""One private session, one committed 63-run assignment and the single post-selection E03 FIG control."""

from context import V, C, rd, sha, dump, now, rows, table
from operator9 import ROOT, AR, submit
from operator8 import CPU, ROOT as old
from meter8 import LITE, PHYSICS
from protocol7 import json_sha
from plan9 import slots, choose, control
from pathlib import Path
import sys, secrets, io, base64, zipfile, lzma, hashlib, statistics, math, json, traceback
import physics_bundle8, dataset9

NAME = "cae-p1-search-rest-v9"
POL = V / "conf/decision_v9.json"
STATUS = V / "out/status00-!9a.md"


def assignment():
    speeds = {}
    for p in (old / LITE, old / PHYSICS, ROOT / AR):
        for r in rows(p / "timing.csv"):
            speeds[r["model"], r["example"]] = float(r["median_s"])
    return slots(rd(POL), speeds, rd(ROOT / AR / "priority.json")["last"])


def report(folder, plan, state):
    try:
        latest = {}
        if (folder / "reads.jsonl").exists():
            for row in (folder / "reads.jsonl").read_text().splitlines()[-400:]:
                counts = json.loads(row).get("progress")
                if counts:
                    for c in counts:
                        latest[c[0]] = c[1:]
        text = []
        done = 6 if (ROOT / "carry/verified.json").exists() else 5
        for i, slot in enumerate(plan["slots"]):
            if i not in latest:
                continue
            k, j = latest[i]
            done += max(0, min(k, len(slot)) - plan["offset"])
            trial = slot[k]["id"] if k < len(slot) else "탐색 배정분 종료"
            if i == 0 and k == len(slot) and j > 0:
                trial = "FIG 원 범위 대조"
            text.append(f"T4 {i}번 {trial} ({j}/800)")
        info = dict(at=now(), state=state, workers=latest, reported=done)
        dump(folder / "progress.json", info)
        STATUS.write_text(
            f"- Kaggle {state}. 검증 종료 보고 누계 {done}/63. 이전 실행의 결과를 포함하며 신규 결과는 회수 검산 전입니다. "
            + ", ".join(text)
            + ". 본실행은 차단 상태입니다."
        )
    except Exception as e:
        print("status unavailable", type(e).__name__, flush=True)


def bundle():
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        physics_bundle8.add_physics(z)
        z.write(
            C / "comparison/work/src632/src/crashbench/data/schema.py",
            "src/crashbench/data/schema.py",
        )
        for pkg in ("crashbench", "crashbench/data"):
            z.writestr("src/" + pkg + "/__init__.py", "")
        for path in sorted((V / "src/armadillo").glob("*.py")):
            z.write(path, str(path.relative_to(V)))
        for name in (
            "conf/armadillo.json",
            "src/plan9.py",
            "src/heartbeat9.py",
            "src/protocol7.py",
            "src/control7.py",
            "src/worker9.py",
            "src/pilot9.py",
            "src/ar9.py",
            "src/nemo8/autoregressive.py",
        ):
            z.write(V / name, name)
    data = out.getvalue()
    return hashlib.sha256(data).hexdigest(), base64.b64encode(
        lzma.compress(data)
    ).decode()


def verify():
    folder = ROOT / NAME
    receipt = rd(folder / "run.json")
    plan = receipt["config"]["plan"]
    policy = receipt["config"]["policy"]
    dest = folder / "received"
    m = rd(folder / "remote.json")
    assert m["is_private"] and m["enable_gpu"] and "T4" in m["machine_shape"]
    assert (
        rd(folder / "closed.json")["restored"]
        and rd(folder / "terminal.json")["state"] == "complete"
    )
    complete = rd(dest / "complete.json")
    assert (
        complete["commit"] == receipt["code"] and complete["run_id"] == plan["run_id"]
    )
    assert rd(dest / "identity.json")["session"] == complete["session"]
    actual = rd(ROOT / "carry/verified.json")

    def one(spec, i):
        entry = rd(dest / (spec["id"] + ".json"))
        assert entry["spec"] == spec and entry["updates"] == entry["samples"] == 800
        assert entry["slot"] == i and entry["config_sha256"] == json_sha([plan, spec])
        for k in ("session", "run_id", "commit"):
            assert entry[k] == complete[k]
        meta = rd(ROOT / "prepared" / (spec["ex"] + ".json"))
        assert [r["id"] for r in entry["validation"]] == meta["val"]
        n = meta["horizon"] // (4 if spec["model"] == "meshgraphnet_ar" else 1)
        assert all(r["frames"] == n for r in entry["validation"])
        for k1, k2 in (("relative_pct", "rel_pct"), ("rmse_mm", "rmse_mm")):
            assert math.isclose(
                entry[k1],
                statistics.mean(r[k2] for r in entry["validation"]),
                rel_tol=1e-12,
            )
        label_count = (
            n if spec["model"] in ("meshgraphnet", "transolver", "figconvunet") else 1
        )
        assert entry["supervised_times"] == 800 * label_count
        return entry

    for i, slot in enumerate(plan["slots"]):
        assert rd(dest / ("gpu%d" % i) / "complete.json")["updates"] == 800 * (
            len(slot) - 3 + int(i == 0)
        )
        actual.extend(one(spec, i) for spec in slot[3:])
    assert len(actual) == 63
    result = choose(policy, actual)
    assert json.loads(json.dumps({"figconvunet": result["figconvunet"]})) == rd(
        dest / "selection.json"
    )
    orig = one(control(result), 0)
    assert orig["started"] >= max(x["ended"] for x in actual)
    dump(
        folder / "verified.json",
        dict(
            at=now(),
            artifact=sha(dest / "selection.json"),
            selected=result,
            control=orig,
            main_released=False,
        ),
    )
    table(
        folder / "validation.csv",
        [
            dict(
                **x["spec"],
                **{
                    k: x[k]
                    for k in (
                        "samples",
                        "supervised_times",
                        "relative_pct",
                        "rmse_mm",
                        "peak_mib",
                        "seconds",
                        "validation_s",
                        "session",
                        "config_sha256",
                    )
                },
            )
            for x in actual + [orig]
        ],
    )
    msg = " · ".join(f"{n} {d['rate']:.2g}" for n, d in result.items())
    STATUS.write_text(
        "- LR 검증 63/63 및 E03 FIG 원 범위 대조 1건 별도 검산 완료. "
        + msg
        + ". 리더 확인 전 본학습 차단."
    )
    print(STATUS.read_text(), flush=True)


def launch():
    policy = rd(POL)
    q, estimate = assignment()
    digest, archive = bundle()
    proof = rd(old / CPU / "verified.json")
    assert rd(ROOT / "bundle/confirmed.json")["receipt"] == sha(
        ROOT / "bundle/receipt.json"
    )
    plan = dict(
        stage="lr",
        run_id=secrets.token_hex(18),
        version=1,
        stop_every=10,
        wall_seconds=23200,
        zip_sha256=digest,
        slots=q,
        offset=3,
        source_ar_sha=rd(ROOT / "carry/run.json")["config"]["source"],
        expected_s=estimate,
        batch=1,
        n=800,
        policy_sha=sha(POL),
        offline=physics_bundle8.confirm(),
        data=dataset9.verify(),
        control="FIG E03 only at selected LR",
        proof_sha=sha(old / CPU / "verified.json"),
    )
    script = (
        (V / "src/heartbeat9.py").read_text()
        + "\n"
        + (V / "src/runtime8.py").read_text()
        + f"\nPROOF={proof!r}\nARCHIVE={archive!r}\n"
        + (V / "src/kernel9.py").read_text()
    )
    print(now(), len(script), estimate, flush=True)
    submit(
        NAME,
        plan,
        policy,
        script,
        24000,
        data_sources=[plan["offline"]["ref"], plan["data"]["ref"]],
    )
    verify()


if __name__ == "__main__":
    if sys.argv[1:] == ["launch"]:
        try:
            launch()
        except BaseException:
            STATUS.write_text(
                "- LR 탐색의 실행 또는 회수 검산을 확인해야 합니다. 자동 재제출과 본학습은 차단했습니다."
            )
            raise
    elif sys.argv[1:] == ["verify"]:
        verify()
    else:
        print(assignment()[1], len(bundle()[1]))
