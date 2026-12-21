"""Gate a single private two-GPU extension; retain all pilot receipts before opening main."""

from context import V, rd, sha, rows, table, dump, now
import io, zipfile, base64, lzma, hashlib, secrets, statistics, json, math, sys
from grid10 import candidates, assign, select, second
from protocol7 import json_sha, require_authorized
from operator10 import ROOT, submit
from operator8 import CPU, ROOT as R8
import physics_bundle8, dataset9, dispatch9

CONF = V / "conf/decision_v10.json"
PRIOR = V / "out/review9/cae-p1-search-rest-v9"
NAME = "cae-p1-expand-v10"
F = ROOT / NAME
PROOF = R8 / CPU / "verified.json"
STATUS = V / "out/status00-!09v10.md"


def report(folder, plan, state):
    progress = {}
    path = folder / "reads.jsonl"
    if path.exists():
        for line in path.read_text().splitlines()[-60:]:
            for i, k, j in json.loads(line).get("progress") or []:
                progress[i] = [k, j]
    dump(folder / "progress.json", dict(at=now(), state=state, workers=progress))
    if plan["stage"] == "lr":
        note = []
        for i, (k, j) in progress.items():
            q = plan["slots"][i]
            label = q[k]["id"] if k < len(q) else "기본 확장 종료 또는 추가 탐색"
            note.append(f"T4 {i} {label} {j}/800")
        STATUS.write_text(
            f"### 10차 학습률 확장 · {state}\n- 기존 63건 보존. 신규 30건 후 끝값에 한해 한 단계 더 확인합니다. "
            + ", ".join(note)
            + "\n- 종료 보고 "
            + str(sum(v[0] for v in progress.values()))
            + "건. 수치 회수 후 검산합니다. 검산 통과 후 본실행 102건 승인됨. 아래 9차 보류 표시는 이전 기록입니다.\n"
        )


def scope():
    assert (
        sha(PRIOR / "validation.csv")
        == "17d8a04345cbff4869f375ea341cf4dae14dde3d7e2e13eff2cf5b446ded6ab2"
    )
    assert (
        rd(PRIOR / "closed.json")["restored"]
        and rd(PRIOR / "terminal.json")["state"] == "complete"
    )
    data = [r for r in rows(PRIOR / "validation.csv") if r["role"] == "lr"]
    base = [
        dict(
            spec=dict(
                model=r["model"],
                ex=r["ex"],
                rate=float(r["rate"]),
                role="lr",
                updates=800,
            ),
            updates=int(r["updates"]),
            relative_pct=float(r["relative_pct"]),
        )
        for r in data
    ]
    policy = rd(CONF)
    rates = policy["lr"]["extension"]
    speeds = {
        m: {
            e: statistics.mean(
                float(r["seconds"]) / 800
                for r in data
                if r["seconds"] and r["model"] == m and r["ex"] == e
            )
            for e in policy["lr"]["examples"]
        }
        for m in policy["audit_complete"]
    }
    jobs = candidates(rates, 1)
    assert len(base) == 63 and len(jobs) == 30
    picked = select({"base": base}, [])
    assert {n: d["rate"] for n, d in picked.items()} == {
        n: d["rate"] for n, d in rd(PRIOR / "verified.json")["selected"].items()
    }
    assert set(rates) == {m for m, d in picked.items() if d["edge"]}
    for m, grid in rates.items():
        assert grid == [picked[m]["more"] * 2**i for i in range(len(grid))]
        require_authorized(policy, m, "pilot", kaggle=True, verified_stop=rd(PROOF))
    return dict(base=base, extensions=rates, speeds=speeds, slots=assign(jobs, speeds))


def guard(slug, plan, policy, seconds):
    assert (
        slug == NAME and plan["stage"] == "lr" and plan["n"] == 800 and seconds == 9000
    )
    assert all(plan[k] == v for k, v in scope().items())
    assert plan["data"] == rd(PRIOR / "run.json")["config"]["plan"]["data"]
    assert plan["proof_sha"] == sha(PROOF)


def archive(names):
    _, old = dispatch9.bundle()
    out = io.BytesIO(lzma.decompress(base64.b64decode(old)))
    with zipfile.ZipFile(out, "a") as z:
        for src in names:
            assert src not in z.namelist()
            z.write(V / src, src)
    raw = out.getvalue()
    return hashlib.sha256(raw).hexdigest(), base64.b64encode(
        lzma.compress(raw)
    ).decode()


def program(app, kernel):
    return (
        (V / "src/heartbeat9.py").read_text()
        + "\n"
        + (V / "src/runtime8.py").read_text()
        + f"\nPROOF={rd(PROOF)!r}\nARCHIVE={app!r}\n"
        + (V / "src" / kernel).read_text()
    )


def build():
    q = scope()
    digest, app = archive(["src/grid10.py", "src/worker10.py"])
    plan = dict(
        **q,
        stage="lr",
        run_id=secrets.token_hex(18),
        version=1,
        stop_every=10,
        wall_seconds=8570,
        zip_sha256=digest,
        batch=1,
        n=800,
        policy_sha=sha(CONF),
        offline=physics_bundle8.confirm(),
        data=dataset9.verify(),
        proof_sha=sha(PROOF),
    )
    guard(NAME, plan, rd(CONF), 9000)
    code = program(app, "kernel10.py")
    compile(code, "kernel", "exec")
    print(
        now(),
        len(code),
        [
            (len(q), sum(800 * plan["speeds"][s["model"]][s["ex"]] for s in q))
            for q in plan["slots"]
        ],
        flush=True,
    )
    return plan, code


def verify():
    launch = rd(F / "run.json")
    plan = launch["config"]["plan"]
    guard(NAME, plan, launch["config"]["policy"], 9000)
    dest = F / "received"
    remote = rd(F / "remote.json")
    assert (
        remote["is_private"]
        and "T4" in remote["machine_shape"]
        and remote["enable_gpu"]
    )
    assert (
        rd(F / "closed.json")["restored"]
        and rd(F / "terminal.json")["state"] == "complete"
    )
    session = rd(dest / "complete.json")["session"]
    assert session == rd(dest / "identity.json")["session"]

    def load(queues):
        records = []
        for idx, q in enumerate(queues):
            for s in q:
                x = rd(dest / (s["id"] + ".json"))
                assert (
                    x["session"] == session
                    and x["run_id"] == plan["run_id"]
                    and x["slot"] == idx
                    and x["spec"] == s
                )
                assert x["worker"] == rd(dest / f"gpu{idx}/identity.json")["session"]
                assert x["commit"] == launch["code"] and x["config_sha256"] == json_sha(
                    [plan, s]
                )
                if x.get("failed_numeric"):
                    raise RuntimeError("numerical failure requires review: " + s["id"])
                assert x["updates"] == x["samples"] == 800
                meta = rd(V / "out/review9/prepared" / (s["ex"] + ".json"))
                assert [v["id"] for v in x["validation"]] == meta["val"]
                n = meta["horizon"] // (4 if s["model"] == "meshgraphnet_ar" else 1)
                assert all(v["frames"] == n for v in x["validation"])
                assert x["supervised_times"] == 800 * (
                    n
                    if s["model"] in ("meshgraphnet", "transolver", "figconvunet")
                    else 1
                )
                for a, b in (("relative_pct", "rel_pct"), ("rmse_mm", "rmse_mm")):
                    assert math.isclose(
                        x[a],
                        statistics.mean(v[b] for v in x["validation"]),
                        rel_tol=1e-12,
                    )
                records.append(x)
        return records

    first = load(plan["slots"])
    extra = second(plan, first)
    for i in (0, 1):
        assert extra == rd(dest / f"gpu{i}/second.json")
        assert rd(dest / f"gpu{i}/complete.json")["allocated"] == 800 * (
            len(plan["slots"][i]) + len(extra[i])
        )
    more = load(extra)
    if more:
        assert min(r["started"] for r in more) >= max(r["ended"] for r in first)
    result = select(plan, first + more)
    remote_pick = rd(dest / "selection.json")
    for name, d in result.items():
        other = remote_pick[name]
        assert all(d[k] == other[k] for k in ("rate", "edge", "rates", "validation"))
        assert all(
            math.isclose(a, b, rel_tol=1.0e-12)
            for a, b in zip(d["ratios"], other["ratios"], strict=True)
        )
        products = [math.prod(x.values()) for x in d["validation"]]
        assert d["rates"][products.index(min(products))] == d["rate"]
    assert len(result) == 7
    table(
        F / "validation.csv",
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
            for x in first + more
        ],
    )
    final = dict(
        selected=result,
        extension=len(first),
        last=len(more),
        baseline_sha=sha(PRIOR / "validation.csv"),
        extension_sha=sha(F / "validation.csv"),
        session=session,
        policy_sha=sha(CONF),
        source=sha(dest / "selection.json"),
    )
    if (F / "verified.json").exists():
        assert rd(F / "verified.json") == final
    else:
        dump(F / "verified.json", final)
    msg = " · ".join(
        f"{m} {r['rate']:.3g}" + (" (끝값)" if r["edge"] else "")
        for m, r in result.items()
    )
    STATUS.write_text(
        f"### 10차 확정 LR\n- 63건 유지, 신규 30건, 마지막 {len(more)}건 검산 완료. {msg}. 본실행 승인됨. 아래 9차 보류 문구는 당시 기록입니다.\n"
    )
    print(msg)


if __name__ == "__main__":
    if sys.argv[1:] == ["launch"]:
        plan, code = build()
        submit(
            NAME,
            plan,
            rd(CONF),
            code,
            9000,
            data_sources=[plan["offline"]["ref"], plan["data"]["ref"]],
        )
        verify()
    elif sys.argv[1:] == ["verify"]:
        verify()
    else:
        build()
