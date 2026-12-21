"""One indivisible E8 batch, a single laptop worker and a fail-closed Oracle lease."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ast, base64, hashlib, io, json, lzma, math, secrets, statistics, subprocess, sys, time, zipfile
from context import V, sha, dump, rd, rows, table, now, commit
from pc_link import pc, pull
from protocol7 import Progress, json_sha, require_authorized
from stage_pc import TAG, GATE, ROOT, REMOTE, R, send

POLICY = V / "conf/decision_v10.json"
BATCH = R / "cae-main-thermal-v10"
SAVED = ROOT / "confirmed.kaggle.json"
INTRO = f"p=v/{REMOTE!r}\n"
HERE = Path(__file__).resolve().parent


def package():
    # Only the embedded source ZIP, never the private launcher or its credentials.
    base = R / "cae-main-bend-v10"
    row = rd(base / "run.json")
    assert row["code"] == TAG and rd(base / "verified.json")["count"] == 14
    body = (base / "private/probe.py").read_bytes().split(b"\n", 1)[1]
    assert hashlib.sha256(body).hexdigest() == row["config"]["script_body_sha256"]
    (archive,) = [
        ast.literal_eval(n.value)
        for n in ast.parse(body).body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "ARCHIVE" for t in n.targets)
    ]
    raw = lzma.decompress(base64.b64decode(archive))
    assert hashlib.sha256(raw).hexdigest() == row["config"]["plan"]["zip_sha256"]
    payload = io.BytesIO(raw)
    with zipfile.ZipFile(payload, "a") as z:
        z.writestr(
            "src/solid10.py",
            subprocess.check_output(["git", "show", TAG + ":src/solid10.py"]),
        )
        sources = {}
        for name in z.namelist():
            assert name.startswith(("src/", "conf/")) and ".." not in name
            sources["app/" + name] = hashlib.sha256(z.read(name)).hexdigest()
    return payload.getvalue(), sources


def stage():
    assert not BATCH.exists() and not (ROOT / "manifest.json").exists()
    staged = rd(ROOT / "staged.json")
    data, sources = package()
    (ROOT / "app.zip").write_bytes(data)
    send(ROOT / "app.zip", "app.zip")
    sources["worker_pc.py"] = send(HERE / "worker_pc.py", "worker_pc.py")
    sources.update(staged["files"])
    roster = rd(R / "roster.json")
    policy = rd(POLICY)
    assert policy["approval"]["main_runs"] and roster["policy_sha"] == sha(POLICY)
    jobs = sum(roster["waves"]["thermal"]["slots"], [])
    assert len(jobs) == 6 and all(
        s["ex"] == "E8" and s["track"] == "p1_static" for s in jobs
    )
    history = sum(
        [rows(R / f"cae-main-{w}-v10" / "validation.csv") for w in ("bend", "front")],
        [],
    )
    peak = {
        j["model"]: max(
            float(x["peak_mib"]) for x in history if x["model"] == j["model"]
        )
        for j in jobs
    }
    jobs.sort(key=lambda j: -peak[j["model"]])
    for s in jobs:
        require_authorized(policy, s["model"], "main", kaggle=False)
        assert (s["updates"], s["seed"], s["batch"], s["rate"]) == (
            8000,
            41,
            1,
            roster["rates"][s["model"]],
        )
    plan = dict(
        stage="main",
        wave="thermal",
        tag=TAG,
        n=8000,
        stop_every=10,
        rates=roster["rates"],
        run_id=secrets.token_hex(16),
        roster=sha(R / "roster.json"),
        jobs=jobs,
        peak_proxy_mib=peak,
        controller=commit(),
        sources=json_sha(sources),
        policy=sha(POLICY),
    )
    dump(
        ROOT / "manifest.json",
        dict(plan=plan, sources=sources, policy=policy, session=secrets.token_hex(16)),
    )
    h = send(ROOT / "manifest.json", "manifest.json")
    print(
        pc(
            INTRO
            + """
import zipfile,psutil
assert not list(p.glob('*.once'))
with zipfile.ZipFile(p/'app.zip') as z:
 for n in z.namelist():assert (p/'app'/n).resolve().is_relative_to((p/'app').resolve())
 z.extractall(p/'app')
for n,h in get(p/'manifest.json')['sources'].items():assert sha(p/n)==h,n
print('ready',psutil.virtual_memory().available/2**30)
"""
        ),
        flush=True,
    )
    dump(ROOT / "app_ready.json", dict(at=now(), manifest=h, config=json_sha(plan)))


def reserve():
    q = rd(R / "queue.json")
    assert (
        q["stage"] == "dispatch"
        and q["wave"] != "thermal"
        and "thermal" in q["remaining"]
    )
    active = R / ("cae-main-" + q["wave"] + "-v10")
    assert (
        rd(active / "progress.json")["state"] in ("running", "queued")
        and not (active / "terminal.json").exists()
    )
    assert not BATCH.exists() and not SAVED.exists() and not (R / "STOP").exists()
    gate = GATE / "confirmed.json"
    assert rd(gate)["receipt"] == sha(GATE / "receipt.json")
    assert (R / "controller/run.json").exists() and not (R / "issue.json").exists()
    # Move only the idle batch eligibility marker while another wave is in flight.
    gate.rename(SAVED)
    assert not gate.exists() and not BATCH.exists()
    dump(
        ROOT / "reservation.json",
        dict(at=now(), prior_wave=q["wave"], marker=sha(SAVED), owner=REMOTE),
    )


def allowed():
    return (
        SAVED.exists()
        and not (GATE / "confirmed.json").exists()
        and not BATCH.exists()
        and not (R / "STOP").exists()
        and not (ROOT / "STOP").exists()
        and sha(SAVED) == rd(ROOT / "reservation.json")["marker"]
    )


def heartbeat(run_id):
    assert allowed()
    answer = pc(
        INTRO
        + f"run={run_id!r}\n"
        + """
import psutil
assert not (p/'STOP').exists()
t=time.time()
q=p/'lease.tmp'
q.write_text(json.dumps(dict(state='RUN',run_id=run,issued_unix=t,expires_unix=t+85)))
q.replace(p/'flag.json')
tick=get(p/'tick.json') if (p/'tick.json').exists() else None
print(json.dumps(dict(available=psutil.virtual_memory().available,tick=tick)))
""",
        18,
    )
    state = json.loads(answer)
    dump(ROOT / "live.json", dict(at=now(), **state))
    return state


def start(index, digest):
    msg = (
        INTRO
        + f"idx={index};expected={digest!r}\n"
        + """
import psutil
assert sha(p/'manifest.json')==expected
m=get(p/'manifest.json')
assert not (p/'STOP').exists() and psutil.virtual_memory().available>=3*2**30
assert not any(x.name().lower().startswith(('engine_win64','starter_win64')) for x in psutil.process_iter())
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits']).decode().split(',')
assert int(gpu[0])>4800 and int(gpu[1])<12
job=m['plan']['jobs'][idx]['id']
assert not (p/job).exists() and not (p/(job+'.pt')).exists()
with (p/(job+'.once')).open('x') as f:json.dump(dict(start=time.time(),manifest=expected),f)
with (p/(job+'.log')).open('xb') as log:
 proc=subprocess.Popen([sys.executable,'-X','utf8','-Bu',str(p/'worker_pc.py'),str(idx),expected],cwd=p,
   env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
   'MKL_NUM_THREADS':'1','WANDB_DISABLED':'true','CUDA_MODULE_LOADING':'LAZY','CUDA_VISIBLE_DEVICES':'0'},
   stdout=log,stderr=subprocess.STDOUT)
 (p/'pid.json').write_text(json.dumps(dict(job=job,pid=proc.pid)))
 code=proc.wait()
print(json.dumps(dict(job=job,pid=proc.pid,code=code,at=time.time())))
"""
    )
    return json.loads(pc(msg, 86400))


def collect(spec, msg):
    j = spec["id"]
    d = ROOT / "received"
    d.mkdir(exist_ok=True)
    meta = json.loads(
        pc(
            INTRO
            + f"j={j!r}\n"
            + """
print(json.dumps({n:sha(p/n) for n in [j+'.json',j+'.pt',j+'/identity.json',j+'/runtime.json',j+'/events.jsonl']}))
"""
        )
    )
    for n, h in meta.items():
        dest = d / n
        dest.parent.mkdir(parents=True, exist_ok=True)
        pull(dest, REMOTE + "/" + n, h)
    result = rd(d / (j + ".json"))
    assert result["spec"] == spec and result["checkpoint_sha256"] == sha(
        d / (j + ".pt")
    )
    assert result["worker"] == rd(d / j / "identity.json")["session"]
    assert result["session"] == msg["session"] and result["commit"] == TAG
    assert result["config_sha256"] == json_sha([msg["plan"], spec])
    assert result["run_id"] == msg["plan"]["run_id"] and "3060" in result["device"]
    assert result["samples"] == result["updates"] == result["supervised_times"] == 8000
    assert (
        result["stopped"] == "fixed_N"
        and [a["id"] for a in result["validation"]] == rd(R / "thermal/E8.json")["val"]
    )
    assert math.isclose(
        result["relative_pct"],
        statistics.mean(v["rel_pct"] for v in result["validation"]),
    )
    settings = msg["policy"]["patience"]
    meter = Progress(
        **{k: settings[k] for k in ("warmup", "window", "threshold_fraction")}
    )
    assert [v["step"] for v in result["trace"]] == list(range(200, 8001, 200))
    for v in result["trace"]:
        meter.observe(v["step"], v["relative_pct"])
        assert meter.stale == v["stale"] and math.isfinite(v["objective"])
    assert (
        result["best_step"] == meter.best_step
        and result["convergence"] == meter.status()
    )
    return dict(
        **spec,
        **{
            k: result[k]
            for k in (
                "samples",
                "supervised_times",
                "stopped",
                "convergence",
                "best_step",
                "relative_pct",
                "rmse_mm",
                "node_rmse_mm",
                "seconds",
                "validation_s",
                "final_validation_ms_per_case",
                "peak_mib",
                "checkpoint_sha256",
                "commit",
                "session",
                "config_sha256",
            )
        },
    )


def run(existing=False):
    digest = sha(ROOT / "manifest.json")
    assert rd(ROOT / "app_ready.json")["manifest"] == digest
    msg = rd(ROOT / "manifest.json")
    plan = msg["plan"]
    assert plan["roster"] == sha(R / "roster.json")
    with (ROOT / "once.json").open("x") as f:
        json.dump(
            dict(at=now(), commit=commit(), sha=sha(__file__), manifest=digest), f
        )
    if not existing:
        reserve()
    else:
        assert (
            allowed()
            and plan["encoding"] == "utf8"
            and (ROOT / "failure_before_update.json").exists()
        )
    execute(msg, digest)


def execute(msg, digest):
    plan = msg["plan"]
    records = []
    for i, spec in enumerate(plan["jobs"]):
        state = heartbeat(plan["run_id"])
        # The first CUDA/torch import consumed ~0.70 GiB before even creating a model.
        while state["available"] < (3.0 + 0.70) * 2**30:
            note = f"- 노트북 E8 다음 배정 보류. 여유 RAM {state['available'] / 2**30:.2f} GiB. 실행 중 하한 3 GiB, 초기화 관측 비용 0.70 GiB."
            print(now(), note, flush=True)
            (V / "out/status00-!0015pc.md").write_text(note)
            time.sleep(40)
            state = heartbeat(plan["run_id"])
        print(now(), spec["id"], "dispatch", flush=True)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(start, i, digest)
            while not future.done():
                time.sleep(12)
                if future.done():
                    break
                if not allowed():
                    pc(INTRO + "(p/'STOP').touch()")
                    break
                try:
                    tick = heartbeat(plan["run_id"])
                    print(now(), tick, flush=True)
                    current = tick["tick"]
                    if current and current["id"] == spec["id"]:
                        path = V / "out/status00-!0015pc.md"
                        if current["step"] // 400 != getattr(execute, "last", None):
                            execute.last = current["step"] // 400
                            path.write_text(
                                f"- 노트북 E8 전용 6건 중 회수 검산 {len(records)}건. {current['id']} {current['step']}/8000회, 여유 RAM {tick['available'] / 2**30:.2f} GiB. 갱신 {now()}."
                            )
                except Exception as error:
                    print(
                        now(), "lease not refreshed", type(error).__name__, flush=True
                    )
            res = future.result()
        dump(ROOT / (spec["id"] + ".exit.json"), res)
        assert res["code"] == 0 and res["job"] == spec["id"], res
        records.append(collect(spec, msg))
        table(ROOT / "validation.csv", records)
    assert len(records) == 6 and allowed()
    # Publish an actual PC receipt in one rename. A partial wave never counts.
    done = ROOT / "verified_wave"
    done.mkdir()
    table(done / "validation.csv", records)
    dump(
        done / "verified.json",
        dict(
            at=now(),
            count=6,
            sha=sha(done / "validation.csv"),
            plateau=sum(r["convergence"] == "plateau_observed" for r in records),
            independent_test=False,
            platform="RTX 3060",
            receipt=str(ROOT / "received"),
            manifest=digest,
        ),
    )
    done.rename(BATCH)
    SAVED.rename(GATE / "confirmed.json")
    (V / "out/status00-!0015pc.md").write_text(
        "- 노트북 E8 6건 회수·검산 완료. 독립 시험 전."
    )


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["pending"]:
        ROOT = ROOT / "utf8"
        REMOTE = REMOTE + "_UTF8"
        INTRO = f"p=v/{REMOTE!r}\n"
        reason = rd(ROOT / "utf8_issue.json")["reason"]
        assert reason == "RAM below 3 GiB, no assignment" and allowed()
        h = sha(ROOT / "manifest.json")
        assert (
            rd(ROOT / "app_ready.json")["manifest"]
            == h
            == rd(ROOT / "once.json")["manifest"]
        )
        assert (
            pc(INTRO + "print(not any(p.glob('*.once')) and not (p/'STOP').exists())")
            == "True"
        )
        with (ROOT / "pending_controller.json").open("x") as f:
            json.dump(
                dict(at=now(), controller=commit(), code=sha(__file__), manifest=h), f
            )
        try:
            execute(rd(ROOT / "manifest.json"), h)
        except BaseException as exc:
            dump(ROOT / "pending_issue.json", dict(at=now(), reason=str(exc)[:300]))
            (V / "out/status00-!0015pc.md").write_text(
                "- 노트북 E8 자동 배정 중지. 15차 PC 실행 기록 점검 필요."
            )
            raise
    elif sys.argv[1:] == ["stage"]:
        stage()
    elif sys.argv[1:] == ["run"]:
        try:
            run()
        except BaseException as error:
            dump(
                ROOT / "issue.json",
                dict(at=now(), error=type(error).__name__, message=str(error)[:260]),
            )
            raise
    else:
        raise ValueError("stage or run")
