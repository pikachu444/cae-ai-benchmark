"""Private Kaggle sessions only. Proven STOP path, immutable split and pre-registered model gate."""

import ast, base64, hashlib, io, json, lzma, math, secrets, zipfile
from context import V, rd, dump, sha, now
from gate16 import (
    PILOT,
    SEARCH,
    NEMO,
    BASE,
    POLICY,
    pilot_jobs,
    decision,
    search_names,
    allocate,
    estimates,
    mains,
)
from roster10 import R, P, WAVES
from local16 import D, design
from hold16 import verify_hold
from dispatch10 import PROOF, program, archive, physics_bundle8
from protocol7 import require_authorized
import data10

STATUS = V / "out/status00-!00016a.md"
TFILES = ("runner16", "shared16", "worker16", "shell16", "solid16")


def current_code():
    hashes = {p.name: sha(p) for p in BASE.glob("*.py")}
    hashes.update(
        rule=sha(POLICY),
        roster=sha(R / "roster.json"),
        protocol=sha(P),
        metric=sha(V / "tools/review15/score.py"),
    )
    return hashes


def bundle():
    # Same uploaded metric body as review15. Extract only that pure function, with no Oracle paths.
    path = V / "tools/review15/score.py"
    text = path.read_text()
    (node,) = [
        n
        for n in ast.parse(text).body
        if isinstance(n, ast.FunctionDef) and n.name == "metric"
    ]
    scorer = "import torch, math\n" + ast.get_source_segment(text, node) + "\n"
    digest, encoded = archive(["src/dynamic10.py", "src/solid10.py"])
    buffer = io.BytesIO(lzma.decompress(base64.b64decode(encoded)))
    with zipfile.ZipFile(buffer, "a") as z:
        for f in TFILES:
            z.write(BASE / (f + ".py"), "src/" + f + ".py")
        z.writestr("src/metric15.py", scorer)
        for f in z.namelist():
            assert f.startswith(("src/", "conf/")) and ".." not in f
            if f.endswith(".py"):
                compile(z.read(f), f, "exec")
    # Zip timestamps and host permissions must not change the frozen code digest.
    target = io.BytesIO()
    with zipfile.ZipFile(buffer) as z, zipfile.ZipFile(target, "w") as fixed:
        assert len(z.namelist()) == len(set(z.namelist()))
        for name in sorted(z.namelist()):
            fixed.writestr(zipfile.ZipInfo(name), z.read(name))
    raw = target.getvalue()
    return hashlib.sha256(raw).hexdigest(), base64.b64encode(
        lzma.compress(raw)
    ).decode()


def tasks(name):
    if name == PILOT:
        return "pilots", pilot_jobs(NEMO)
    if name == SEARCH:
        names = search_names()
        assert names
        return "pilots", pilot_jobs(names, True)
    product, version, family, wave = name.split("-")
    assert (product, version) == ("cae", "v16") and family in ("crash", "nemo")
    jobs = mains(wave, family, decision() if family == "nemo" else None)
    return WAVES[wave][-1], jobs


def layout(name):
    group, jobs = tasks(name)
    assert jobs
    queues, load = allocate(jobs, estimates())
    allowed = {
        s["model"]: sorted(set(v["rate"] for v in jobs if v["model"] == s["model"]))
        for s in jobs
    }
    geometry = {}
    for ex in sorted({s["ex"] for s in jobs}):
        geometry.update(design(ex))
    return dict(
        group=group,
        slots=queues,
        expected_s=load,
        stage=jobs[0]["role"],
        n=jobs[0]["updates"],
        geometry=geometry,
        allowed_rates=allowed,
    )


def bound(name):
    q = layout(name)
    # Worst-case margin for a design class without T4 measurements. No change to N.
    seconds = max(q["expected_s"])
    factor = (
        2.6
        if q["group"] in ("side", "beam", "phone", "thermal", "housing")
        or name.endswith("-tube")
        else 1.85
    )
    return min(42000, max(3600, math.ceil(factor * seconds + 1450)))


def guard(name, plan, policy, seconds):
    assert __debug__ and not (D / "STOP").exists() and not (R / "STOP").exists()
    verify_hold()
    assert rd(R / "cae-main-rail-v10/verified.json")["count"] == 14
    assert rd(R / "queue.json")["stage"] == "data_wait"
    assert rd(D / "tests.json")["code"] == current_code() == plan["sources"]
    assert rd(D / "tests.json")["pass"] and policy == rd(P)
    assert plan["revision"] == 16 and plan["policy16"] == sha(POLICY)
    assert plan["proof_sha"] == sha(PROOF) and plan["roster"] == sha(R / "roster.json")
    assert plan["zip_sha256"] == rd(D / "tests.json")["zip_sha256"]
    assert plan["wave"] == name and plan["stage"] in ("pilot", "main")
    assert plan["wall_seconds"] == seconds - 330 and seconds == bound(name)
    expected = layout(name)
    for k, v in expected.items():
        assert plan[k] == v, k
    jobs = sum(plan["slots"], [])
    for j in jobs:
        assert (j["role"], j["updates"]) in (("pilot", 800), ("main", 8000))
        assert j["batch"] == 1 and j["seed"] == 41
        require_authorized(
            policy, j["model"], j["role"], kaggle=True, verified_stop=rd(PROOF)
        )
        base = rd(D / "baselines" / j["ex"] / "verified.json")
        assert base["data"] == plan["data"]["manifest"] and base["common"] == sha(
            BASE / "shared16.py"
        )
    for prior in R.glob("cae-v16-*/attempt.json"):
        other = prior.parent
        assert (other / "verified.json").exists(), other.name
        submitted = sum(rd(other / "run.json")["config"]["plan"]["slots"], [])
        assert not {x["id"] for x in submitted} & {x["id"] for x in jobs}


def code_for(app):
    return program(app, "../tools/review16/kernel16.py")


def build(name):
    spec = layout(name)
    seconds = bound(name)
    digest, app = bundle()
    data, blob, members = data10.verify(spec["group"])
    plan = dict(
        **spec,
        revision=16,
        wave=name,
        sources=current_code(),
        version=1,
        policy16=sha(POLICY),
        roster=sha(R / "roster.json"),
        run_id=secrets.token_hex(18),
        stop_every=10,
        wall_seconds=seconds - 330,
        zip_sha256=digest,
        batch=1,
        policy_sha=sha(P),
        offline=physics_bundle8.confirm(),
        data=data,
        blob=blob,
        members=members,
        proof_sha=sha(PROOF),
    )
    program_text = code_for(app)
    compile(program_text, "kernel16", "exec")
    guard(name, plan, rd(P), seconds)
    return plan, program_text, seconds


def report(folder, plan, state):
    progress = {}
    path = folder / "reads.jsonl"
    if path.exists():
        for line in path.read_text().splitlines()[-60:]:
            for i, k, j in json.loads(line).get("progress") or []:
                progress[i] = [k, j]
    dump(folder / "progress.json", dict(at=now(), state=state, workers=progress))
    notes = []
    for i, (k, j) in progress.items():
        q = plan["slots"][i]
        label = q[k]["id"] if k < len(q) else "슬롯 종료"
        notes.append(f"T4 {i} {label} {j}/{plan['n']}")
    STATUS.write_text(
        f"### 16차 비공개 Kaggle 진행\n- {folder.name} {state} · "
        + ", ".join(notes)
        + f" · 갱신 {now()}. 회수·공통 재채점 전입니다.\n"
    )
