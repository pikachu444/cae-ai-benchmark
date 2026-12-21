"""Only the two bounded timing slots. Requires independently verified Kaggle CPU evidence."""

from operator8 import ROOT, CPU, V, rd, sha, submit, verify_cpu, quota
import sys, hashlib, io, zipfile, lzma, base64, secrets
from context import C, dump, table

LITE = "cae-p1-lite-clock-v8"
PHYSICS = "cae-p1-physics-clock-v8"
CASES = ["E03", "E07", "E10"]


def build(group):
    spec = rd(ROOT / "input/inputs.json")
    packet = io.BytesIO()
    with zipfile.ZipFile(packet, "w", compression=zipfile.ZIP_STORED) as z:
        for ex in CASES:
            path = ROOT / "input" / (ex + ".pt")
            assert spec[ex]["sha256"] == sha(path)
            z.write(path, path.name)
        z.write(
            C / "comparison/work/src632/src/crashbench/data/schema.py", "src/crashbench/data/schema.py"
        )
        for pkg in ("crashbench", "crashbench/data"):
            z.writestr("src/" + pkg + "/__init__.py", "")
        if group == "lite":
            z.write(V / "conf/armadillo.json", "conf/armadillo.json")
            for f in sorted((V / "src/armadillo").glob("*.py")):
                z.write(f, "src/armadillo/" + f.name)
            z.write(V / "src/lite8.py", "src/factory8.py")
        elif group == "physics":
            from physics_bundle8 import add_physics

            add_physics(z)
        else:
            raise ValueError(group)
    data = packet.getvalue()
    return hashlib.sha256(data).hexdigest(), base64.b64encode(lzma.compress(data)).decode()


def measure(group):
    digest, archive = build(group)
    proof = verify_cpu(ROOT / CPU)
    policy = rd(V / "conf/decision_v7.json")
    assert group in ("lite", "physics")
    if group == "lite":
        names = ["lite-5M", "lite-29M"]
        slug = LITE
    else:
        names = ["meshgraphnet", "transolver", "geotransolver", "figconvunet"]
        slug = PHYSICS
        assert rd(ROOT / "physics_gate.json")["timing_ready"] == names
    policy.update(audit_complete=names)
    policy["approval"].update(kaggle_stop_proven=True, kaggle_gpu=True)
    # Even if both T4 devices are charged, the aggregate timeout is below 1 GPU-hour.
    seconds = 540 if group == "lite" else 1020
    baseline = rd(ROOT / CPU / "after.json")
    available = 3600 - (quota()["used_s"] - baseline["used_s"])
    assert seconds * 2 + 120 <= available
    plan = dict(
        stage="timing",
        run_id=secrets.token_hex(18),
        version=1,
        stop_every=10,
        wall_seconds=seconds - 90,
        zip_sha256=digest,
        models=names,
        examples=CASES,
        warm=4,
        recorded=16,
        precision="fp32",
        batch=1,
        policy_sha=sha(V / "conf/decision_v7.json"),
        proof_sha=sha(ROOT / CPU / "verified.json"),
    )
    body = f"PROOF={proof!r}\nARCHIVE={archive!r}\n" + (V / "src/clock8.py").read_text()
    data_sources = []
    if group == "physics":
        from physics_bundle8 import confirm

        plan["offline"] = confirm()
        data_sources = [plan["offline"]["ref"]]
        body = (V / "src/runtime8.py").read_text() + "\n" + body
    print("bundle", len(body), digest, flush=True)
    submit(slug, plan, policy, body, seconds, gpu=True, data_sources=data_sources)
    inspect(slug)


def inspect(slug):
    f = ROOT / slug
    m = rd(f / "remote.json")
    r = rd(f / "received/timing.json")
    plan = rd(f / "run.json")["config"]["plan"]
    assert m["is_private"] and m["enable_gpu"] and "T4" in m["machine_shape"]
    assert r["run_id"] == plan["run_id"] and r["commit"] == rd(f / "run.json")["code"]
    assert rd(f / "closed.json")["restored"] and rd(f / "terminal.json")["state"] == "complete"
    expected = {(n, e) for n in plan["models"] for e in plan["examples"]}
    tally = {}
    for row in r["results"]:
        pair = row["model"], row["example"]
        expected.remove(pair)
        assert len(row["seconds"]) == row["steps"] == 20
        tally[pair[0]] = tally.get(pair[0], 0) + row["steps"]
        print(*pair, round(row["median_s"], 5), round(row["peak_mib"]), flush=True)
    print("missing", expected, "failures", r["failures"], flush=True)
    assert (
        not expected
        and max(tally.values()) <= 200
        and sum(tally.values()) == r["steps"]
        and r["reason"] == "measured"
    )
    diff = rd(f / "after.json")["used_s"] - rd(f / "before.json")["used_s"]
    dump(
        f / "verified.json",
        dict(time_delta_s=diff, counts=tally, artifact=sha(f / "received/timing.json")),
    )
    table(f / "timing.csv", [{k: v for k, v in row.items() if k != "seconds"} for row in r["results"]])


if __name__ == "__main__":
    measure(sys.argv[1])
