"""Isolated stop-aware T4 meter, never used to train a candidate."""

import io, zipfile, hashlib, lzma, base64, secrets, statistics
from operator9 import AR, ROOT, submit, rd, V, sha, dump
from operator8 import CPU, ROOT as old
from context import rows
import meter8


def build():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for ex, spec in rd(ROOT / "ar/inputs.json").items():
            path = ROOT / "ar" / (ex + ".pt")
            assert spec["sha"] == sha(path)
            z.write(path, path.name)
        for name in (
            "conf/nemo8.json",
            "src/nemo8/__init__.py",
            "src/nemo8/reference.py",
            "src/nemo8/autoregressive.py",
        ):
            z.write(V / name, name)
        z.write(V / "src/ar9.py", "src/factory8.py")
    return hashlib.sha256(buf.getvalue()).hexdigest(), base64.b64encode(
        lzma.compress(buf.getvalue())
    ).decode()


def check():
    meter8.ROOT = ROOT
    meter8.inspect(AR)
    f = ROOT / AR
    baseline = [
        float(x["median_s"])
        for slug in [meter8.LITE, meter8.PHYSICS]
        for x in rows(old / slug / "timing.csv")
    ]
    actual = [float(x["median_s"]) for x in rows(f / "timing.csv")]
    assert len(baseline) == 18 and len(actual) == 3
    diff = rd(f / "verified.json")["time_delta_s"]
    assert 0 < diff <= 1080
    ref = statistics.mean(baseline)
    result = dict(
        others_s=ref,
        ar_s=statistics.mean(actual),
        threshold_s=3 * ref,
        last=statistics.mean(actual) > 3 * ref,
        delta_s=diff,
    )
    dump(f / "priority.json", result)
    print(result)


def measure():
    sig, content = build()
    proof = rd(old / CPU / "verified.json")
    plan = dict(
        stage="timing",
        run_id=secrets.token_hex(18),
        version=1,
        stop_every=10,
        wall_seconds=390,
        zip_sha256=sig,
        models=["meshgraphnet_ar"],
        examples=meter8.CASES,
        warm=4,
        recorded=16,
        precision="fp32",
        batch=1,
        policy_sha=sha(V / "conf/decision_v9.json"),
        proof_sha=sha(old / CPU / "verified.json"),
    )
    body = f"PROOF={proof!r}\nARCHIVE={content!r}\n" + (V / "src/clock8.py").read_text()
    print("body length", len(body), flush=True)
    submit(AR, plan, rd(V / "conf/decision_v9.json"), body, 480)
    check()


if __name__ == "__main__":
    measure()
