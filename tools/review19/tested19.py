"""Reproducible CPU regression plus frozen ZIP and overlay import. Never launch a remote job."""

import base64, io, lzma, os, re, subprocess, sys, tempfile, zipfile
import plan16
from dispatch19 import source
from schedule19 import OUT, HERE, code, schedule, evidence
from context import V, dump, now, sha, rd, commit


def verify():
    assert __debug__
    start = code()
    tg = os.environ["TORCHPY"]
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(HERE),
            str(V / "tools/decision16"),
            str(V / "tools/review16"),
            env["TORCHPATH"],
        ]
    )
    tests = {}
    for python, k, names in [
        (tg, "model", ["test_models19", "test_inputs16", "test_gate16", "test_data16"]),
        (
            sys.executable,
            "control",
            ["test_schedule19", "test_admission", "test_decision", "test_recovery"],
        ),
    ]:
        log = OUT / (k + ".log")
        with log.open("w") as fd:
            subprocess.run(
                [python, "-Bu", "-m", "unittest", "-v", *names],
                cwd=HERE,
                env=env,
                check=True,
                stdout=fd,
                stderr=subprocess.STDOUT,
            )
        text = log.read_text()
        assert text.rstrip().endswith("OK")
        count = int(re.search(r"Ran (\d+) tests", text)[1])
        tests[k] = dict(count=count, log=sha(log))
        print(now(), k, count, flush=True)
    digest, blob = plan16.bundle()
    assert rd(plan16.D / "tests.json")["zip_sha256"] == digest
    program = source(blob)
    compile(program, "kernel19", "exec")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        with zipfile.ZipFile(io.BytesIO(lzma.decompress(base64.b64decode(blob)))) as z:
            z.extractall(tmp)
        from pathlib import Path

        src = Path(tmp) / "src"
        (src / "adapt19.py").write_bytes((HERE / "adapt19.py").read_bytes())
        env["PYTHONPATH"] = os.pathsep.join(
            [str(src), *os.environ["TORCHPATH"].split(os.pathsep)[2:]]
        )
        probe = """
import worker16,runner16,adapt19,shared16,torch
from pathlib import Path
from metric15 import metric
for m in (adapt19,shared16,worker16,runner16):
    assert Path(m.__file__).parent==Path.cwd()/"src"
runner16.materialize=adapt19.factory(runner16.materialize)
assert worker16.train.__globals__["materialize"]==runner16.materialize
x=torch.ones(1,3,3)
assert metric(x*0,x,torch.ones(3,dtype=torch.bool))['relative_pct']==100
"""
        subprocess.run([tg, "-B", "-c", probe], cwd=tmp, env=env, check=True)
    assert start == code()
    dump(OUT / "manifest.json", schedule())
    stamp = dict(
        at=now(),
        commit=commit(),
        code=code(),
        trace=evidence(),
        spec=sha(OUT / "manifest.json"),
        archive=digest,
        tests=tests,
    )
    stamp["pass"] = True
    dump(OUT / "tested.json", stamp)
    print(now(), "sealed", tests)


if __name__ == "__main__":
    verify()
