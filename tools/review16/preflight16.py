"""Exercise the exact private bundle offline before authorizing the one-shot controller."""

import base64, io, lzma, sys, os, subprocess, tempfile, zipfile
from context import now, commit, dump, rd, sha, V
from plan16 import bundle, code_for, current_code, layout, BASE, PILOT
from hold16 import verify_hold
from local16 import D, GROUP

if __name__ == "__main__":
    assert __debug__
    verify_hold()
    expected = current_code()
    digest, blob = bundle()
    assert digest == bundle()[0]
    compile(code_for(blob), "kernel16", "exec")
    config = layout(PILOT)
    assert len(sum(config["slots"], [])) == 15
    torch = sys.argv[1]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = os.environ["TORCHPATH"]
    reports = {}
    for test in ["test_gate16", "test_inputs16", "test_data16"]:
        log = D / (test + ".log")
        with log.open("w") as f:
            subprocess.run(
                [torch, "-Bu", str(BASE / (test + ".py"))],
                env=env,
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        assert log.read_text().rstrip().endswith("OK")
        reports[test] = sha(log)
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        with zipfile.ZipFile(io.BytesIO(lzma.decompress(base64.b64decode(blob)))) as z:
            z.extractall(tmp)
        # Import the actual packaged schema, scorer, worker and model modules before any submission.
        env["PYTHONPATH"] = os.pathsep.join(
            [
                tmp + "/src",
                str(V.parent.parent.parent / "crashtral/comparison/work/cpu"),
                str(V.parent.parent.parent / "crashtral/comparison/work/deps"),
                str(V.parent.parent.parent / "hidenn-study/.venv/lib/python3.12/site-packages"),
            ]
        )
        program = """
import torch,worker16,runner16,shared16,shell16,solid16
from pathlib import Path
from metric15 import metric
from crashbench.data.schema import PARAM_DIM
assert PARAM_DIM==19 and Path(shared16.__file__).is_relative_to(Path.cwd())
x=torch.ones(1,3,3)
assert metric(x*0,x,torch.ones(3,dtype=torch.bool))['relative_pct']==100
"""
        subprocess.run([torch, "-B", "-c", program], check=True, env=env, cwd=tmp)
    assert expected == current_code()
    for ex in GROUP:
        assert rd(D / "baselines" / ex / "verified.json")["common"] == sha(
            BASE / "shared16.py"
        )
    dump(
        D / "tests.json",
        {
            "at": now(),
            "code": expected,
            "pass": True,
            "zip_sha256": digest,
            "commit": commit(),
            "logs": reports,
        },
    )
    print(now(), "offline checks passed", digest, flush=True)
