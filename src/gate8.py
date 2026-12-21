"""Verify synthetic v2.3.0 recipe behavior, CPU stop receipt, no test samples, no production grant."""

from context import *
import re
import torch
from nemo8.reference import preset
from physics8 import create


def gate():
    root = V / "out/review8"
    dest = root / "nemo_tests" / commit()[:12]
    scope = ["meshgraphnet", "transolver", "geotransolver", "figconvunet"]
    sources = [
        V / "src/test_nemo8.py",
        V / "src/physics8.py",
        V / "src/l2_core.py",
        *sorted((V / "src/nemo8").glob("*.py")),
    ]
    config = dict(
        policy=sha(V / "conf/nemo8.json"),
        files={str(p.relative_to(V)): sha(p) for p in sources},
        fixtures=sha(root / "nemo_inputs/prepared.json"),
        cpu_stop=sha(root / "cae-p1-stop-proof-v8/verified.json"),
        checks="synthetic plus one update per factory for tensor/gradient validity only",
    )
    record(dest, config)
    assert not rd(V / "conf/nemo8.json")["training_authorized"]
    assert rd(root / "cae-p1-stop-proof-v8/verified.json")["externally_verified"]
    log = dest / "unittest.log"
    with log.open("x") as f:
        subprocess.run(
            [sys.executable, "-Bu", "src/test_nemo8.py", "-v"],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    assert "Ran 13 tests" in log.read_text() and log.read_text().strip().endswith("OK")
    for name in scope:
        step = create(name, "E07", root / "nemo_inputs", "cpu")
        assert __import__("math").isfinite(step(1))
        print(name, "finite gradient update", flush=True)
        del step
    proof = dict(
        commit=commit(), timing_ready=scope, suite=sha(log), run=sha(dest / "run.json"), main=False
    )
    dump(dest / "gate.json", proof)
    dump(root / "physics_gate.json", proof)


if __name__ == "__main__":
    gate()
