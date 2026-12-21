"""Review 8. Record isolated CPU tests for each family with hashes. No training launchers."""

import os
import subprocess
import sys
from model_deps import root as model_root
from context import V, sha, record, dump, now, commit


def main():
    """Appendices A, B and D. Synthetic and non-test FE verification only."""
    folder = V / "out/review8/tests" / commit()[:12]
    suites = {
        "test_armadillo": 17,
        "test_physics_v6": 4,
        "test_hidenn_v6": 6,
        "test_control7": 10,
        "test_budget7": 4,
        "test_nemo8": 13,
        "test_domains8": 6,
        "test_td8": 5,
    }
    config = dict(
        settings=sha(model_root("crashtral") / "armadillo.json"),
        policy=sha(V / "conf/decision_v7.json"),
        protocol=sha(V / "conf/decision_v8.json"),
        nemo=sha(V / "conf/nemo8.json"),
        solver=sha(V / "out/review6/contact/lock.json"),
        data=sha(V / "out/review6/input/run.json"),
        env=sha(V / "env.sh"),
        suites={key: sha(V / "src" / (key + ".py")) for key in suites},
    )
    record(folder, config)
    results = {}
    for name, number in suites.items():
        path = folder / (name + ".log")
        with path.open("x") as stream:
            command = [sys.executable, "-Bu", str(V / "src" / (name + ".py")), "-v"]
            subprocess.run(
                command,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TORCH_COMPILE_DISABLE="1"),
            )
        if f"Ran {number} tests" not in path.read_text() or not path.read_text().rstrip().endswith("OK"):
            raise RuntimeError(name)
        results[name] = dict(count=number, sha=sha(path))
        print(now(), name, number, flush=True)
    dump(folder / "pass.json", results)
    print(folder, flush=True)


if __name__ == "__main__":
    main()
