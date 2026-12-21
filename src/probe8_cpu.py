"""Assembled with control7 and protocol7 inside a private CPU-only script. No datasets or GPU imports."""

import glob
from pathlib import Path


def cpu_counter(batch, total):
    assert batch == 1 and total == 50
    devices = glob.glob("/dev/nvidia[0-9]*")
    if devices:
        raise RuntimeError("CPU required")
    values = []

    def update(step):
        time.sleep(1)
        values.append(step)
        return True

    def save(result):
        Path("counter.json").write_text(
            json.dumps(dict(count=len(values), sum=sum(values), devices=devices))
        )

    return update, lambda step: 1.0, save


result = guarded_run(Path.cwd(), POLICY, PLAN, COMMIT, lambda: CREDENTIALS, cpu_counter, kaggle=True)
print("counter closed", result["steps"], result["reason"], flush=True)
