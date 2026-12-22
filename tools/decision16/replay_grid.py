"""Only use a new CPU replay for a chosen checkpoint without verified historical frames."""

import os
import sys
from pathlib import Path

from compare import B, historical
from decide import EDGE, candidates, first_waves
from gate16 import R, read_scores
from native import run, torch

if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["first"], ["final"], ["geo"])
    stage = sys.argv[1]
    torch.set_num_threads(1)
    grid = historical()
    chosen, _, _ = candidates(stage != "first")
    waves = first_waves()
    if stage != "first" and (R / EDGE / "verified.json").exists():
        waves.append(EDGE)
    for wave in waves:
        for row in read_scores(wave):
            m, lr = row["model"], float(row["rate"])
            if chosen[m] != lr or (m == "geotransolver") != (stage == "geo"):
                continue
            old = grid.get((m, lr, row["ex"]))
            if old is None:
                continue
            if stage == "geo" and wave == waves[0]:
                # The original center replay already owns all three jobs.
                # Read its verified result after it finishes, never execute it twice.
                import time

                while not (B / "native" / (row["id"] + ".json")).exists():
                    if not Path("/proc", os.environ["CENTER_REPLAY_PID"]).exists():
                        raise RuntimeError("inspect the original center replay")
                    time.sleep(10)
            run(wave, row, old)
