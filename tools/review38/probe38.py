"""Notebook side: does a phone run fit the GPU with the allocator limit set in the environment?

    set PYTORCH_CUDA_ALLOC_CONF=... && python probe38.py JOB.json N

Trains a throwaway copy for N updates in the order of the real run and scores one validation design.
Holds the notebook seats, writes nothing, prints one JSON line. The real run is a new process.
"""

import json
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCKS = [ROOT / "worker.lock", *[ROOT / "control26" / f"seat-{i}.lock" for i in range(2)]]


@contextmanager
def seat(path):
    import msvcrt

    with path.open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def main(spec, n):
    from worker20 import VENDOR

    sys.path[:0] = [str(ROOT / "package/src"), str(VENDOR)]
    import torch

    torch.set_num_threads(1)
    import lazy20

    lazy20.setup()
    import runner16

    trial = runner16.materialize(ROOT / "cases", spec, "cuda", {"geometry": {}})
    out = dict(id=spec["id"], fits=True)
    begin = None
    try:
        for step in range(1, n + 1):
            trial.update(step)
            torch.cuda.synchronize()
            if step == 5:
                begin = time.perf_counter()
        out["s_step"] = (time.perf_counter() - begin) / (n - 5)
        trial.model.eval()
        trial.field(trial.meta["val"][0], lambda: None)
    except torch.OutOfMemoryError as e:
        out.update(fits=False, error=str(e)[:300])
    mib = 2**20
    out.update(
        allocated_mib=round(torch.cuda.max_memory_allocated() / mib),
        reserved_mib=round(torch.cuda.max_memory_reserved() / mib),
    )
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    with ExitStack() as held:
        for lock in LOCKS:
            held.enter_context(seat(lock))
        main(json.loads((ROOT / sys.argv[1]).read_text()), int(sys.argv[2]))
