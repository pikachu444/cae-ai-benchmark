"""Windows-only runtime additions around the pinned training code."""

import ctypes, json, os, time, uuid
from worker20 import Meter

MIB = 2**20
PC = "RTX3060"


def write(path, data):
    # A concurrent reader or scanner can briefly deny FILE_SHARE_DELETE.
    # Serialize once, retry only the rename. Never repeat an optimizer update.
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".pending")
    tmp.write_text(json.dumps(data, allow_nan=False))
    for i in range(100):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 99:
                raise
            time.sleep(min(0.25, 0.01 * (i + 1)))


def event(work, kind, **data):
    with (work / "timing22.jsonl").open("a") as f:
        print(
            json.dumps(dict(t=time.time(), machine=PC, kind=kind, **data)),
            file=f,
            flush=True,
        )


class LocalMeter(Meter):
    # Request reclamation from our own process only, never another application's.
    def __init__(self, path):
        self.prev = 0
        super().__init__(path)

    def sample(self):
        super().sample()
        if os.name != "nt" or self.low or time.monotonic() - self.prev < 2:
            return
        import psutil

        if (
            psutil.virtual_memory().available < 960 * MIB
            and self.process.memory_info().rss > 300 * MIB
        ):
            self.prev = time.monotonic()
            ctypes.windll.kernel32.K32EmptyWorkingSet(ctypes.c_void_p(-1))


def tracked(work, attempt):
    def output(path, data):
        if isinstance(data, dict) and path.name in ("state.json", "result.json"):
            data["machine"] = PC
        write(path, data)
        if path.name == "state.json" and data["stage"] in (
            "ready",
            "rolling",
            "pause",
            "complete",
            "stop",
        ):
            event(
                work,
                data["stage"],
                attempt=attempt,
                step=data["step"],
                elapsed=data["elapsed"],
                validation=data["validation_s"],
                available=data["min_available"],
            )

    return output


def history(work):
    # For workers 0..11, use filesystem timestamps as lower bounds on pause time.
    log = lambda i: (work / f"worker-{i}.log").stat().st_ctime
    entries = [
        (i, (work / f"resume-{i}.pt").stat().st_mtime, log(i + 1)) for i in range(12)
    ]
    assert all(a <= b for _, a, b in entries)
    return entries
