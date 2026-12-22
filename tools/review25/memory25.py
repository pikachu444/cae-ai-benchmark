"""Live-only guard. Decimal GB, no predicted admission floor and no foreign process manipulation."""

import time, os


class Watermark:
    def __init__(self):
        self.since = None

    def low(self, now, free):
        if free >= 500_000_000:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return free < 300_000_000 or now - self.since >= 10

    @staticmethod
    def recovered(free):
        return free >= 750_000_000


def assessment(pause, wall, slow, hard):
    assert wall > 0 and 0 <= pause <= wall
    if pause / wall > 0.2:
        return "pause"
    if slow is not None and slow > 1.3 and hard:
        return "paging"
    return "fit"


if os.name == "nt":
    import ctypes as c
    import psutil
    from worker20 import Meter
    from io22 import event

    class Telemetry(Meter):
        def __init__(self, work):
            self.water = Watermark()
            self.last_trim = 0.0
            super().__init__(work)

        def sample(self):
            free = psutil.virtual_memory().available
            self.minimum = min(self.minimum, free)
            now = time.monotonic()
            if self.water.low(now, free):
                self.low = True
            # Only this worker. Never trim other processes or WSL.
            if not self.low and free < 800_000_000 and now - self.last_trim > 20:
                before = self.process.memory_info()
                if before.rss > 500_000_000:
                    self.last_trim = now
                    result = c.windll.kernel32.K32EmptyWorkingSet(c.c_void_p(-1))
                    after = self.process.memory_info()
                    event(
                        self.work,
                        "trim_self",
                        success=bool(result),
                        before=before.rss,
                        after=after.rss,
                        private=after.private,
                        free=free,
                    )

        def reason(self):
            if (self.work / "YIELD").exists():
                return "pause"
            return super().reason()
