"""Windows cooperative trial. One worker lock, two approved IDs, zero discarded updates."""

import json
import mmap
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path

import node25 as node
import observe25
from pair_policy25 import BOTH, IDS, SOLO, FaultWatch, decide

ROOT = node.ROOT
BASE = node.BASE
TRIAL = BASE / "pair-result.json"


def counter(session):
    return mmap.mmap(-1, 8, tagname="cae25-" + str(uuid.UUID(session)))


def instrument(work, attempt, digest):
    """Time CPU submission, without extra synchronizations or numerical edits."""
    import lazy20

    setup = lazy20.setup
    seq = counter(node.read(work / "run.json")["session"])

    def wrapped():
        setup()
        import shell16

        timer = dict(load=0.0, case=0.0, inputs=0.0, update=0.0)

        def timed(fn, name):
            def call(*a, **kw):
                t0 = time.perf_counter()
                value = fn(*a, **kw)
                timer[name] += time.perf_counter() - t0
                if name == "update":
                    step = a[1]
                    struct.pack_into("<Q", seq, 0, step)
                    if step % 50 == 0:
                        node.event(
                            work, "cpu_times", step=step, attempt=attempt, **timer
                        )
                return value

            return call

        shell16.load_case = timed(shell16.load_case, "load")
        cls = shell16.Shell16
        for n in ("case", "inputs", "update"):
            setattr(cls, n, timed(getattr(cls, n), n))

    lazy20.setup = wrapped
    return node.run(work, attempt, digest)


class Slot:
    def __init__(self, key, claim):
        self.key = key
        self.work = BASE / key
        self.session = claim["session"]
        self.seq = counter(self.session)
        self.digest = claim["digest"]
        assert not self.work.exists() and not node.stopped(self.work)
        node.CONFIG = ROOT / (
            "approved25-" + str(uuid.UUID(self.digest[:32])) + ".json"
        )
        package = node.manifest(self.digest)
        assert package["session"] == self.session and package["pc_owner"] == key
        assert package["policy"] == "live25" and package["trial"] == "paired-E02"
        self.spec = package["jobs"][key]
        assert self.spec == claim["spec"] and self.spec["id"] == key and key in IDS
        node.inputs(package, self.spec["ex"])
        self.peak = package["peak"][self.spec["model"]]
        self.launcher = package["launcher"]
        self.proc = None
        self.attempt = -1
        self.done = False
        self.holds = 0
        self.deliberate = False
        self.planned = []
        self.base_step = 0

    def step(self):
        return struct.unpack_from("<Q", self.seq, 0)[0]

    def start(self):
        assert not self.proc and not self.done and not node.stopped(self.work)
        if self.attempt >= 0:
            state = node.read(self.work / "state.json")
            assert state["stage"] == "pause" and state["step"] == self.step()
            if not self.deliberate and not node.Watermark.recovered(node.available()):
                return False
        else:
            free = node.available()
            self.work.mkdir()
            cfg = dict(
                machine=node.PC,
                started=time.time(),
                available=free,
                peak=self.peak,
                margin=free - self.peak,
                spec=self.spec,
                manifest=self.digest,
                commit=node.COMMIT,
                session=self.session,
                run_id=str(uuid.uuid4()),
                launcher=self.launcher,
                solo=False,
                time_comparable=False,
            )
            node.atomic(self.work / "run.json", cfg)
        self.deliberate = False
        self.base_step = self.step()
        self.attempt += 1
        with (self.work / f"worker-{self.attempt}.log").open("xb") as log:
            node.event(
                self.work, "launch", attempt=self.attempt, available=node.available()
            )
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-Bu",
                    str(Path(__file__).resolve()),
                    "worker",
                    self.key,
                    str(self.attempt),
                    self.digest,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
            )
        return True

    def poll(self):
        if not self.proc or self.proc.poll() is None:
            return
        code = self.proc.returncode
        self.proc = None
        if code not in (0, 75):
            raise RuntimeError(f"{self.key}, attempt {self.attempt}, exit {code}")
        state = node.read(self.work / "state.json")
        self.done = code == 0
        if self.done:
            assert state["stage"] == "complete" and self.step() == 8000
        else:
            assert state["stage"] == "pause" and self.step() == state["step"]
            flag = self.work / "YIELD"
            if flag.exists():
                flag.rename(self.work / f"yield-{self.attempt}.used")
                self.planned.append(self.attempt)
                self.deliberate = True
            else:
                self.holds += 1
        node.event(
            self.work,
            "exit25",
            attempt=self.attempt,
            planned=self.deliberate,
            code=code,
        )

    def park(self):
        self.poll()
        if self.proc:
            (self.work / "YIELD").touch()
            while self.proc:
                time.sleep(0.15)
                self.poll()


class Trial:
    def __init__(self, claims):
        assert set(claims) == set(IDS) and not TRIAL.exists()
        self.slots = [Slot(k, claims[k]) for k in IDS]
        self.windows = []
        self.decision = None
        self.watch = FaultWatch()
        self.last = None
        self.high = False
        self.minimum = 2**63
        self.phase = "prepared"

    def write(self):
        node.atomic(
            TRIAL,
            dict(
                phase=self.phase,
                t=time.time(),
                windows=self.windows,
                decision=self.decision,
                high=self.high,
                minimum=self.minimum,
                jobs={
                    s.key: dict(
                        step=s.step(),
                        attempt=s.attempt,
                        done=s.done,
                        holds=s.holds,
                        running=s.proc is not None,
                        planned=s.planned,
                    )
                    for s in self.slots
                },
            ),
        )

    def tick(self):
        if any(node.stopped(x.work) for x in self.slots):
            raise InterruptedError("flag")
        for s in self.slots:
            s.poll()
        active = sum(bool(s.proc) for s in self.slots)
        if active == 2:
            self.minimum = min(self.minimum, node.available())
        t = time.monotonic()
        if self.last is None or t - self.last[0] >= 5:
            counts = {k: v["hard"] for k, v in observe25.processes()}
            if self.last is not None:
                old, before = self.last
                rate = sum(max(0, v - before.get(k, v)) for k, v in counts.items()) / (
                    t - old
                )
                if self.watch.alert(t, rate):
                    self.high = True
            self.last = (t, counts)
            self.write()
        time.sleep(0.1)

    def window(self, group, seconds):
        self.phase = "parallel" if len(group) > 1 else "solo-" + group[0].spec["model"]
        for slot in group:
            while not slot.start():
                self.tick()
        while any(s.step() - s.base_step < 20 for s in group):
            self.tick()
            if any(not s.proc for s in group) or (len(group) > 1 and self.high):
                return False
        start = time.monotonic()
        wall = time.time()
        initial = {s.key: s.step() for s in group}
        free = node.available()
        while time.monotonic() - start < seconds:
            self.tick()
            free = min(free, node.available())
            if any(not s.proc for s in group) or (len(group) > 1 and self.high):
                break
        elapsed = time.monotonic() - start
        delta = {s.key: s.step() - initial[s.key] for s in group}
        ok = elapsed >= seconds and all(s.proc for s in group)
        self.windows.append(
            dict(
                keys=list(initial),
                start=wall,
                seconds=elapsed,
                initial=initial,
                free=min(free, self.minimum) if len(group) > 1 else free,
                delta=delta,
                ok=ok,
            )
        )
        self.write()
        return ok

    def execute(self):
        ready = True
        for s in self.slots:
            ok = self.window([s], SOLO)
            s.park()
            if not ok:
                ready = False
                break
        if ready and not self.high:
            self.window(self.slots, BOTH)
        self.decision = decide(
            self.windows, sum(s.holds for s in self.slots), self.high
        )
        self.phase = "finish"
        self.write()
        while not all(s.done for s in self.slots):
            self.tick()
            if (
                self.high
                or any(s.holds for s in self.slots)
                or self.minimum <= 800_000_000
            ):
                self.decision["slots"] = 1
            running = [s for s in self.slots if s.proc]
            if len(running) > self.decision["slots"]:
                running[-1].park()
                continue
            if len(running) < self.decision["slots"]:
                next((s.start() for s in self.slots if not s.done and not s.proc), None)
        self.phase = "complete"
        self.write()


def main():
    cmd, *args = sys.argv[1:]
    if cmd == "worker":
        key, n, digest = args
        assert key in IDS
        return instrument(BASE / key, int(n), digest)
    if cmd == "status":
        print(json.dumps(node.read(TRIAL) if TRIAL.exists() else {}))
        return 0
    assert cmd == "run"
    import msvcrt

    path = ROOT / "pair-claims25.json"
    assert node.sha(path) == args[0]
    with (ROOT / "worker.lock").open("a+b") as mutex:
        msvcrt.locking(mutex.fileno(), msvcrt.LK_NBLCK, 1)
        trial = Trial(node.read(path))
        try:
            trial.execute()
        finally:
            for s in trial.slots:
                if s.proc:
                    s.park()
            trial.write()


if __name__ == "__main__":
    assert __debug__
    sys.exit(main())
