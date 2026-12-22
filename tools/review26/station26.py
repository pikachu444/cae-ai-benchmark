"""Remote Windows station. Client loss is never an instruction to stop, duplicate or reset."""

import json
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

import node26 as worker
import psutil
from observe25 import processes
from faults26 import FaultWatch
from policy26 import outcome, safe_pair

ROOT = worker.ROOT
BASE = worker.BASE
FOLDER = ROOT / "control26"
FOLDER.mkdir(exist_ok=True)
read, write, sha = worker.read, worker.atomic, worker.sha
SLOT_LOCKS = [FOLDER / f"seat-{i}.lock" for i in range(2)]
LATCH = ROOT / "worker.lock"
SCRIPT = Path(__file__).resolve()


class Busy(Exception):
    pass


@contextmanager
def mutex(path):
    import msvcrt

    with path.open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as ex:
            raise Busy from ex
        yield


def idle():
    try:
        with ExitStack() as guard:
            for p in [LATCH, *SLOT_LOCKS]:
                guard.enter_context(mutex(p))
            return True
    except Busy:
        return False


def valid_wave(digest):
    assert len(digest) == 64 and int(digest, 16) > 0
    p = ROOT / ("wave26-" + digest + ".json")
    assert sha(p) == digest
    wave = read(p)
    assert wave["policy"] == "continuous26" and wave["source"] == sha(SCRIPT)
    assert 1 <= len(wave["claims"]) <= wave["slots"] <= 2 and wave["mode"] in (
        "measure",
        "continue",
    )
    assert len(wave["claims"]) == 1 or wave["mode"] == "continue"
    return wave


def package(k, c):
    expected = c["digest"]
    worker.CONFIG = ROOT / ("approved26-" + str(uuid.UUID(expected[:32])) + ".json")
    app = worker.manifest(expected)
    assert (
        app["pc_owner"] == k
        and app["session"] == c["session"]
        and app["jobs"] == {k: c["spec"]}
    )
    assert c["spec"]["id"] == k and c["owner"] == "pc" and app["run_id"] == c["run_id"]
    return app


def job_ok(job, c):
    return (
        job["session"] == c["session"]
        and job["run_id"] == c["run_id"]
        and job["spec"] == c["spec"]
        and job["manifest"] == c["digest"]
        and job["commit"] == worker.COMMIT
    )


def current(k, c):
    work = BASE / k
    p = work / "run.json"
    r = {"exists": work.exists(), "stop": worker.stopped(work)}
    if p.exists():
        job = read(p)
        assert job_ok(job, c)
        r["job"] = job
    for file, key in [
        ("state.json", "state"),
        ("resume26.json", "checkpoint"),
        ("phase26.json", "phase"),
    ]:
        if (work / file).exists():
            v = read(work / file)
            if key != "phase":
                assert v["run_id"] == c["run_id"] and v["config"] == sha(p)
                v.pop("trace", None)
            r[key] = v
    return r


def live(wave, digest):
    active = not idle()
    result = FOLDER / (digest + ".done")
    state = {k: current(k, c) for k, c in wave["claims"].items()}
    can = True
    for k, r in state.items():
        if r["stop"] or (r["exists"] and not r.get("job")):
            can = False
        if r.get("state", {}).get("step", 0) > 0 and "checkpoint" not in r:
            can = False
        if not r["exists"] and wave["mode"] == "continue":
            can = False
    return dict(
        known=True,
        active=active,
        boot=psutil.boot_time(),
        t=time.time(),
        free=worker.available(),
        wave=digest,
        terminal=read(result) if result.exists() else None,
        states=state,
        resumable=can,
    )


def remote_child(digest, k, seat, attempt):
    with mutex(SLOT_LOCKS[seat]):
        wave = valid_wave(digest)
        c = wave["claims"][k]
        work = BASE / k
        assert read(work / "permit26.json") == dict(
            wave=digest, attempt=attempt, seat=seat
        )
        assert job_ok(read(work / "run.json"), c)
        assert not (work / "result.json").exists()
        try:
            return worker.run(work, attempt, c["digest"])
        except Exception as error:
            import traceback

            loc = traceback.extract_tb(error.__traceback__)[-1]
            reason = f"{type(error).__name__}-{Path(loc.filename).name}-{loc.lineno}"
            if "out of memory" in str(error).lower():
                reason = "out_of_memory"
            write(work / f"fault-{attempt}.json", dict(kind=reason))
            raise


def records(work):
    log = work / "timing22.jsonl"
    if not log.exists():
        return []
    return [
        json.loads(line)
        for line in log.read_bytes().splitlines()
        if line.endswith(b"}")
    ]


def cost(work):
    job = read(work / "run.json")
    cp = read(work / "resume26.json")
    events = records(work)
    samples = [x for x in events if x["kind"] == "sample" and x["step"] <= 200]
    ticks = [
        x
        for x in events
        if x["kind"] == "memory26" and x["step"] <= 200 and x.get("s_step")
    ]
    slow = [x["s_step"] for x in ticks if x["hard_s"] >= 10]
    fast = [x["s_step"] for x in ticks if x["hard_s"] < 10]
    held = read(work / "holds26.json") if (work / "holds26.json").exists() else {}
    pause = sum(held.values())
    wall = max(time.time() - job["started"], pause, 0.01)
    return dict(
        step=cp["step"],
        paused=len(held),
        pause_s=pause,
        seconds=wall,
        peak=max([cp["peak_working_set"]] + [x["peak"] for x in samples]),
        reserved=max([cp["peak_reserved"]] + [x["reserved"] for x in samples]),
        allocated=max([cp["peak_allocated"]] + [x["allocated"] for x in samples]),
        validation_s=cp["validation_s"],
        s_step=cp["elapsed"] / max(cp["step"], 1),
        quiet=len(fast),
        busy=len(slow),
        decision=outcome(pause, wall, slow, fast),
    )


def board():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        timeout=10,
        text=True,
    )
    return int(raw.strip()) * 2**20


class Job:
    def __init__(self, k, c, mode, digest, seat):
        self.key = k
        self.c = c
        self.digest = digest
        self.seat = seat
        self.work = work = BASE / k
        self.proc = None
        self.previous = None
        self.outcome = None
        self.waiting = None
        self.requested = False
        self.mode = mode
        self.phase = work / "phase26.json"
        app = package(k, c)
        if not (work / "run.json").exists():
            assert mode == "measure" and not work.exists() and not worker.stopped(work)
            worker.inputs(app, c["spec"]["ex"])
            free = worker.available()
            peak = app["peak"][c["spec"]["model"]]
            cfg = dict(
                spec=c["spec"],
                commit=worker.COMMIT,
                launcher=app["launcher"],
                session=c["session"],
                run_id=c["run_id"],
                manifest=c["digest"],
                machine=worker.PC,
                started=time.time(),
                available=free,
                peak=peak,
                margin=free - peak,
                time_comparable=c["solo"],
                solo=c["solo"],
            )
            work.mkdir()
            write(work / "run.json", cfg)
        else:
            assert job_ok(read(work / "run.json"), c)
            worker.inputs(app, c["spec"]["ex"])
        assert not worker.stopped(work)
        if self.phase.exists():
            v = read(self.phase)
            if v["wave"] == digest:
                self.outcome = v["outcome"]
                return
            assert (
                v["outcome"]["stage"] in ("profiled", "parked") and mode == "continue"
            )
        state = read(work / "state.json") if (work / "state.json").exists() else {}
        if state.get("stage") == "complete":
            self.finish("complete")
            return
        if (work / "result.json").exists():
            self.finish("quarantined", reason="incomplete_finalization")
            return
        cp = read(work / "resume26.json") if (work / "resume26.json").exists() else None
        if cp:
            assert sha(work / cp["checkpoint"]) == cp["digest"] and cp["config"] == sha(
                work / "run.json"
            )
            if cp["stage"] == "profile" and mode == "measure":
                self.assess()
                return
            if cp["stage"] == "stop":
                self.finish("stopped")
                return
            if cp["stage"] == "pause" and not worker.Watermark.recovered(
                worker.available()
            ):
                self.waiting = cp["at"]
        elif mode != "measure" or state.get("step", 0) > 0:
            raise RuntimeError("no authenticated checkpoint")
        if (work / "YIELD").exists():
            (work / "YIELD").rename(work / ("yield-" + uuid.uuid4().hex))
            self.finish("parked")

    def finish(self, stage, **kw):
        self.outcome = dict(stage=stage, at=time.time(), **kw)
        write(self.phase, dict(wave=self.digest, outcome=self.outcome))

    def assess(self):
        profile = cost(self.work)
        assert profile["step"] == 200
        if profile["decision"] == "fit":
            self.finish("profiled", profile=profile)
        else:
            self.finish("next_kaggle", profile=profile, reason=profile["decision"])

    def start(self):
        assert not self.outcome and not self.proc
        if worker.stopped(self.work):
            self.finish("stopped")
            return
        attempt = len(list(self.work.glob("worker-*.log")))
        self.attempt = attempt
        with (self.work / f"worker-{attempt}.log").open("xb") as log:
            write(
                self.work / "permit26.json",
                dict(wave=self.digest, seat=self.seat, attempt=attempt),
            )
            worker.event(
                self.work,
                "launch",
                attempt=attempt,
                available=worker.available(),
                wave=self.digest,
                seat=self.seat,
            )
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-Bu",
                    str(SCRIPT),
                    "child",
                    self.digest,
                    self.key,
                    str(self.seat),
                    str(attempt),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
            )

    def sample(self, counts):
        path = self.work / "state.json"
        if not self.proc or not path.exists():
            return
        state = read(path)
        if state["pid"] != self.proc.pid or state["stage"] != "training":
            return
        t = time.time()
        hard = next(
            (value for (pid, _), value in counts.items() if pid == self.proc.pid), None
        )
        if hard is None:
            return
        step = state["step"]
        if self.previous:
            prior, n, elapsed, prev = self.previous
            if step > n and hard >= prev:
                worker.event(
                    self.work,
                    "memory26",
                    step=step,
                    attempt=self.attempt,
                    hard_s=(hard - prev) / (t - prior),
                    s_step=(state["elapsed"] - elapsed) / (step - n),
                )
        self.previous = (t, step, state["elapsed"], hard)

    def yield_slot(self):
        if self.proc and not self.requested:
            (self.work / "YIELD").touch()
            self.requested = True
        elif not self.proc and not self.outcome:
            self.finish("parked")

    def tick(self):
        if self.outcome:
            return
        if self.proc:
            code = self.proc.poll()
            if code is None:
                return
            self.proc = None
            self.previous = None
            state = (
                read(self.work / "state.json")
                if (self.work / "state.json").exists()
                else {}
            )
            if code == 0 and state.get("stage") == "complete":
                self.finish("complete")
            elif code == 78 and state.get("stage") == "profile":
                self.assess()
            elif code == 76 or worker.stopped(self.work):
                self.finish("stopped")
            elif code == 75 and state.get("stage") == "pause":
                if self.requested:
                    (self.work / "YIELD").rename(
                        self.work / f"yield-{self.attempt}.used"
                    )
                    self.finish("parked")
                else:
                    self.waiting = state["at"]
            else:
                fault = self.work / f"fault-{self.attempt}.json"
                reason = (
                    read(fault)["kind"] if fault.exists() else f"worker_exit_{code}"
                )
                self.finish(
                    "next_kaggle" if reason == "out_of_memory" else "quarantined",
                    reason=reason,
                    attempt=self.attempt,
                )
            return
        if self.waiting:
            stamp = time.time()
            p = self.work / "holds26.json"
            waits = read(p) if p.exists() else {}
            waits[str(self.waiting)] = max(stamp - self.waiting, 0.0)
            if sum(waits.values()) > 0.2 * (
                stamp - read(self.work / "run.json")["started"]
            ):
                write(p, waits)
                self.finish(
                    "next_kaggle", reason="memory_wait", profile=cost(self.work)
                )
                return
            if not worker.Watermark.recovered(worker.available()):
                return
            write(p, waits)
            self.waiting = None
        self.start()


def run(wave, digest):
    with mutex(LATCH):
        if (FOLDER / (digest + ".done")).exists():
            return
        with ExitStack() as g:
            for path in SLOT_LOCKS:
                g.enter_context(mutex(path))
        keys = list(wave["claims"])
        jobs = [
            Job(k, wave["claims"][k], wave["mode"], digest, i)
            for i, k in enumerate(keys)
        ]
        fallback = None
        if len(jobs) == 2:
            if not safe_pair(
                *(wave["claims"][k]["profile"] for k in keys), board_used=board()
            ):
                fallback = "board_capacity"
        guard = FaultWatch()
        last = None
        while not all(j.outcome for j in jobs):
            t = time.monotonic()
            if not last or t - last[0] >= 5:
                hard = {key: v["hard"] for key, v in processes()}
                for job in jobs:
                    job.sample(hard)
                if last:
                    before, old = last
                    rate = sum(max(0, n - old.get(k, n)) for k, n in hard.items()) / (
                        t - before
                    )
                    if len(jobs) == 2 and guard.alert(t, rate):
                        fallback = "sustained_hard_faults"
                last = (t, hard)
            if len(jobs) == 2:
                if worker.available() <= 800_000_000 or any(j.waiting for j in jobs):
                    fallback = "concurrency_memory"
                if fallback:
                    jobs[1].yield_slot()
            for job in jobs:
                job.tick()
            time.sleep(0.25)
        write(
            FOLDER / (digest + ".done"),
            dict(
                results={x.key: x.outcome for x in jobs},
                fallback=fallback,
                t=time.time(),
            ),
        )


def main():
    action, digest, *args = sys.argv[1:]
    wave = valid_wave(digest)
    if action == "child":
        return remote_child(digest, args[0], int(args[1]), int(args[2]))
    if action == "start":
        return run(wave, digest)
    if action == "status":
        print(json.dumps(live(wave, digest)))
    elif action == "stop":
        for k, c in wave["claims"].items():
            if (BASE / k / "run.json").exists():
                assert job_ok(read(BASE / k / "run.json"), c)
                (BASE / k / "STOP").touch()
    elif action == "check":
        for k, c in wave["claims"].items():
            package(k, c)
            assert worker.sha(worker.CONFIG) == c["digest"]
        print(json.dumps(dict(ok=True, boot=psutil.boot_time())))
    else:
        raise ValueError(action)


if __name__ == "__main__":
    assert __debug__
    raise SystemExit(main())
