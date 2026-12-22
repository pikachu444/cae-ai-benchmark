"""Passive Windows x64 telemetry. Persist only aggregate memory, executable names, and our own run counters."""

import ctypes as c
import json, sys, time, subprocess
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parent


def system(kind):
    assert c.sizeof(c.c_void_p) == 8 and sys.platform == "win32"
    for size in [2097152, 8388608, 33554432]:
        buf = c.create_string_buffer(size)
        length = c.c_uint32()
        rc = c.windll.ntdll.NtQuerySystemInformation(kind, buf, size, c.byref(length))
        if not rc:
            return buf
    raise OSError(rc)


def blocks(b):
    addr = c.addressof(b)
    while True:
        yield addr
        step = c.c_uint32.from_address(addr).value
        if not step:
            return
        assert addr + step < c.addressof(b) + len(b)
        addr += step


def processes():
    b = system(5)
    for p in blocks(b):

        def u64(i):
            return c.c_uint64.from_address(p + i).value

        def u32(i):
            return c.c_uint32.from_address(p + i).value

        n = c.c_uint16.from_address(p + 56).value
        name = c.wstring_at(u64(64), n // 2) if n else "Idle"
        yield (
            (u64(80), u64(32)),
            dict(
                name=name,
                private_ws=u64(8),
                hard=u32(16),
                ws=u64(144),
                private=u64(200),
                cpu=(u64(40) + u64(48)) / 1e7,
                read_bytes=u64(232),
                faults=u32(128),
            ),
        )


def files():
    b = system(18)
    return sum(c.c_uint32.from_address(p + 8).value * 4096 for p in blocks(b))


def jobs():
    for base in ["main24", "main25", "pair25", "geo25"]:
        for f in (ROOT / base).glob("*/state.json"):
            try:
                state = json.loads(f.read_bytes())
                if state.get("stage") not in ["complete", "measured", "stop", "failed"]:
                    yield f.parent.name, state
            except (ValueError, OSError):
                continue


def gpu():
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
            text=True,
        ).splitlines()[0]
        return list(map(int, line.split(",")))
    except Exception:
        return None


def run():
    old = {}
    prev = {}
    start = t0 = time.monotonic()
    turn = 0
    while time.monotonic() - start < 172800 and not (ROOT / "observe25.stop").exists():
        wall = time.time()
        stamp = time.monotonic()
        mem = psutil.virtual_memory()
        procs = dict(processes())
        diff = max(0.001, stamp - t0)
        own = {}
        for ident, state in jobs():
            key = next((k for k in procs if k[0] == state.get("pid")), None)
            record = dict(
                pid=state.get("pid"),
                stage=state["stage"],
                step=state["step"],
                elapsed=state["elapsed"],
            )
            if key:
                now = procs[key]
                before = old.get(key, now)
                record.update(now)
                record.update(
                    hard_s=(now["hard"] - before["hard"]) / diff,
                    read_s=(now["read_bytes"] - before["read_bytes"]) / diff,
                    cpu_s=(now["cpu"] - before["cpu"]) / diff,
                )
            last = prev.get(ident)
            if last and state["step"] > last[0]:
                record["s_step"] = (state["elapsed"] - last[1]) / (
                    state["step"] - last[0]
                )
            prev[ident] = [state["step"], state["elapsed"]]
            own[ident] = record
        apps = sorted(
            [
                (v["private_ws"], k[0], v["name"])
                for k, v in procs.items()
                if k[0] not in {x["pid"] for x in own.values()}
                and v["name"]
                not in ["Memory Compression", "System", "Idle", "Registry"]
            ],
            reverse=True,
        )
        faults = (
            sum(max(0, v["hard"] - old.get(k, v)["hard"]) for k, v in procs.items())
            / diff
        )
        compressed = sum(
            v["ws"] for v in procs.values() if v["name"] == "Memory Compression"
        )
        data = dict(
            t=wall,
            free=mem.available,
            compression_ws=compressed,
            pagefile_used=files(),
            hard_s=faults if turn else None,
            top=apps[:5],
            jobs=own,
            gpu=gpu(),
            other_private_ws=sum(x[0] for x in apps),
        )
        print(json.dumps(data), flush=True)
        old = procs
        t0 = stamp
        turn += 1
        if "--once" in sys.argv:
            break
        time.sleep(max(0.01, start + 5 * turn - time.monotonic()))


if __name__ == "__main__":
    run()
