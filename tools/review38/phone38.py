"""Allocator limit for the phone runs (example 09) on the 6 GB notebook, no other run is touched.

PyTorch keeps freed blocks. GeoTransolver 09 needed 5.0 GB but held 8.8 GB, and Windows moved the
rest to slow system memory. With a limit PyTorch returns unused blocks before it goes past it. The
arithmetic of the training does not change. Each run is first tried for a few updates: the first
limit under which it fits is used, otherwise it runs as before.
"""

import json
import subprocess as sp
import tempfile
from pathlib import Path

from install26 import REMOTE
from laptop21 import HOST, SSH

from context import V, dump, now, rd

PHONE = "p2_phone"
LIMITS = (0.90, 0.95)
UPDATES = 40
BOOK = V / "out/review38/phone-memory"
HERE = Path(__file__).resolve().parent


def setting(limit):
    return f"garbage_collection_threshold:0.9,per_process_memory_fraction:{limit:.2f}"


def prefix(limit):
    """cmd.exe keeps a blank before && as part of the value, so there is none."""
    return f"set PYTORCH_CUDA_ALLOC_CONF={setting(limit)}&& " if limit else ""


def probe(spec, limit):
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "probe38.json").write_text(json.dumps(spec))
        text = f"cd CAE-Oracle/review20\nput {HERE}/probe38.py\nput {t}/probe38.json\n"
        sp.run(["sftp", "-oBatchMode=yes", "-oConnectTimeout=10", "-b", "-", HOST], input=text,
               text=True, check=True, timeout=120, stdout=sp.DEVNULL)
    command = prefix(limit) + f"{REMOTE} -X utf8 -Bu probe38.py probe38.json {UPDATES}"
    done = sp.run(SSH + [command], capture_output=True, text=True, timeout=1500)
    lines = [x for x in done.stdout.splitlines() if x.startswith("{")]
    if done.returncode or not lines:
        return dict(fits=False, error=(done.stderr or done.stdout)[-600:])
    return json.loads(lines[-1])


def choose_limit(spec, trial=probe):
    """Remembered per run, so a restart after a break does not test again."""
    path = BOOK / (spec["id"] + ".json")
    if path.exists():
        return rd(path)["limit"]
    seen, chosen = [], None
    for limit in LIMITS:
        r = trial(spec, limit)
        seen.append(dict(limit=limit, **r))
        print(now(), "phone memory", json.dumps(seen[-1]), flush=True)
        if r["fits"]:
            chosen = limit
            break
    BOOK.mkdir(parents=True, exist_ok=True)
    dump(path, dict(at=now(), limit=chosen, setting=setting(chosen) if chosen else None, tried=seen))
    return chosen


def light(worker, limit_of=choose_limit):
    """Give only phone runs the limit. Every other start command stays exactly as it is."""
    plain = worker.submit
    if getattr(plain, "light", False):
        return worker

    def submit(digest, attempt, boot):
        claims = worker.check_wave(digest)["claims"]
        specs = [c["spec"] for c in claims.values()]
        if [s["track"] for s in specs] != [PHONE]:
            return plain(digest, attempt, boot)
        try:
            limit = limit_of(specs[0])
        except Exception as e:  # a failed trial must not stop the queue
            print(now(), "phone memory trial failed", type(e).__name__, e, flush=True)
            limit = None
        entry = worker.ENTRY
        worker.ENTRY = prefix(limit) + entry
        try:
            return plain(digest, attempt, boot)
        finally:
            worker.ENTRY = entry

    submit.light = True
    worker.submit = submit
    return worker
