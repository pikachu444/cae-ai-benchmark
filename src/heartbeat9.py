"""Single HTTPS STOP poller. Children receive short local permissions, never a remote secret."""

import json, time, os
from pathlib import Path


class Heartbeat:
    def __init__(self, auth, folder, identifier):
        import requests

        self.client = requests.Session()
        self.endpoint, self.token = auth
        self.folder = Path(folder)
        self.identifier = identifier
        self.last = None
        self.calls = 0

    def counters(self):
        result = []
        for i in (0, 1):
            p = self.folder / f"tick{i}.json"
            if p.exists():
                ordinal, step = json.loads(p.read_text())
                result.append(f"{i}/{ordinal}/{step}")
        return ",".join(result)

    def __call__(self):
        import requests

        self.last = None
        until = time.monotonic() + 180
        while True:
            if (self.folder / "STOP").exists():
                raise InterruptedError("STOP")
            try:
                self.calls += 1
                with self.client.get(
                    self.endpoint,
                    headers={
                        "Authorization": "Bearer " + self.token,
                        "X-CAE-Progress": self.counters(),
                        "Pragma": "no-cache",
                        "Cache-Control": "no-store, no-cache",
                        "Accept": "application/json",
                    },
                    timeout=(8, 6),
                    allow_redirects=False,
                    stream=True,
                ) as response:
                    if response.status_code != 200:
                        raise ValueError("unexpected control status")
                    raw = response.raw.read(4097)
                    if len(raw) > 4096:
                        raise ValueError("oversized flag")
                    self.last = json.loads(raw)
                    return self.last
            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                if (
                    isinstance(exc, requests.exceptions.SSLError)
                    or time.monotonic() > until
                ):
                    raise
                print(
                    json.dumps(
                        dict(
                            event="poll_wait",
                            kind=type(exc).__name__,
                            attempt=self.calls,
                        )
                    ),
                    flush=True,
                )
                time.sleep(1)

    def publish(self):
        # Only after the parent has validated identity, timestamps and RUN with Control.allow.
        value = self.last
        if not value or value["state"] != "RUN" or value["run_id"] != self.identifier:
            raise ValueError("not RUN")
        if not 0 <= time.time() - value["issued_unix"] < 20:
            raise ValueError("stale control")
        local = dict(value, expires_unix=min(time.time() + 12, value["expires_unix"]))
        tmp = self.folder / "flag.tmp"
        tmp.write_text(json.dumps(local))
        tmp.replace(self.folder / "flag.json")


def permission(work, identifier, limit=205):
    """Every update blocks at expiry, including a stalled parent or absent local permission."""
    start = time.monotonic()
    while True:
        if (work / "STOP").exists():
            raise InterruptedError("session stopped")
        if (work / "flag.json").exists():
            flag = json.loads((work / "flag.json").read_text())
            if flag["state"] != "RUN" or flag["run_id"] != identifier:
                raise InterruptedError("control mismatch")
            if time.time() + 0.15 < flag["expires_unix"]:
                return flag
        if time.monotonic() - start > limit:
            raise TimeoutError("control lease expired")
        time.sleep(0.1)
