"""Per-run cooperative stop for a private runner. No submission API or credential in the event log."""

import datetime as dt
import json, os, platform, secrets, socket, time
from pathlib import Path
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler
from urllib.parse import urlsplit

# Never enumerate credentials or dump the process environment.
IDENTIFIERS = (
    "KAGGLE_KERNEL_RUN_TYPE",
    "KAGGLE_KERNEL_VERSION",
    "KAGGLE_KERNEL_VERSION_ID",
    "KAGGLE_KERNEL_ID",
    "KAGGLE_KERNEL_RUN_ID",
    "KAGGLE_KERNEL_SESSION_ID",
    "KAGGLE_SESSION_ID",
    "KAGGLE_KERNEL_SLUG",
    "KAGGLE_KERNEL_SOURCE_TYPE",
    "KAGGLE_ACCELERATOR_TYPE",
    "KAGGLE_CONTAINER_NAME",
    "KAGGLE_DOCKER_IMAGE",
    "KAGGLE_KERNEL_RUN_VERSION",
    "KAGGLE_NOTEBOOK_ID",
    "KAGGLE_WORKER_ID",
    "KAGGLE_CLUSTER_ID",
    "KAGGLE_KERNEL_VERSION_NUMBER",
    "CUDA_VISIBLE_DEVICES",
    "HOSTNAME",
)


class DenyRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("control origin changed")


class PrivateFlag:
    """Fixed, private HTTPS endpoint. Read credentials are injected at runtime. Never follow redirects."""

    def __init__(self, url, bearer, tls=None):
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username
            or parts.password
            or parts.fragment
        ):
            raise ValueError("HTTPS control URL required")
        if not bearer or not bearer.strip():
            raise ValueError("read credential missing")
        self.opener = build_opener(DenyRedirect(), HTTPSHandler(context=tls))
        self.url = url
        self.bearer = bearer

    def __call__(self):
        # Retry only a read-only transport failure with the caller blocked at the
        # control barrier. Never retry STOP, an invalid identity or a bad response.
        from urllib.error import HTTPError, URLError
        from http.client import RemoteDisconnected, IncompleteRead

        for attempt in range(4):
            try:
                return self._fetch()
            except HTTPError:
                raise
            except (
                URLError,
                TimeoutError,
                ConnectionError,
                RemoteDisconnected,
                IncompleteRead,
            ) as exc:
                reason = getattr(exc, "reason", exc)
                print(
                    json.dumps(
                        dict(
                            event="waiting_for_control",
                            attempt=attempt + 1,
                            kind=type(reason).__name__,
                            errno=getattr(reason, "errno", None),
                        )
                    ),
                    flush=True,
                )
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)

    def _fetch(self):
        request = Request(
            self.url,
            headers={
                "Authorization": "Bearer " + self.bearer,
                "Accept": "application/json",
                "Cache-Control": "no-cache, no-store",
                "Pragma": "no-cache",
            },
        )
        with self.opener.open(request, timeout=5) as response:
            data = response.read(4097)
            if response.status != 200 or len(data) > 4096:
                raise ValueError("bad control response")
            return json.loads(data)


class Control:
    """One immutable run id per launch. A stop is latched across all model transitions."""

    def __init__(
        self,
        directory,
        run_id,
        commit,
        config_hash,
        interval=10,
        version=None,
        clock=time.time,
    ):
        if not run_id or not commit or not config_hash or not 1 <= interval <= 100:
            raise ValueError("missing provenance or invalid stop interval")
        self.run_id = run_id
        self.interval = interval
        self.folder = Path(directory)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self.session = secrets.token_hex(16)
        self.stopped = None
        self.checked = 0
        self.expiry = 0
        self.last_poll = None
        self.last_step = -1
        self.reader = None
        start = dict(
            event="start",
            run_id=run_id,
            session=self.session,
            pid=os.getpid(),
            host=socket.gethostname(),
            utc=dt.datetime.fromtimestamp(clock(), dt.timezone.utc).isoformat(),
            commit=commit,
            config_sha256=config_hash,
            runtime=platform.python_version(),
            interval=interval,
            declared_version=version,
            environment={key: os.environ.get(key) for key in IDENTIFIERS},
        )
        with (self.folder / "identity.json").open("x") as stream:
            json.dump(start, stream, indent=2)
        self.emit(start)

    def emit(self, item):
        text = json.dumps(item, allow_nan=False, separators=(",", ":"))
        with (self.folder / "events.jsonl").open("a") as stream:
            print(text, file=stream, flush=True)
        print(text, flush=True)

    def stop(self, reason, step):
        if self.stopped is None:
            self.stopped = reason
            self.emit(
                dict(
                    event="stopped",
                    run_id=self.run_id,
                    session=self.session,
                    step=step,
                    reason=reason,
                    unix=self.clock(),
                )
            )
        return False

    def allow(self, step, *, force=False):
        if self.stopped:
            return False
        if step < 0 or step < self.last_step:
            return self.stop("step_order", step)
        if (self.folder / "STOP").exists():
            return self.stop("local_stop", step)
        age = self.clock() - self.last_poll if self.last_poll is not None else None
        if (
            not force
            and self.last_step >= 0
            and step - self.last_step < self.interval
            and 0 <= age < 30
            and self.clock() < self.expiry
        ):
            return True
        try:
            flag = self.reader()
            if flag["run_id"] != self.run_id:
                return self.stop("wrong_run", step)
            if flag["state"] == "STOP":
                return self.stop("operator_stop", step)
            if flag["state"] != "RUN":
                return self.stop("unknown_state", step)
            timestamp = self.clock()
            expires = float(flag["expires_unix"])
            if not 0 < expires - timestamp <= 120:
                return self.stop("invalid_lease", step)
            if (
                not 0 <= timestamp - float(flag["issued_unix"]) <= 120
                or expires - float(flag["issued_unix"]) > 120
            ):
                return self.stop("stale_permission", step)
        except Exception as error:
            return self.stop("control_unavailable_" + type(error).__name__, step)
        self.expiry = expires
        self.checked += 1
        self.last_step = step
        self.last_poll = timestamp
        self.emit(dict(event="continue", step=step, check=self.checked, unix=timestamp))
        return True
