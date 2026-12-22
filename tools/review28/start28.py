"""Keep the signed v16 training functions intact and wait for a new lease before each job."""

import time
from pathlib import Path


def fresh(read, after):
    previous = time.monotonic()
    while True:
        flag = read()
        if flag["issued_unix"] > after:
            return flag
        if time.monotonic() - previous > 200:
            raise TimeoutError("no new authorization for this job")
        time.sleep(0.2)


if __name__ == "__main__":
    import worker16
    from heartbeat9 import permission

    original = worker16.train

    def train(root, spec, device, progress, work, plan, info, policy):
        progress(0, True)
        after = time.time()
        flag = fresh(lambda: permission(Path.cwd(), plan["run_id"]), after)
        progress(0, True)
        assert flag["state"] == "RUN"
        info = dict(info, machine="Kaggle T4", authorized_at=flag["issued_unix"])
        return original(root, spec, device, progress, work, plan, info, policy)

    worker16.train = train
    worker16.run()
