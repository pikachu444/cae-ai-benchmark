"""GPU-only, stop-aware timing harness. No model persistence. Inputs are train-only."""

import gc, io, lzma, base64, zipfile, statistics, random, traceback
from pathlib import Path


def run_clock():
    start = time.monotonic()
    for name in PLAN["models"]:
        require_authorized(POLICY, name, "timing", kaggle=True, verified_stop=PROOF)
    c = remote_control(Path.cwd(), PLAN, COMMIT, lambda: CREDENTIALS)
    completed = 0
    saved = []
    failures = []

    def allowed(force=False):
        if time.monotonic() - start > PLAN["wall_seconds"]:
            return c.stop("clock_limit", completed)
        return c.allow(completed, force=force)

    def finalize():
        rec = dict(
            session=c.session,
            run_id=c.run_id,
            commit=COMMIT,
            steps=completed,
            reason=c.stopped or ("probe_failure" if failures else "measured"),
            elapsed=time.monotonic() - start,
            results=saved,
            failures=failures,
        )
        Path("timing.json").write_text(json.dumps(rec, allow_nan=False))
        c.emit(dict(event="finished", steps=completed, reason=rec["reason"]))

    try:
        if not allowed(True):
            return
        data = lzma.decompress(base64.b64decode(ARCHIVE))
        assert hashlib.sha256(data).hexdigest() == PLAN["zip_sha256"]
        root = Path("/kaggle/temp") / PLAN["run_id"]
        root.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(root)
        import sys

        sys.path[:0] = [str(root / "src"), str(root)]
        if PLAN.get("offline") and not setup_offline(root, PLAN["offline"], allowed):
            return
        import torch

        if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
            raise RuntimeError("expected T4")
        torch.set_num_threads(1)
        torch.manual_seed(41)
        hardware = dict(
            torch=str(torch.__version__),
            cuda=str(torch.version.cuda),
            device=torch.cuda.get_device_name(0),
            visible=torch.cuda.device_count(),
            used=1,
            python=sys.version,
            precision="float32",
        )
        Path("hardware.json").write_text(json.dumps(hardware))
        c.emit(dict(event="device", **hardware))
        import factory8

        for name in PLAN["models"]:
            spent = 0
            for ex in PLAN["examples"]:
                if not allowed(True):
                    return
                task = None
                try:
                    t0 = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    task = factory8.create(name, ex, root, "cuda")
                    torch.cuda.synchronize()
                    setup = time.monotonic() - t0
                    values = []
                    for step in range(1, PLAN["warm"] + PLAN["recorded"] + 1):
                        if not allowed():
                            return
                        if spent >= 200:
                            raise RuntimeError("model cap")
                        spent += 1
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        loss = task(step)
                        torch.cuda.synchronize()
                        values.append(time.perf_counter() - t0)
                        completed += 1
                        if not math.isfinite(loss):
                            raise ArithmeticError("nonfinite")
                    active = values[PLAN["warm"] :]
                    row = dict(
                        model=name,
                        example=ex,
                        batch=1,
                        steps=len(values),
                        setup_s=setup,
                        median_s=statistics.median(active),
                        mean_s=statistics.mean(active),
                        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                        seconds=values,
                    )
                    saved.append(row)
                    c.emit(dict(event="measured", **row))
                except Exception as exc:
                    error = dict(model=name, example=ex, error=type(exc).__name__, info=str(exc)[:420])
                    failures.append(error)
                    c.emit(dict(event="failure", **error))
                    traceback.print_exc(limit=6)
                finally:
                    task = None
                    gc.collect()
                    torch.cuda.empty_cache()
    except Exception as exc:
        failures.append(dict(error=type(exc).__name__, info=str(exc)[:360]))
        traceback.print_exc(limit=6)
    finally:
        finalize()


run_clock()
