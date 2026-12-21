"""One-shot Windows clock, training-only, isolated dependencies. Never launch a pilot or a main job."""

from pathlib import Path
import sys, psutil, os, json, hashlib, time, statistics, gc, ctypes

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def log(**event):
    with (ROOT / "events.jsonl").open("a") as out:
        print(json.dumps(event, allow_nan=False), file=out)


def guard():
    if psutil.virtual_memory().available < 3.32 * 2**30 or (ROOT / "STOP").exists():
        raise RuntimeError("PC memory guard")


def trim():
    gc.collect()
    ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1))


def one(ex, name):
    from pilot9 import Trial
    import torch

    trial = Trial(
        ROOT, dict(ex=ex, model=name, rate=spec["rates"][name], role="meter"), "cuda"
    )
    assert trial.meta["train"][0] == spec["inputs"][ex]
    j = 1 if trial.lite or trial.ar or trial.tc else None
    trial.pool = [(trial.meta["train"][0], j)]
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for i in range(1, 8):
        guard()
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss = trial.update(i)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
        if not 0 <= loss < float("inf"):
            raise ValueError("nonfinite")
    log(
        example=ex,
        model=name,
        median_s=statistics.median(durations[2:]),
        steps=7,
        durations=durations,
        memory_mib=torch.cuda.max_memory_allocated() / 2**20,
        kind="measured",
        manifest=manifest,
    )


def main():
    assert (
        sys.platform == "win32"
        and spec["task"] == "meter_only"
        and spec["warm"] == 2
        and spec["keep"] == 5
    )
    for name, digest in spec["files"].items():
        assert sha(ROOT / name) == digest
    sys.path[:0] = [str(ROOT / "app/src"), str(ROOT / "vendor")]
    guard()
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    trim()
    assert torch.cuda.is_available() and "3060" in torch.cuda.get_device_name()
    log(
        kind="system",
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        manifest=manifest,
        commit=spec["commit"],
    )
    import scipy
    from scipy.spatial import cKDTree

    trim()
    for name in spec["rates"]:
        for ex in spec["inputs"]:
            guard()
            try:
                one(ex, name)
            except Exception as err:
                log(
                    kind="error",
                    model=name,
                    example=ex,
                    message=str(err)[:400],
                    category=type(err).__name__,
                )
                break
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        trim()
    log(kind="done", manifest=manifest)


if __name__ == "__main__":
    spec = json.loads((ROOT / "manifest.json").read_text())
    manifest = sha(ROOT / "manifest.json")
    main()
