"""GPU timing only. Disposable training-only states. Never writes weights or selects a model."""

import os, sys, time, json, math, hashlib, gc, random, statistics, types
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(item):
    with (ROOT / "timings.jsonl").open("a") as stream:
        print(json.dumps(item, allow_nan=False), file=stream, flush=True)
    print(item, flush=True)


def release_cold_pages(stage):
    # Reduce only this child's resident pages, never those of the FE solver or unrelated apps.
    if sys.platform == "win32":
        import ctypes

        gc.collect()
        before = psutil.virtual_memory().available
        result = ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1))
        print(
            stage,
            "own import pages",
            result,
            round(before / 2**30, 3),
            round(psutil.virtual_memory().available / 2**30, 3),
            flush=True,
        )


def run():
    config = json.loads((ROOT / "manifest.json").read_text())
    if (
        config["intent"] != "timing_only"
        or config["batch"] != 1
        or config["warmup"] != 2
        or config["measure"] != 5
    ):
        raise ValueError("non-timing settings")
    if any("KAGGLE_" in key for key in os.environ):
        raise RuntimeError("local measurements only")
    source = Path(config["base"])
    for path, value in config["sources"].items():
        if digest(source / path) != value:
            raise RuntimeError(f"mismatched source {path}")
    for path, value in config["files"].items():
        if digest(ROOT / path) != value:
            raise RuntimeError(f"mismatched timing input {path}")
    sys.path.insert(1, str(source))
    os.environ["CUDA_MODULE_LOADING"] = "LAZY"
    import torch, zarr

    release_cold_pages("imports")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or "3060" not in torch.cuda.get_device_name():
        raise RuntimeError("expected 3060")
    from crashbench.data import CrashDataset, FieldStats

    module = types.ModuleType("crashbench.data.zarr_io")
    module.open_run = lambda path: zarr.open_group(str(path), mode="r")
    sys.modules[module.__name__] = module
    from crashtral.armadillo.config import load
    from crashtral.armadillo.fields import Norm, augment
    from crashtral_adapter import Armadillo
    from crashtral.armadillo.optim import make_optim
    from crashtral.armadillo.trial import step_batch

    release_cold_pages("cuda")
    output(
        dict(
            kind="environment",
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            commit=config["commit"],
            manifest=digest(ROOT / "manifest.json"),
        )
    )

    def measure(name, example):
        settings = load(name if name.startswith("lite-") else None)
        torch.manual_seed(41)
        rng = random.Random(41)
        saved = torch.load(ROOT / (example + ".pt"), map_location="cpu", weights_only=True)
        dataset = CrashDataset(
            ROOT / (example + ".csv"), "train", [example], data_root=Path(config["data"])
        )
        key = dataset.runs[0].run_id
        if key != config["examples"][example]["sample"]:
            raise ValueError("wrong design")
        mesh = dataset.sample(0, 1).mesh
        for field, value in [
            ("coords", mesh.coords),
            ("shells", mesh.shells),
            ("parts", mesh.part_id),
            ("links", mesh.pairs),
        ]:
            if not torch.equal(saved[field], value):
                raise ValueError("mesh mismatch " + field)
        torch.cuda.reset_peak_memory_stats()
        if name.startswith("lite-"):
            release_cold_pages("inputs")
            with torch.device("cuda"):
                network = Armadillo(settings)
            release_cold_pages("model")
            opt = make_optim(network, settings)
            release_cold_pages("optimizer")
            stats = Norm(**saved["norm"], config=settings).to("cuda")
            route = {k: v.cuda() for k, v in saved["route"].items()}
        else:
            from fit_l2 import build_model
            from l2_core import ar_step
            from crashbench.train.batching import training_loss, Batch

            stats = FieldStats(**saved["moments"])
            network = build_model(dict(model=name, model_args={}, checkpointing=True), stats).cuda()
            stats = stats.to("cuda")
            opt = torch.optim.AdamW(network.parameters(), lr=0.0003, weight_decay=0.05)
        network.train()
        times = []
        for step in range(1, 8):
            if psutil.virtual_memory().available < 2.14 * 2**30:
                raise MemoryError("RAM guard")
            torch.cuda.synchronize()
            start = time.perf_counter()
            if name.startswith("lite-"):
                sample = dataset.sample(0, 1 + (step - 1) % (len(dataset.times(0)) - 2))
                augmented, rotation = augment(sample, rng, example, settings)
                step_batch(
                    network,
                    opt,
                    [(augmented.to("cuda"), route, rotation.cuda())],
                    stats,
                    settings["loss"],
                    step,
                    1600,
                )
            else:
                weights = [1.0, 1.0, 1.0]
                if name == "meshgraphnet_ar":
                    loss = ar_step(
                        network,
                        dataset,
                        stats,
                        dict(weights=weights, ar_noise_std=0.0, ar_pushforward=False),
                        example,
                        [0],
                        rng,
                        "cuda",
                    )
                else:
                    sample = dataset.sample(0, 1 + (step - 1) % (len(dataset.times(0)) - 2)).to("cuda")
                    loss = training_loss(
                        network,
                        Batch([(0, sample, 0)]),
                        stats,
                        dict(
                            model=name,
                            weights=dict(zip(["displacement", "von_mises", "plastic_strain"], weights)),
                        ),
                    )
                if not torch.isfinite(loss):
                    raise ArithmeticError("nonfinite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        output(
            dict(
                kind="timed",
                model=name,
                example=example,
                case=key,
                batch=1,
                seconds=times,
                s_step=statistics.median(times[2:]),
                mean_s=statistics.mean(times[2:]),
                memory_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
        )

    for model in config["models"]:
        for example in config["examples"]:
            try:
                measure(model, example)
            except MemoryError:
                raise
            except Exception as exc:
                output(dict(kind="failed", model=model, example=example, reason=str(exc)[:360]))
                break
            finally:
                gc.collect()
                torch.cuda.empty_cache()
    output(dict(kind="done"))


if __name__ == "__main__":
    run()
