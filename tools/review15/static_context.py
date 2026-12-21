"""Precompute only the unchanging GeoTransolver geometry context for pending validation designs."""

import time
import torch
from context import sha, dump, rd, now, commit
from replay import receipts, DATA, OUT, load_case, Dynamic
from nemo8.reference import physical


@torch.inference_mode()
def generate(model, a):
    # PhysicsNeMo 2.3.0 GlobalContextBuilder.build_context uses positions and
    # geometry. The time-varying local embedding is used only for shape/count here.
    # Assert this per design against a fresh evaluation of the final query.
    builder = model.model.net.context_builder
    original = builder.build_context
    cache = []

    def context(embeddings, positions, geometry, global_values, *args, **kwargs):
        assert len(embeddings) == len(positions) == 1 and global_values is None
        if not cache:
            cache.append(
                (
                    positions[0].clone(),
                    geometry.clone(),
                    original(
                        embeddings, positions, geometry, global_values, *args, **kwargs
                    ),
                )
            )
        x, g, result = cache[0]
        assert torch.equal(x, positions[0]) and torch.equal(g, geometry)
        return result

    builder.build_context = context
    try:
        pred = model.prediction(a, lambda: None)
    finally:
        del builder.build_context
    last = model.model(**model.inputs(a), frame=len(a["time"]) - 1)
    expected = physical(last, model.stats["position"]) - a["mesh"].coords
    torch.testing.assert_close(pred[-1], expected, rtol=0, atol=0)
    return pred


def main(ex):
    ready = rd(DATA / "ready.json")
    name, result = receipts()[ex, "geotransolver"]
    spec = result["spec"]
    path = name.with_suffix(".pt")
    assert sha(path) == result["checkpoint_sha256"]
    assert ready[ex + ".pt"] == sha(DATA / (ex + ".pt"))
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert (
        saved["updates"] == 8000
        and saved["spec"] == spec
        and saved["config_sha256"] == result["config_sha256"]
    )
    trial = Dynamic(DATA, spec, "cpu")
    trial.model.load_state_dict(saved["state"], strict=True)
    trial.model.eval()
    output = OUT / "fields" / spec["id"]
    output.mkdir(parents=True, exist_ok=True)
    for rid in reversed(trial.meta["val"]):
        # Work backwards only on later examples. Relinquish the next example
        # as soon as the original forward reader starts its first design.
        if (output / (trial.meta["val"][0] + ".pt")).exists():
            return
        dest = output / (rid + ".pt")
        if dest.exists():
            continue
        assert sha(DATA / (rid + ".pt")) == ready[rid + ".pt"]
        a = load_case(DATA, rid)
        a["targets"] = {}
        started = time.time()
        pred = generate(trial, a)
        elapsed = time.time() - started
        assert torch.isfinite(pred).all()
        idx = torch.arange(1, len(a["time"]))
        truthless = dict(
            displacement_mm=pred.contiguous(),
            time_ms=a["time"][idx],
            checkpoint=result["checkpoint_sha256"],
            input=ready[rid + ".pt"],
            frames=idx,
            rid=rid,
        )
        tmp = dest.with_suffix(".context")
        torch.save(truthless, tmp)
        assert not dest.exists()
        tmp.rename(dest)
        dump(
            dest.with_suffix(".geometry.json"),
            dict(
                at=now(),
                seconds=elapsed,
                commit=commit(),
                code=sha(__file__),
                output=sha(dest),
                checkpoint=result["checkpoint_sha256"],
                configuration=result["config_sha256"],
                fresh_last_max_diff_mm=0,
                empty_targets=True,
            ),
        )
        print(now(), rid, elapsed, flush=True)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for label in sys.argv[1:]:
        assert label in ("E10", "E07")
        main(label)
