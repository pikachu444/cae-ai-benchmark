"""Recompute training statistics independently of the checkpoint and inspect validation inputs."""

import json
import torch
import hashlib
from context import sha, rd, rows, dump, table, now, commit, V
from replay import EX, DATA, OUT, load_case
from armadillo.config import load
from armadillo.fields import Norm
from armadillo.adapter import prepare, deformable_route, conditioning
from dynamic10 import frame

from ar9 import geometry

CONFIG = load()


def mask_of(mesh, ex):
    # Check against rigid part IDs independently of both model and stored material masks.
    rigid = [2, 3, 4] if ex == "E03" else [2]
    keep = ~torch.isin(mesh.part_id, torch.tensor(rigid))
    assert torch.equal(keep, mesh.material_id != 3)
    mask = torch.zeros(len(mesh.coords), dtype=torch.bool)
    mask[mesh.shells[keep].flatten()] = True
    return mask


def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


class TrainingOnly:
    split = "train"

    def __init__(self, meta, ready):
        self.ids = meta["train"]
        self.ready = ready
        self.pos = []

    def __len__(self):
        return len(self.ids)

    def sample(self, index, window):
        rid = self.ids[index]
        assert sha(DATA / (rid + ".pt")) == self.ready[rid + ".pt"]
        a = load_case(DATA, rid)
        x = (a["mesh"].coords + a["targets"]["displacement"]).double().reshape(-1, 3)
        self.pos.append((x.mean(0), x.square().mean(0)))
        return frame(a, window)


def audit(ex, ready):
    d = torch.load(DATA / (ex + ".pt"), map_location="cpu", weights_only=True)
    raw = [
        x
        for x in rows(DATA.parent / "raw/index.csv")
        if x["run_id"].startswith(ex + "_")
    ]
    params = {x["run_id"]: json.loads(x["params"]) for x in raw}
    for part in ["train", "val"]:
        ids = sorted(x["run_id"] for x in raw if x["split"] == part)
        assert ids == d[part] and len(ids) == len(set(ids))
    assert not set(d["train"]) & set(d["val"])
    train = TrainingOnly(d, ready)
    fit = Norm.fit(train, CONFIG)
    for k in ["mu", "s", "vm", "eps"]:
        torch.testing.assert_close(getattr(fit, k), d["norm"][k], atol=0, rtol=0)
    mean, square = [torch.stack(p).mean(0) for p in zip(*train.pos)]
    position = (
        mean.float(),
        ((square - mean.square()).clamp_min(0) + 1e-8).sqrt().float(),
    )
    torch.testing.assert_close(position, d["stats"]["position"], rtol=2e-6, atol=2e-6)
    assert CONFIG["conditioning"] == ["velocity", "barrier_distance"]
    records = []
    for rid in d["val"]:
        assert sha(DATA / (rid + ".pt")) == ready[rid + ".pt"]
        a = load_case(DATA, rid)
        m = a["mesh"]
        mask = mask_of(m, ex)
        assert torch.equal(a["ar"]["body"], mask)
        clock = a["time"]
        nominal = torch.arange(d["horizon"] + 1) * 0.5
        dt = float((clock - nominal).abs().max())
        assert dt < 0.01 and torch.equal((clock * 2).round(), nominal * 2)
        assert not set(params[rid]) & {
            "displacement",
            "stress",
            "von_mises",
            "plastic_strain",
        }
        speed = params[rid]["velocity"]
        gap = params[rid].get(
            "barrier_distance",
            params[rid].get("barrier_gap", params[rid].get("gap", 0.25)),
        )
        initial = conditioning(frame(a, 1), CONFIG)
        torch.testing.assert_close(
            initial[:2], torch.tensor([speed / 10, gap / 10]), rtol=0, atol=1e-6
        )
        torch.testing.assert_close(
            geometry(m, a["params"], ex), a["ar"], rtol=0, atol=0
        )
        rebuilt = deformable_route(m, prepare(m, CONFIG), CONFIG)
        torch.testing.assert_close(rebuilt, a["route"], atol=0, rtol=0, equal_nan=True)
        truth = a["targets"]["displacement"][1:]
        means = fit.mu[1:][:, None, :]
        scale = fit.s[1:][:, None, None]
        delta1 = float((((truth - means) / scale) * scale + means - truth).abs().max())
        center, spread = position
        pos = truth + m.coords
        delta2 = float(
            (
                ((pos - center) / (spread + 1e-8)) * (spread + 1e-8)
                + center
                - m.coords
                - truth
            )
            .abs()
            .max()
        )
        assert max(delta1, delta2) < 0.001
        records.append(
            dict(
                id=rid,
                ex=ex,
                nodes=len(mask),
                body=int(mask.sum()),
                mask_sha=digest(mask),
                speed_mm_ms=speed,
                gap_mm=gap,
                clock_sha=digest(clock),
                max_jitter_ms=dt,
                frames=len(truth),
                roundtrip_crashtral_mm=delta1,
                roundtrip_position_mm=delta2,
            )
        )
    table(OUT / f"{ex}_inputs.csv", records)
    dump(
        OUT / f"{ex}_inputs.json",
        dict(
            at=now(),
            train=d["train"],
            val=d["val"],
            commit=commit(),
            code=sha(__file__),
            settings=sha(V / "conf/armadillo.json"),
            data=sha(DATA / "ready.json"),
            details=sha(OUT / f"{ex}_inputs.csv"),
            training_only_exact=["mu", "s", "vm", "eps"],
            masks="independent parts and material and AR",
            routes="geometry only",
            ar="initial only",
        ),
    )
    print(
        now(),
        ex,
        len(d["train"]),
        len(records),
        max(x["max_jitter_ms"] for x in records),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert __debug__
    ready = rd(DATA / "ready.json")
    for ex in EX:
        audit(ex, ready)
