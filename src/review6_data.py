"""Appendix A.1–A.2. Freeze train-only normalization and geometry for the CPU validation study."""

from context import V, record, dump, sha, rd
from validation_routes import dataset
from crashtral.armadillo.adapter import prepare
from crashtral.armadillo.fields import Norm, regular_frames
from crashtral.armadillo.config import load, DEFAULT
import torch

ROOT = V / "out/review6"
CACHE = ROOT / "input"


def registered(example):
    """Appendix D Table 6. Strictly private train/val sets and regular time support."""
    train = dataset(example, "train")
    validation = dataset(example, "val")
    train_ids = {row.run_id for row in train.runs}
    val_ids = {row.run_id for row in validation.runs}
    if (
        not train_ids
        or not val_ids
        or train_ids & val_ids
        or not all(run.startswith(example + "_") for run in train_ids | val_ids)
    ):
        raise ValueError("missing or overlapping cases")
    return train, validation


def route_path(mesh):
    """Appendix A.2. Mesh keys are assigned by the versioned index."""
    return CACHE / (mesh.key + ".pt")


def restore(example, config):
    """Appendix A.1. Validation can only use training statistics with the recorded split."""
    saved = rd(CACHE / (example + ".json"))
    if saved["settings"] != sha(DEFAULT):
        raise ValueError("cache configuration changed")
    train, validation = registered(example)
    for split in (train, validation):
        if [row.run_id for row in split.runs] != saved[split.split]:
            raise ValueError("split changed")
    return (
        train,
        validation,
        Norm(**{key: torch.tensor(value) for key, value in saved["stats"].items()}, config=config),
    )


def main():
    """Appendix A.1–A.2. No held-out evaluation or model selection."""
    config = load()
    record(
        CACHE,
        dict(
            settings=sha(DEFAULT),
            index=sha(V / "out/armadillo_data/index.csv"),
            torch=str(torch.__version__),
        ),
    )
    for example in config["audit"]["examples"]:
        train, validation = registered(example)
        stats = Norm.fit(train, config)
        state = dict(
            settings=sha(DEFAULT),
            stats={key: getattr(stats, key).tolist() for key in ("mu", "s", "vm", "eps")},
        )
        print(example, len(train), len(validation), "moments ready", flush=True)
        for cases in [validation, train]:
            state[cases.split] = [row.run_id for row in cases.runs]
            for index in range(len(cases)):
                mesh = cases.sample(index, 1).mesh
                dest = route_path(mesh)
                if not dest.exists():
                    route = prepare(mesh, config)
                    with dest.open("xb") as stream:
                        torch.save(route, stream)
                times = cases.times(index)
                for time in times[regular_frames(times, config)]:
                    stats.at(time)
                if index % 25 == 0:
                    print(example, cases.split, index, flush=True)
        dump(CACHE / (example + ".json"), state)
    dump(
        CACHE / "ready.json",
        dict(input_run=sha(CACHE / "run.json"), routes=len(list(CACHE.glob("*.pt")))),
    )


if __name__ == "__main__":
    main()
