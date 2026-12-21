"""Train-only dynamic timing fixtures. Frozen source index. No test data, optimizing or submissions."""

from context import V, rows, table, record, sha, dump
from crashbench.data import CrashDataset, FieldStats
from crashtral.armadillo.adapter import prepare, deformable_route
from crashtral.armadillo.config import load, DEFAULT
from crashtral.armadillo.fields import Norm
import torch


def main():
    folder = V / "out/review7/timing_input"
    master = V / "conf/index.csv"
    fixtures = V / "out/diagnose_audit"
    settings = load()
    examples = ["E03", "E07", "E10"]
    record(
        folder,
        dict(
            examples=examples,
            config=sha(DEFAULT),
            index=sha(master),
            scope="one train mesh each, training subset moments only",
        ),
    )
    valid = {row["run_id"]: row for row in rows(master) if row["split"] == "train"}
    summary = {}
    for example in examples:
        selected = [
            valid[row["run_id"]] for row in rows(fixtures / f"{example}.csv") if row["run_id"] in valid
        ]
        selected.sort(key=lambda row: int(row["nodes"]))
        center = selected.pop(len(selected) // 2)
        selected.insert(0, center)
        index = folder / f"{example}.csv"
        table(index, selected)
        dataset = CrashDataset(index, "train", [example], data_root=fixtures)
        reference = dataset.sample(0, 1)
        mesh = reference.mesh
        stats = Norm.fit(dataset, settings)
        fields = FieldStats.fit(dataset)
        route = deformable_route(mesh, prepare(mesh, settings), settings)
        path = folder / (example + ".pt")
        with path.open("xb") as stream:
            torch.save(
                dict(
                    norm={key: getattr(stats, key) for key in ("mu", "s", "vm", "eps")},
                    moments=vars(fields),
                    route=route,
                    coords=mesh.coords,
                    shells=mesh.shells,
                    parts=mesh.part_id,
                    links=mesh.pairs,
                ),
                stream,
            )
        summary[example] = dict(
            sample=dataset.runs[0].run_id,
            nodes=len(mesh.coords),
            shells=len(mesh.shells),
            links=len(mesh.pairs),
            inputs=sha(path),
            index=sha(index),
            train=len(selected),
        )
        print(example, summary[example], flush=True)
    dump(folder / "ready.json", summary)


if __name__ == "__main__":
    main()
