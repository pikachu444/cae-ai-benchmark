"""R datapipe.py:421-464. PhysicsNeMo timing examples. Train only, all regular future frames."""

from context import V, record, sha, rd, dump
from crashbench.data import CrashDataset
from crashtral.armadillo.fields import regular_frames
from crashtral.armadillo.config import load
from nemo8.reference import standard, statistics, mesh_edges, nodal, relative
import torch


def prepare():
    root = V / "out/review8"
    source = V / "out/review7/timing_input"
    target = root / "nemo_inputs"
    info = rd(source / "ready.json")
    record(
        target,
        dict(
            split="train",
            examples=info,
            grid="regular 0.5ms",
            reference=sha(V / "src/nemo8/reference.py"),
        ),
    )
    manifest = {}
    for ex, description in info.items():
        index = source / (ex + ".csv")
        assert sha(index) == description["index"]
        ds = CrashDataset(index, "train", [ex], data_root=V / "out/diagnose_audit")
        assert ds.split == "train" and ds.runs[0].run_id == description["sample"]
        items = []
        for i in range(len(ds.runs)):
            frames = [0] + torch.where(regular_frames(ds.times(i), load()))[0].tolist()
            sample = ds.sample(i, frames)
            body = sample.mesh
            assert torch.allclose(sample.time, torch.arange(len(frames)) * 0.5, atol=0.01)
            edges = mesh_edges(body.shells, len(body.coords), welds=body.pairs)
            items.append(
                dict(
                    positions=body.coords[None] + sample.targets["displacement"],
                    thickness=nodal(body.shells, body.thickness, len(body.coords)),
                    edge_index=edges,
                )
            )
        stats = statistics(items, "train", 0.5)
        first = items[0]
        xyz = standard(first["positions"], stats["position"])
        p = target / (ex + "_ref.pt")
        torch.save(
            dict(
                x=xyz[0].clone(),
                future=xyz[1:].transpose(0, 1).contiguous(),
                thickness=standard(first["thickness"], stats["thickness"]),
                edge_index=first["edge_index"],
                edge_attr=standard(relative(xyz[0], first["edge_index"]), stats["edge"]),
                stats=stats,
            ),
            p,
        )
        manifest[ex] = dict(
            sample=description["sample"],
            sha=sha(p),
            training_count=len(items),
            nodes=len(xyz[0]),
            future=len(xyz) - 1,
            outside_fraction=float((xyz[0].abs() > 2).any(1).float().mean()),
        )
        print(ex, manifest[ex], flush=True)
    dump(target / "prepared.json", manifest)


if __name__ == "__main__":
    prepare()
