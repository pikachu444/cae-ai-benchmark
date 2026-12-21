"""Three small training-only fixtures, restricted to a single frame each. No validation or test outputs."""

from context import V, record, sha, dump, rd
from crashbench.data import CrashDataset
from crashtral.armadillo.fields import regular_frames
from crashtral.armadillo.config import load
import torch

target = V / "out/review8/input"
original = V / "out/review7/timing_input"
info = rd(original / "ready.json")
record(
    target,
    dict(previous=sha(original / "ready.json"), selector="first regular positive frame", split="train"),
)
out = {}
for ex, reference in info.items():
    assert (
        sha(original / (ex + ".csv")) == reference["index"]
        and sha(original / (ex + ".pt")) == reference["inputs"]
    )
    data = CrashDataset(original / (ex + ".csv"), "train", [ex], data_root=V / "out/diagnose_audit")
    assert data.split == "train" and data.runs[0].run_id == reference["sample"]
    state = torch.load(original / (ex + ".pt"), map_location="cpu", weights_only=True)
    mask = regular_frames(data.times(0), load())
    index = int(torch.where(mask)[0][0])
    sample = data.sample(0, index)
    assert torch.equal(state["coords"], sample.mesh.coords)

    # Clone each tensor to avoid serializing any adjacent time slices from an array view.
    def compact(values):
        return {k: v.clone().contiguous() if torch.is_tensor(v) else v for k, v in values.items()}

    f = target / (ex + ".pt")
    torch.save(
        dict(
            mesh=compact(vars(sample.mesh)),
            time=sample.time.clone(),
            params=sample.params.clone(),
            targets=compact(sample.targets),
            norm=state["norm"],
            moments=state["moments"],
        ),
        f,
    )
    torch.load(f, weights_only=True)
    out[ex] = dict(
        sample=reference["sample"],
        time_ms=sample.time.item(),
        nodes=len(sample.mesh.coords),
        sha256=sha(f),
    )
dump(target / "inputs.json", out)
print(out)
