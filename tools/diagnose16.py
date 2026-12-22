"""Input-path diagnostic on frozen E03 validation weights. No solver labels for edited speeds."""

import sys
from context import V, sha, rd, rows, table, dump, commit, now

sys.path.insert(0, str(V / "tools/review16"))
from local16 import D, R, data
from shell16 import Shell16
from baselines16 import metric
from ar9 import geometry
import torch


class SpeedQuery(Shell16):
    factor = 1.0

    def case(self, rid):
        a = super().case(rid)
        speed = a["params"][0].item() * 10
        a["params"] = a["params"].clone()
        a["params"][0] *= self.factor
        a["ar"]["design"] = a["params"]
        g = geometry(a["mesh"], a["params"][:19], self.ex)
        if self.factor == 1:
            torch.testing.assert_close(g["before"], a["ar"]["before"], rtol=0, atol=0)
        a["ar"]["before"] = g["before"]
        if self.factor != 1:
            # The field API also returns the labels to an external scorer. No target
            # exists for the intervention, so deliberately invalidate that output.
            a["targets"] = {
                "displacement": torch.full_like(
                    a["targets"]["displacement"], float("nan")
                )
            }
        self.speed = speed
        return a


@torch.inference_mode()
def run(root, r):
    source = root / "received"
    f = source / (r["id"] + ".pt")
    assert sha(f) == r["checkpoint_sha256"]
    saved = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
    assert saved["config_sha256"] == r["config_sha256"] and saved["updates"] == 800
    run = SpeedQuery(data("E03"), saved["spec"], "cpu", {})
    run.model.load_state_dict(saved["state"], strict=True)
    rid = min(
        rows(V / "out/review15/E03_inputs.csv"),
        key=lambda row: abs(float(row["speed_mm_ms"]) - 8.4),
    )["id"]
    assert rid in run.meta["val"]
    p = source / (r["id"] + ".fields.pt")
    assert sha(p) == r["fields_sha256"]
    gpu = torch.load(p, map_location="cpu", weights_only=True, mmap=True)[rid]["u_mm"]
    original, _, mask = run.field(rid, lambda: None)
    run.factor = 1.1
    modified, invalid, same = run.field(rid, lambda: None)
    assert torch.isnan(invalid).all() and torch.equal(same, mask)
    assert original.isfinite().all() and modified.isfinite().all()
    return dict(
        model=r["model"],
        id=rid,
        original_mm_ms=run.speed,
        modified_mm_ms=run.speed * run.factor,
        device_delta_pct=metric(original, gpu, mask)["relative_pct"],
        prediction_delta_pct=metric(modified, original, mask)["relative_pct"],
        change_mm=metric(modified, original, mask)["rmse_mm"],
        checkpoint=sha(f),
        config=r["config_sha256"],
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = R / "cae-v16-pilot"
    assert sha(root / "validation.csv") == rd(root / "verified.json")["original"]
    results = []
    for r in rows(root / "validation.csv"):
        if r["ex"] == "E03":
            entry = run(root, r)
            print(
                entry["model"],
                entry["device_delta_pct"],
                entry["prediction_delta_pct"],
                flush=True,
            )
            results.append(entry)
    assert len(results) == 5
    table(D / "speed.csv", results)
    dump(
        D / "speed.json",
        dict(
            at=now(),
            commit=commit(),
            script=sha(__file__),
            evidence=sha(D / "speed.csv"),
            source=sha(root / "verified.json"),
            description="response change only, no FE error or gating",
        ),
    )
