"""Replay the boundary masks from clean FE inputs, independently of AR's example-specific formulas."""

import json, torch
from context import V, rd, rows, sha, record, dump, table, commit
from pack10 import geometry, clamped
from dynamic10 import load_case
from ar9 import pair
from nemo8.autoregressive import targets


def inspect(root, ex, rid, params):
    data = load_case(root, rid)
    m = data["mesh"]
    restored = geometry(m, data["params"], clamped(ex, rid, m, params))
    stored = data["ar"]
    for key in (
        "body",
        "normal",
        "free",
        "type",
        "moving",
        "prescribed",
        "structural",
        "reference",
        "before",
    ):
        if not torch.equal(stored[key], restored[key]):
            raise ValueError((rid, key))
    impact = stored["moving"]
    speed = (stored["before"] - stored["reference"])[impact, 2] * stored["scale"] / 2
    assert abs(speed - params["velocity"]).max() < 1e-3
    assert not (impact & stored["body"]).any()
    u = data["targets"]["displacement"]
    times = data["time"][::4]
    assert torch.allclose(times, 2 * torch.arange(len(times)).float(), atol=0.01)
    largest = 0.0
    for j in range(len(times) - 1):
        r = pair(stored, u, j)
        x, prev = r["current"], r["previous"]
        # Apply oracle accelerations, including BC and rigid axial projection from validation.
        nxt = x + targets(prev, x, r["future"]) + x - prev
        validated = (
            torch.where(stored["free"], nxt, stored["prescribed"]) - stored["reference"]
        )
        validated[impact, 2] = validated[impact, 2].mean()
        error = validated * stored["scale"] - u[4 * (j + 1)]
        largest = max(largest, float(error[stored["body"]].abs().max()))
    assert largest < 0.001
    return dict(
        case=rid,
        steps=len(times) - 1,
        dt_ms=2,
        mask_matches=True,
        body=int(stored["body"].sum()),
        fixed=int((~stored["normal"]).sum()),
        speed_error=float(abs(speed - params["velocity"]).max()),
        max_body_mm=largest,
    )


if __name__ == "__main__":
    root = V / "out/review9/prepared"
    out = V / "out/review10/ar_masks" / commit()[:10]
    record(
        out,
        dict(
            source=sha(root / "ready.json"),
            manifest=sha(V / "conf/index.csv"),
            labels="train and validation",
            updates=0,
        ),
    )
    manifest = {r["run_id"]: r for r in rows(V / "conf/index.csv")}
    results = []
    for ex in ("E03", "E07", "E10"):
        groups = rd(root / (ex + ".json"))
        for split in ("val", "train"):
            for rid in groups[split]:
                design = manifest[rid]
                assert split == design["split"]
                results.append(
                    dict(
                        split=split,
                        **inspect(root, ex, rid, json.loads(design["params"])),
                    )
                )
            table(out / "checks.csv", results)
            print(ex, split, len(groups[split]), flush=True)
    summary = dict(
        cases=len(results),
        steps=sum(r["steps"] for r in results),
        max_body_mm=max(r["max_body_mm"] for r in results),
        max_speed_error=max(r["speed_error"] for r in results),
        sha=sha(out / "checks.csv"),
    )
    dump(out / "summary.json", summary)
    print(summary)
