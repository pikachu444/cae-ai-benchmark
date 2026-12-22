"""Pair the selected 800-update receipts at historical output times without training."""

import math
import statistics
from pathlib import Path

from gate16 import EX, NEMO, D, R
from local16 import data

from context import V, rd, rows, sha

DIR = Path(__file__).resolve().parent
POLICY = DIR / "policy.json"
B = D / "decision"
AR = "meshgraphnet_ar"
V9 = V / "out/review9"
V10 = R / "cae-p1-expand-v10"


def historical():
    # v9 kept the first six valid pilot receipts in a separate restored run.
    checksum = rd(V10 / "verified.json")
    grid = {}
    for folder, digest in [
        (V9 / "cae-p1-search-rest-v9", checksum["baseline_sha"]),
        (V10, checksum["extension_sha"]),
    ]:
        source = folder / "validation.csv"
        assert sha(source) == digest
        for row in rows(source):
            m, ex = row["model"], row["ex"]
            if m not in NEMO or row["role"] != "lr":
                continue
            assert ex in EX
            key = (m, float(row["rate"]), ex)
            assert key not in grid
            j = row["id"] + ".json"
            p = folder / "received" / j
            if not p.exists() and folder != V10:
                p = V9 / "cae-p1-search-shared-v9/received" / j
                if j == "meshgraphnet_ar-E10-2.json":
                    p = V9 / "carry" / j
            item = rd(p)
            spec = item["spec"]
            assert item["config_sha256"] == row["config_sha256"]
            assert (spec["model"], spec["rate"], spec["ex"]) == key
            for k, expected in dict(batch=1, updates=800, seed=41).items():
                assert int(row[k]) == expected == spec[k]
            assert item["updates"] == item["samples"] == 800
            prefix = data(ex)
            base = D / "baselines" / ex
            ids = rd(prefix / (ex + ".json"))["val"]
            assert sha(base / "features.csv") == rd(base / "verified.json")["features"]
            features = {r["id"]: r for r in rows(base / "features.csv")}
            assert [r["id"] for r in item["validation"]] == ids
            for r in item["validation"]:
                assert (
                    int(features[r["id"]]["frames"]) * (1 if m == AR else 4)
                    == r["frames"]
                )
            v = statistics.mean(r["rel_pct"] for r in item["validation"])
            assert math.isclose(v, float(row["relative_pct"]), rel_tol=1e-10)
            grid[key] = dict(
                score=v,
                source=str(p.relative_to(V)),
                sha=sha(p),
                config=item["config_sha256"],
            )
    return grid
