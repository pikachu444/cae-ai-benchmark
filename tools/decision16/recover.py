"""Attest just the 16 complete trials from a closed, fail-stopped Kaggle session."""

import json
import math
import statistics
import sys

import torch
from context import commit, dump, now, rd, sha, table
from compare import B
from gate16 import R, SEARCH, POLICY
from protocol7 import json_sha
from score16 import rescore


def verify(write):
    root = R / SEARCH
    src = root / "received"
    run = rd(root / "run.json")
    plan = run["config"]["plan"]
    assert (
        rd(root / "closed.json")["restored"] and rd(root / "remote.json")["is_private"]
    )
    assert rd(root / "terminal.json")["state"] == "complete"
    assert not (src / "complete.json").exists() and (src / "STOP").exists()
    assert rd(root / "after.json")["reserved_s"] == 0
    assert plan["policy16"] == sha(POLICY) and plan["n"] == 800
    final = json.loads((src / "events.jsonl").read_text().splitlines()[-1])
    assert final["reason"] == "control_unavailable_ReadTimeout"
    assert (
        final["run_id"] == plan["run_id"]
        and final["session"] == rd(src / "identity.json")["session"]
    )
    assert all(
        json.loads(s)["state"] == "RUN"
        for s in (root / "reads.jsonl").read_text().splitlines()
    )
    complete, checks, missing, starts, artifacts = [], [], [], [], set()
    for i, q in enumerate(plan["slots"]):
        worker = src / f"gpu{i}"
        ident = rd(worker / "identity.json")
        assert rd(worker / "issue.json") == dict(
            trial=8, name="InterruptedError", message="session stopped"
        )
        assert not list(worker.glob("*.pt"))
        j, n = rd(src / f"tick{i}.json")
        assert j == 8 and 0 < n <= 800
        starts.append(dict(id=q[j]["id"], last_tick=n, checkpoint=False))
        for k, spec in enumerate(q):
            base = src / spec["id"]
            files = [base.with_suffix(ext) for ext in (".json", ".pt", ".fields.pt")]
            if k >= j:
                assert not any(f.exists() for f in files)
                missing.append(dict(spec, id=spec["id"] + "-rest"))
                continue
            receipt, weights, fields = files
            artifacts.update([weights, fields])
            r = rd(receipt)
            assert r["config_sha256"] == json_sha([plan, spec]) and r["spec"] == spec
            assert (
                r["session"] == final["session"]
                and r["worker"] == ident["session"]
                and r["slot"] == i
            )
            assert r["commit"] == run["code"] and r["run_id"] == final["run_id"]
            assert r["updates"] == r["samples"] == 800 and r["stopped"] == "fixed_N"
            assert r["supervised_times"] >= 800 and [j["step"] for j in r["trace"]] == [
                800
            ]
            assert (
                sha(weights) == r["checkpoint_sha256"]
                and sha(fields) == r["fields_sha256"]
            )
            checkpoint = torch.load(
                weights, weights_only=True, mmap=True, map_location="cpu"
            )
            assert (
                checkpoint["updates"] == 800
                and checkpoint["config_sha256"] == r["config_sha256"]
            )
            assert math.isclose(
                statistics.mean(x["rel_pct"] for x in r["validation"]),
                r["relative_pct"],
            )
            if write:
                score = rescore(spec["ex"], r, fields, False)
                assert math.isclose(score["case_pct"], r["relative_pct"], rel_tol=1e-8)
                checks.append(score)
            complete.append(
                dict(
                    **spec,
                    **{
                        key: r[key]
                        for key in (
                            "commit",
                            "config_sha256",
                            "checkpoint_sha256",
                            "fields_sha256",
                            "session",
                            "samples",
                            "supervised_times",
                            "convergence",
                            "seconds",
                            "validation_s",
                            "peak_mib",
                            "relative_pct",
                            "rmse_mm",
                        )
                    },
                )
            )
    assert set(src.rglob("*.pt")) == artifacts and not list(
        src.rglob("*.kaggle-partial")
    )
    assert len(complete) == 16 and len(missing) == 14 and len(artifacts) == 32
    print(
        "verified receipts", len(complete), "no final artifacts", len(missing), starts
    )
    if write:
        assert not (root / "verified.json").exists()
        table(root / "validation.csv", complete)
        table(root / "scored.csv", checks)
        dump(
            B / "outstanding.json",
            dict(
                at=now(),
                reason=final["reason"],
                jobs=missing,
                started=starts,
                source=sha(root / "run.json"),
            ),
        )
        dump(
            root / "verified.json",
            dict(
                at=now(),
                commit=commit(),
                script=sha(__file__),
                count=len(complete),
                complete=False,
                partial=True,
                requested=30,
                stopped=final["reason"],
                independent=False,
                policy=sha(POLICY),
                original=sha(root / "validation.csv"),
                scored=sha(root / "scored.csv"),
                outstanding=sha(B / "outstanding.json"),
            ),
        )
    return missing


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--verify"], ["--record"])
    torch.set_num_threads(1)
    verify(sys.argv[1] == "--record")
