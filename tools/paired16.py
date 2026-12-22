"""Validation only. Measure how well fields follow changes between matched designs.

This check is downstream of the gate. No score here modifies selection or the queue.
Run with 'initial' for the original 800-step trials or 'selected' after LR selection.
"""

import itertools
import math
import sys
from collections import defaultdict

import torch

from context import V, commit, dump, now, rd, rows, sha, table

sys.path.insert(0, str(V / "tools/review16"))
from baselines16 import digest, read
from gate16 import EX, NEMO, PILOT, RATES, D, R, read_scores
from local16 import data


def pair_stats(reference, prediction, groups):
    # Pool within-topology pair energies. Do not pool fields across incompatible grids.
    true2 = response2 = error2 = dot = 0.0
    case_count = pairs = 0
    for ids in groups:
        if len(ids) < 2:
            continue
        case_count += len(ids)
        for left, right in itertools.combinations(ids, 2):
            truth = reference[left] - reference[right]
            response = prediction[left] - prediction[right]
            assert truth.shape == response.shape
            true2 += float(truth.square().sum())
            response2 += float(response.square().sum())
            error2 += float((response - truth).square().sum())
            dot += float((response * truth).sum())
            pairs += 1
    assert true2 > 0 and math.isclose(
        error2, true2 + response2 - 2 * dot, abs_tol=1e-9, rel_tol=1e-10
    )
    return {
        "paired_cases": case_count,
        "pairs": pairs,
        "delta_error_pct": 100 * math.sqrt(error2 / true2),
        "rms_response_pct": 100 * math.sqrt(response2 / true2),
        "projection": dot / true2,
        "energy_mm2": true2,
    }


def cases(ex):
    ids = rd(data(ex) / (ex + ".json"))["val"]
    reference, masks = {}, {}
    groups = defaultdict(list)
    baseline = D / "baselines" / ex
    proof = rd(baseline / "verified.json")
    assert proof["details"] == sha(baseline / "cases.csv")
    mean = {
        r["id"]: float(r["relative_pct"])
        for r in rows(baseline / "cases.csv")
        if r["model"] == "matched_mean" and r["projection"] == "exact"
    }
    assert set(mean) == set(ids)
    for rid in ids:
        _, labels, mask, _, _, topology = read(ex, rid)
        groups[topology].append(rid)
        reference[rid] = labels[:, mask].double()
        masks[rid] = mask
    assert pair_stats(reference, reference, groups.values())["delta_error_pct"] == 0
    invariant = {rid: reference[group[0]] for group in groups.values() for rid in group}
    assert pair_stats(reference, invariant, groups.values())["delta_error_pct"] == 100
    return reference, masks, groups.values(), mean


def summarize(ex, source, row, reference, masks, groups, mean):
    root = R / source / "received"
    path = root / (row["id"] + ".fields.pt")
    assert sha(path) == row["fields"]
    batch = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    predictions = {}
    assert list(batch) == list(reference)
    for rid, item in batch.items():
        assert item["mask"] == digest(masks[rid]) and item["config"] == row["config"]
        assert item["ticks"] == list(range(2, 2 * len(reference[rid]) + 1, 2))
        predictions[rid] = item["u_mm"][:, masks[rid]].double()
    detail = path.with_suffix(".scored.csv")
    assert sha(detail) == row["detail"]
    scores = {
        r["id"]: float(r["relative_pct"])
        for r in rows(detail)
        if r["model"] == row["model"]
    }
    assert set(scores) == set(mean)
    return dict(
        ex=ex,
        model=row["model"],
        rate=row["rate"],
        cases=len(mean),
        wins=sum(scores[rid] < mean[rid] for rid in mean),
        **pair_stats(reference, predictions, groups),
        source=source,
        fields=row["fields"],
        config=row["config"],
    )


def report(mode):
    rates = RATES
    waves = [PILOT]
    if mode == "selected":
        sys.path.insert(0, str(V / "tools/decision16"))
        from decide import decision as revised_decision

        report = rd(D / "decision/released.json")
        chosen = revised_decision(report["deferred"])
        assert chosen == report["selection"]
        rates = {k: v["rate"] for k, v in chosen.items()}
        waves = list(report["basis"])
    selected = {
        (row["model"], row["ex"]): (wave, row)
        for wave in waves
        for row in read_scores(wave)
        if float(row["rate"]) == rates[row["model"]]
    }
    assert len(selected) == len(NEMO) * len(EX)
    results = []
    for ex in EX:
        inputs = cases(ex)
        for model in NEMO:
            results.append(summarize(ex, *selected[model, ex], *inputs))
    folder = D / ("paired_" + mode)
    folder.mkdir()
    table(folder / "summary.csv", results)
    dump(
        folder / "verified.json",
        {
            "at": now(),
            "commit": commit(),
            "code": sha(__file__),
            "split": "validation",
            "mode": mode,
            "selection_input": False,
            "scores": {w: sha(R / w / "scored.csv") for w in waves},
            "summary": sha(folder / "summary.csv"),
        },
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["initial"], ["selected"])
    torch.set_num_threads(1)
    report(sys.argv[1])
