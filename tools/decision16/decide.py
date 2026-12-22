"""Revision 16b. Validation-only decisions, with no training or queue side effects."""

import math
from statistics import mean

from compare import AR, DIR, POLICY, B, historical
from gate16 import EX, NEMO, PILOT, RATES, SEARCH, D, R, pilot_jobs, read_scores

from context import rd, rows, sha

EDGE = "cae-v16-edge"
REST = "cae-v16-rest"
RULE = rd(POLICY)
assert RULE["models"] == NEMO and RULE["validation"] == EX
assert RULE["required_baselines"] == ["E07", "E10"]


def select(values):
    """Arithmetic mean across examples, never weighted by validation split sizes."""
    for rate, scores in values.items():
        assert rate > 0 and set(scores) == set(EX)
        assert all(math.isfinite(v) and v > 0 for v in scores.values())
    return min(values, key=lambda r: (mean(values[r].values()), r))


def extend(model, values):
    base = RATES[model]
    grid = [base * m for m in RULE["initial_multipliers"]]
    assert set(grid) == set(values) and len(grid) == 3
    best = select(values)
    if best == grid[0]:
        return best / 2
    if best == grid[-1]:
        return best * 2
    return None


def summarize(waves):
    scores = {m: {} for m in NEMO}
    index = {}
    for wave in waves:
        proof = rd(R / wave / "verified.json")
        assert sha(R / wave / "validation.csv") == proof["original"]
        for row in read_scores(wave):
            m, ex, lr = row["model"], row["ex"], float(row["rate"])
            key = (m, lr, ex)
            assert key not in index and ex in EX
            assert row["split"] == "validation" and int(row["updates"]) == 800
            ref = rd(D / "baselines" / ex / "verified.json")
            assert row["baseline"] == sha(D / "baselines" / ex / "verified.json")
            for name, value in ref["scores"].items():
                assert math.isclose(float(row[name]), value, rel_tol=1e-10)
            scores[m].setdefault(lr, {})[ex] = float(row["case_pct"])
            index[key] = row
    return scores, index


def first_waves():
    proof = rd(R / SEARCH / "verified.json")
    if proof.get("partial"):
        assert not proof["complete"] and proof["count"] == 16
        assert sha(B / "outstanding.json") == proof["outstanding"]
        assert rd(R / REST / "verified.json")["count"] == 14
        old = rd(R / SEARCH / "run.json")["config"]["plan"]
        new = rd(R / REST / "run.json")["config"]["plan"]
        assert new["continuation_of"] == sha(R / SEARCH / "verified.json")
        assert new["zip_sha256"] == old["zip_sha256"]
        assert new["data"] == old["data"]
        return [PILOT, SEARCH, REST]
    assert proof["count"] == 30
    return [PILOT, SEARCH]


def boundary():
    grid, _ = summarize(first_waves())
    return {m: r for m in NEMO if (r := extend(m, grid[m])) is not None}


def expansion_jobs():
    extra = boundary()
    if not extra:
        return []
    return [
        dict(r, rate=extra[r["model"]], id=r["id"][:-1] + "edge")
        for r in pilot_jobs(list(extra))
    ]


def candidates(final):
    extra = boundary()
    waves = first_waves() + ([EDGE] if extra and final else [])
    scores, index = summarize(waves)
    for m in NEMO:
        expected = {RATES[m] * k for k in RULE["initial_multipliers"]}
        if m in extra and final:
            expected.add(extra[m])
        assert set(scores[m]) == expected
    selection = {m: select(values) for m, values in scores.items()}
    return selection, scores, index


def verdict(now_2ms, baseline, before, after):
    # All inputs are 800-update case means in percent. No 8000-step score can enter.
    assert set(now_2ms) == set(baseline) == set(EX)
    for d in (now_2ms, baseline, before, after):
        assert all(v > 0 and math.isfinite(v) for v in d.values())
    a = None
    reasons = []
    if set(before) == set(after) == set(EX):
        a = mean(after.values()) < mean(before.values())
        if not a:
            reasons.append("동일 LR 800회 평균 개선 없음")
    else:
        reasons.append("동일 LR의 기존 800회 대조값 부족")
    misses = [e for e in RULE["required_baselines"] if now_2ms[e] >= baseline[e]]
    if misses:
        reasons.append("·".join(misses) + " 절점 평균 미달")
    return dict(
        a=a,
        b=not misses,
        passed=a is True and not misses,
        reason=", ".join(reasons) or "통과",
    )


def decision(deferred=()):
    selection, grid, index = candidates(True)
    history = historical()
    baselines = {
        e: rd(D / "baselines" / e / "verified.json")["scores"]["matched_mean"]
        for e in EX
    }
    output = {}
    for model, lr in selection.items():
        before, after, replay = {}, {}, {}
        if model in deferred:
            # Gate B is already false. Missing A never authorizes a model.
            assert model == "geotransolver"
            assert any(
                grid[model][lr][ex] >= baselines[ex]
                for ex in RULE["required_baselines"]
            )
            assert all((model, lr, ex) in history for ex in EX)
            before = {e: history[model, lr, e]["score"] for e in EX}
        for e in [] if model in deferred else EX:
            key = (model, lr, e)
            old = history.get(key)
            if not old:
                continue
            row = index[key]
            path = B / "native" / (row["id"] + ".json")
            proof = rd(path)
            assert proof["code"] == sha(DIR / "native.py") and proof["policy"] == sha(
                POLICY
            )
            assert proof["updates"] == 800 and proof["historical"] == old
            assert proof["fields"] == row["fields"] and proof["config"] == row["config"]
            assert proof["details"] == sha(path.with_suffix(".csv"))
            assert proof["before"] == old["score"] and proof["max_device_pct"] < 0.25
            values = rows(path.with_suffix(".csv"))
            assert math.isclose(
                mean(float(v["relative_pct"]) for v in values), proof["after"]
            )
            before[e], after[e], replay[e] = old["score"], proof["after"], sha(path)
        v = grid[model][lr]
        output[model] = dict(
            rate=lr,
            scores=v,
            avg_2ms=mean(v.values()),
            replay=replay,
            native_ms=2 if model == AR else 0.5,
            before=before,
            after=after,
            old_avg=mean(before.values()) if len(before) == 3 else None,
            new_avg=mean(after.values()) if len(after) == 3 else None,
            final_edge=lr in (min(grid[model]), max(grid[model])),
            **verdict(v, baselines, before, after),
        )
        if model in deferred:
            assert not output[model]["b"] and not output[model]["passed"]
            output[model]["reason"] = output[model]["reason"].replace(
                "동일 LR의 기존 800회 대조값 부족", "관문 A 재채점 중"
            )
    return output
