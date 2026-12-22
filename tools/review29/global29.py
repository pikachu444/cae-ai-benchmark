"""The global input contrast is separate from decision27. No partial verdicts."""

from decimal import Decimal
from context import V, rd, sha, now, dump, commit, rows


D = V / "out/review29"
P = V / "out/review27"
RULE = V / "docs/PROTOCOL29.md"
RADIUS = "31937d85bc606fa6fb8bbff2064924df070b931685c31b1238e9efffd67e0358"
PAIRS = [(e, s) for e in ("E03", "E10") for s in (41, 42)]
ARMS = ("control", "global_z")


def verdict(data, model, rate):
    by = {}
    for row in data:
        arm = row["arm"]
        pair = row["ex"], int(row["seed"])
        if arm not in ARMS:
            if arm != "radii" or model != "geotransolver":
                raise ValueError("unexpected arm")
            continue
        assert row["model"] == model and pair in PAIRS and int(row["updates"]) == 800
        assert int(row["batch"]) == 1 and float(row["rate"]) == rate
        assert row["machine"] == "RTX3060" and row["role"] == "pilot"
        score = Decimal(str(row["case_pct"]))
        assert score.is_finite() and score > 0
        group = by.setdefault(pair, {})
        assert arm not in group
        group[arm] = row
    gains = {}
    for pair in PAIRS:
        assert pair in by and set(by[pair]) == set(ARMS)
        a, b = [by[pair][arm] for arm in ARMS]
        for k in ("initial", "order", "cases", "zero", "train_mean", "matched_mean"):
            assert a[k] and a[k] == b[k], k
        control, new = [Decimal(str(r["case_pct"])) for r in (a, b)]
        gains["%s-%d" % pair] = 100 * (control - new) / control
    return dict(
        decision="adopt" if all(v >= 5 for v in gains.values()) else "retain",
        gain_percent={k: str(v) for k, v in gains.items()},
        model=model,
        rate=rate,
    )


def register():
    assert not (D / "registered.json").exists() and not list(
        (P / "gpu").glob("*s42/authorized.json")
    )
    assert sha(V / "docs/PROTOCOL27.md") == RADIUS
    assert {int(r["seed"]) for r in rows(P / "validation.csv")} == {41}
    dump(
        D / "registered.json",
        dict(
            at=now(),
            commit=commit(),
            rule=sha(RULE),
            radius=RADIUS,
            scorer=sha(__file__),
            seen=[r["id"] for r in rows(P / "validation.csv")],
        ),
    )


def verified():
    pre = rd(D / "registered.json")
    assert (
        pre["rule"] == sha(RULE)
        and pre["scorer"] == sha(__file__)
        and pre["radius"] == RADIUS
    )
    assert sha(V / "docs/PROTOCOL27.md") == RADIUS
    items = rows(P / "validation.csv")
    assert (
        len(items) == 12
        and sha(P / "validation.csv") == rd(P / "decision.json")["evidence"]
    )
    for r in items:
        work = P / "gpu" / r["id"]
        receipt = rd(work / "receipt.json")
        assert all(str(receipt[k]) == v for k, v in r.items())
        assert receipt["config"] == sha(work / "run.json")
        for name in ("order", "initial", "arm"):
            assert r[name] == rd(work / "initial.json")[name]
        assert rd(work / "initial.json")["precision"] == "fp32"
        assert r["proof"] == sha(work / "verified.json")
        assert (
            pre["at"] < rd(work / "authorized.json")["time"]
            if int(r["seed"]) == 42
            else True
        )
        assert float(r["case_pct"]) == rd(work / "verified.json")["scored"]["case_pct"]
    return verdict(items, "geotransolver", 5e-5)
