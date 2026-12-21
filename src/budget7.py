"""Review 7. Cost accounting only, with no launch code. Unbound slots and missing rates stay empty."""

import math
import sys
from context import V, rd, sha, record, dump, table

POLICY = V / "conf/decision_v7.json"
SHARED = ("lite-5M", "lite-29M", "meshgraphnet", "transolver", "geotransolver", "figconvunet")
DYNAMIC = SHARED + ("meshgraphnet_ar",)
LAB = "p1_dynamic"
DEVICES = ("T4", "RTX3060")


def slots(policy):
    """Existing names only. No AR on a static target, no physical solves charged as SGD."""
    trials = []
    for track, spec in policy["scope"].items():
        for example in spec["cases"]:
            dynamic = track == LAB or (track in ("p2", "p2_collision") and example in ("01", "02"))
            models = DYNAMIC if dynamic else SHARED
            if len(models) > spec["networks"]:
                raise ValueError("scope conflicts with roster")
            for i in range(spec["networks"]):
                model = models[i] if i < len(models) else ""
                trials.append(
                    dict(
                        track=track,
                        example=example,
                        slot=i + 1,
                        model=model,
                        identity="candidate" if model else "unbound",
                        stage="main",
                        fraction=1.0,
                        rate="frozen",
                    )
                )
    families = policy["calibration"]["lr_families_scenario"]
    if families < len(DYNAMIC):
        raise ValueError("LR family count lower than dynamic model count")
    for i in range(families):
        for example in policy["lr"]["examples"]:
            for j in range(3):
                trials.append(
                    dict(
                        track=LAB,
                        example=example,
                        slot=i + 1,
                        model=DYNAMIC[i] if i < len(DYNAMIC) else "",
                        identity="candidate" if i < len(DYNAMIC) else "unbound",
                        stage="pilot",
                        fraction=policy["lr"]["fraction"],
                        rate=j + 1,
                    )
                )
    return trials


def capacity(policy, days):
    r = policy["resources"]
    if type(days) is not int or not 0 <= days <= r["max_days"]:
        raise ValueError("days")
    return dict(T4=r["kaggle_week_gpu_h"] * r["weeks"], RTX3060=r["pc_hours_per_fe_free_day"] * days)


def sensitivity(policy, jobs):
    equivalent = math.fsum(j["fraction"] for j in jobs)
    grid = []
    for n in (2000, 3000, 3200, 4000, 4800):
        steps = round(n * equivalent)
        row = dict(illustration_only=True, N=n, pilot_steps=n // 10, updates=steps)
        for seconds in (0.25, 0.5, 1.0):
            row[f"gpu_h_if_{seconds}s"] = steps * seconds / 3600
        for days in (0, 7, 14):
            row[f"max_effective_s_if_pc_{days}d"] = sum(capacity(policy, days).values()) * 3600 / steps
        grid.append(row)
    return grid


def assigned_cost(policy, jobs, days):
    """Exact 10-step rounding for a fixed assignment. No interpolation of unknown measurements.
    Effective seconds include update and recurring validation cost. One-off overhead is charged per run.
    The aggregate ceiling requires a later check of calendar feasibility and LR-before-training order.
    """
    expected_main = {
        (track, example, i + 1)
        for track, spec in policy["scope"].items()
        for example in spec["cases"]
        for i in range(spec["networks"])
    }
    main = [j for j in jobs if j["stage"] == "main"]
    if (
        len(main) != len(expected_main)
        or {(j["track"], j["example"], j["slot"]) for j in main} != expected_main
    ):
        raise ValueError("incomplete base roster")
    available = capacity(policy, days)
    slope = dict.fromkeys(DEVICES, 0.0)
    setup = dict.fromkeys(DEVICES, 0.0)
    rates = {}
    batches = {}
    for j in jobs:
        dev = j.get("device")
        if not j.get("model") or dev not in DEVICES:
            raise ValueError("unbound job or missing device")
        if (
            j.get("evidence") != "corrected_measured"
            or not j.get("evidence_sha256")
            or not j.get("commit")
        ):
            raise ValueError("missing corrected evidence")
        if j.get("stage") == "pilot":
            if j["example"] not in policy["lr"]["examples"] or j["rate"] not in (1, 2, 3):
                raise ValueError("invalid pilot")
            rates.setdefault(j["model"], []).append((j["example"], j["rate"]))
        elif j.get("stage") != "main":
            raise ValueError("unexpected stage")
        if j["fraction"] != (0.1 if j["stage"] == "pilot" else 1):
            raise ValueError("wrong fraction")
        b = int(j["batch"])
        if b < 1 or b != batches.setdefault(j["model"], b):
            raise ValueError("inconsistent fixed batch")
        s = float(j["effective_s_step"])
        overhead = float(j["setup_seconds"])
        if not math.isfinite(s) or s <= 0 or not math.isfinite(overhead) or overhead < 0:
            raise ValueError("bad duration")
        slope[dev] += s * j["fraction"]
        setup[dev] += overhead
    expected = {(example, i) for example in policy["lr"]["examples"] for i in (1, 2, 3)}
    if not batches or any(len(rates.get(m, [])) != 9 or set(rates[m]) != expected for m in batches):
        raise ValueError("not all LR grids are complete")
    if set(batches) != set(j["model"] for j in jobs if j["stage"] == "main"):
        raise ValueError("pilot family not in main")
    n = max(
        0,
        10
        * math.floor(
            min(
                (3600 * available[dev] - setup[dev] + 1e-8) / (10 * slope[dev])
                for dev in DEVICES
                if slope[dev] > 0
            )
        ),
    )
    hours = {d: (setup[d] + n * slope[d]) / 3600 if n else 0.0 for d in DEVICES}
    return dict(
        ceiling_N=n,
        gpu_h=hours,
        total_h=sum(hours.values()),
        capacity_h=available,
        batch_by_model=batches,
    )


def describe(policy):
    jobs = slots(policy)
    main = [j for j in jobs if j["stage"] == "main"]
    pilot = [j for j in jobs if j["stage"] == "pilot"]
    seed = policy["seed"]
    extra = len(seed["extra"]) * sum(
        j["example"] in seed.get("optional_" + j["track"], []) for j in main
    )
    return dict(
        base=len(main),
        by_track={k: sum(j["track"] == k for j in main) for k in policy["scope"]},
        unbound_main=sum(not j["model"] for j in main),
        extra_only_if_spare=extra,
        lr_scenario=policy["calibration"]["lr_families_scenario"],
        pilot_scenario=len(pilot),
        equivalents_scenario=math.fsum(j["fraction"] for j in jobs),
        final_N=None,
        calibrated_gpu_hours=None,
        auto_submit=False,
    )


def main():
    policy = rd(POLICY)
    jobs = slots(policy)
    output = V / "out/review7/budget" / sys.argv[1]
    record(output, dict(policy_sha256=sha(POLICY), policy=policy, operation="accounting_without_launch"))
    table(
        output / "scope_scenario.csv",
        [
            {
                **j,
                **dict.fromkeys(
                    (
                        "device",
                        "batch",
                        "commit",
                        "evidence",
                        "evidence_sha256",
                        "effective_s_step",
                        "setup_seconds",
                    ),
                    "",
                ),
            }
            for j in jobs
        ],
    )
    table(output / "sensitivity.csv", sensitivity(policy, jobs))
    status = describe(policy)
    dump(output / "budget.json", status)
    print(status)


if __name__ == "__main__":
    main()
